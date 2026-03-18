#!/usr/bin/env python3
"""
Script to evaluate multiple LLMs on exam samples from multiple directories in parallel.
Stores individual inference results and calculates means per dataset and per LLM.
"""
from datetime import datetime
import json
import yaml
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import threading
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')

from utils.autonomous_generation.llm_api import load_llms, BaseLLM, LLM_API
from utils.autonomous_generation.logger_wrapper import LoggerWrapper
from utils.utils import (
    Sample,
    load_class_instance_from_file,
    evaluate_response,
    format_question_prompt_structured,
)

class ParallelLLMEvaluator:
    def __init__(self, llm_names: list[str], dataset_name: str, output_path: Path, use_raw_ts: bool = False, logger: LoggerWrapper | None = None):
        self.llm_names = llm_names
        self.dataset_name = dataset_name
        self.output_path = output_path
        self.use_raw_ts = use_raw_ts
        
        self.user_dataset = load_class_instance_from_file(dataset_name)
        
        self.results_lock = threading.Lock()
        self.results = defaultdict(lambda: defaultdict(list))
        self._llm_cache: dict[str, BaseLLM] = {}
        self._llm_cache_lock = threading.Lock()
        
        self.setup_output_dirs()
        if logger is not None:
            self.logger = logger
        else:
            log_file = self.output_path / "evaluation.log"
            self.logger = LoggerWrapper(log_file)
        
    def setup_output_dirs(self):
        """Create output directory structure."""
        self.output_path.mkdir(parents=True, exist_ok=True)
        
        for llm_name in self.llm_names:
            llm_dir = self.output_path / self.sanitize_str_filename(llm_name)
            llm_dir.mkdir(exist_ok=True)
            
    def sanitize_str_filename(self, filename: str) -> str:
        """Sanitize filename for directory creation."""
        return filename.replace('/', '_').replace('\\', '_').replace(':', '_')

    def _get_llm(self, llm_name: str) -> BaseLLM:
        """Get or load LLM from cache (thread-safe)."""
        with self._llm_cache_lock:
            if llm_name not in self._llm_cache:
                self._llm_cache[llm_name] = load_llms(llm_name)
            return self._llm_cache[llm_name]
    
    def load_samples_from_file(self, filepath: Path) -> list[Sample]:
        """Load samples from a YAML file."""
        try:
            with open(filepath, 'r') as f:
                samples = yaml.safe_load(f)
                if samples is None:
                    return []
                return samples
        except Exception as e:
            self.logger.error(f"Error loading samples from {filepath}: {e}")
            return []
    
    def evaluate_single_task(self, llm_name: str, directory_path: Path, sample_idx: int, sample: Sample) -> tuple[str, str, dict]:
        """Evaluate a single sample with a given LLM. Returns (sanitized_llm_name, sanitized_dir_name, result)."""
        llm = self._get_llm(llm_name)
        result = self.evaluate_sample(sample, llm, sample_idx, directory_path.name)
        return (self.sanitize_str_filename(llm_name), self.sanitize_str_filename(directory_path.name), result)

    def evaluate_sample(self, sample: Sample, llm: BaseLLM, sample_idx: int, dir_name: str) -> dict:
        """Evaluate a single sample with a given LLM."""
        prompt_content = format_question_prompt_structured(
            sample,
            self.user_dataset,
            self.use_raw_ts,
        )
        message = [{"role": "user", "content": prompt_content}]
        
        response_str = llm.completion(message)
        sample = evaluate_response(sample, response_str)
        
        options_string = "\n".join(
            [f"{chr(65 + i)}) {option}" for i, option in enumerate(sample["options"])]
        )
        
        result = {
            "sample_idx": sample_idx,
            "directory": dir_name,
            "llm_name": llm.model_name,
            "question": sample["question"],
            "options": options_string,
            "correct_answer": sample["answer"],
            "llm_response": response_str,
            "is_correct": sample['correct'],
            "sample_metadata": {
                "exam_index": sample.get("exam_index"),
                "question_type": sample.get("question_type"),
            }
        }
        
        return result

    def load_existing_results(self, directories: list[Path]):
        """Load existing results from JSON files instead of running LLM inference."""
        self.logger.info("Loading existing results from files...")
        
        for llm_name in self.llm_names:
            sanitized_llm_name = self.sanitize_str_filename(llm_name)
            
            for directory in directories:
                sanitized_dir_name = self.sanitize_str_filename(directory.name)
                
                result_file = self.output_path / sanitized_llm_name / f"{sanitized_dir_name}_results.json"
                
                if not result_file.exists():
                    self.logger.warning(f"No results found for {llm_name} on {directory.name} at {result_file}")
                    continue

                with open(result_file, 'r') as f:
                    evaluation_summary = json.load(f)
                
                with self.results_lock:
                    self.results[sanitized_llm_name][sanitized_dir_name] = {
                        "accuracy": evaluation_summary["accuracy"],
                        "total_samples": evaluation_summary["total_samples"],
                        "correct_answers": evaluation_summary["correct_answers"],
                        "directory_path": str(directory)
                    }
                
                self.logger.info(f"Loaded results for {llm_name} on {directory.name}: {evaluation_summary['accuracy']:.3f}")


    def _save_llm_directory_results(
        self,
        sanitized_llm_name: str,
        sanitized_dir_name: str,
        directory_path: Path,
        llm_name: str,
        results: list[dict],
    ) -> None:
        """Save and register results for one (llm, directory) pair."""
        correct_count = sum(1 for r in results if r.get("is_correct", False))
        accuracy = correct_count / len(results) if results else 0.0
        output_file = self.output_path / sanitized_llm_name / f"{sanitized_dir_name}_results.json"
        evaluation_summary = {
            "llm_name": llm_name,
            "directory": str(directory_path),
            "total_samples": len(results),
            "correct_answers": correct_count,
            "accuracy": accuracy,
            "individual_results": results,
        }
        with open(output_file, "w") as f:
            json.dump(evaluation_summary, f, indent=4)
        with self.results_lock:
            self.results[sanitized_llm_name][sanitized_dir_name] = {
                "accuracy": accuracy,
                "total_samples": len(results),
                "correct_answers": correct_count,
                "directory_path": str(directory_path),
            }
        self.logger.info(f"Saved results for {llm_name} on {directory_path.name} (Accuracy: {accuracy:.3f})")

    def evaluate_all(self, directories: list[Path], max_workers: int = 16):
        """Evaluate all LLMs on all directories. Parallel only when all LLMs use API (no local/GPU models)."""
        self.logger.info(f"LLMs: {self.llm_names}")
        self.logger.info(f"Directories: {[str(d) for d in directories]}")

        samples_by_dir: dict[Path, list[Sample]] = {}
        for directory in directories:
            samples_file = directory / "generated_samples.yaml"
            if not samples_file.exists():
                self.logger.error(f"No samples file found at {samples_file}")
                continue
            samples = self.load_samples_from_file(samples_file)
            if not samples:
                self.logger.error(f"No samples loaded from {samples_file}")
                continue
            samples_by_dir[directory] = samples

        tasks: list[tuple[str, Path, int, Sample]] = []
        for llm_name in self.llm_names:
            for directory, samples in samples_by_dir.items():
                for i, sample in enumerate(samples):
                    tasks.append((llm_name, directory, i, sample))

        self.logger.info(f"Total evaluations: {len(tasks)}")

        # Pre-load LLMs to check if all are API-based (parallelize only then)
        loaded_llms = [self._get_llm(name) for name in self.llm_names]
        all_llms_via_api = all(isinstance(llm, LLM_API) for llm in loaded_llms)

        results_by_llm_dir: dict[tuple[str, str], list[dict]] = defaultdict(list)
        completed_count = 0
        completed_lock = threading.Lock()

        def process_result(sanitized_llm: str, sanitized_dir: str, result: dict) -> None:
            nonlocal completed_count
            key = (sanitized_llm, sanitized_dir)
            with completed_lock:
                results_by_llm_dir[key].append(result)
                completed_count += 1
                if completed_count % 50 == 0 or completed_count == len(tasks):
                    self.logger.info(f"Progress: {completed_count}/{len(tasks)} evaluations completed")

        workers = min(max_workers, len(tasks))

        if all_llms_via_api:
            self.logger.info(f"All LLMs use API - parallel evaluation with {workers} workers")
            with ThreadPoolExecutor(max_workers=workers) as executor:
                future_to_task = {}
                for llm_name, directory, sample_idx, sample in tasks:
                    future = executor.submit(
                        self.evaluate_single_task,
                        llm_name,
                        directory,
                        sample_idx,
                        sample,
                    )
                    future_to_task[future] = (llm_name, directory)

                for future in as_completed(future_to_task):
                    llm_name, directory = future_to_task[future]
                    try:
                        sanitized_llm, sanitized_dir, result = future.result()
                        process_result(sanitized_llm, sanitized_dir, result)
                    except Exception as e:
                        self.logger.error(f"Evaluation failed for {llm_name} on {directory.name}: {e}")
                        raise
        else:
            self.logger.info("Some LLMs are local/GPU - sequential evaluation")
            for llm_name, directory, sample_idx, sample in tasks:
                try:
                    sanitized_llm, sanitized_dir, result = self.evaluate_single_task(
                        llm_name, directory, sample_idx, sample
                    )
                    process_result(sanitized_llm, sanitized_dir, result)
                except Exception as e:
                    self.logger.error(f"Evaluation failed for {llm_name} on {directory.name}: {e}")
                    raise

        dir_by_sanitized: dict[str, Path] = {self.sanitize_str_filename(d.name): d for d in samples_by_dir}
        for (sanitized_llm, sanitized_dir), results in results_by_llm_dir.items():
            directory_path = dir_by_sanitized[sanitized_dir]
            llm_name = next(n for n in self.llm_names if self.sanitize_str_filename(n) == sanitized_llm)
            results.sort(key=lambda r: r["sample_idx"])
            self._save_llm_directory_results(
                sanitized_llm, sanitized_dir, directory_path, llm_name, results
            )

    def calculate_and_save_means(self):
        """Calculate means per dataset and per LLM."""
        self.logger.info("Calculating means...")
        
        llm_means = {}
        for llm_name, directories in self.results.items():
            accuracies = [data["accuracy"] for data in directories.values()]
            total_samples = sum(data["total_samples"] for data in directories.values())
            total_correct = sum(data["correct_answers"] for data in directories.values())
            
            llm_means[llm_name] = {
                "mean_accuracy": sum(accuracies) / len(accuracies) if accuracies else 0.0,
                "weighted_accuracy": total_correct / total_samples if total_samples > 0 else 0.0,
                "total_samples": total_samples,
                "total_correct": total_correct,
                "num_directories": len(directories),
                "directory_accuracies": {dir_name: data["accuracy"] for dir_name, data in directories.items()}
            }
        
        directory_means = defaultdict(dict)
        all_directories = set()
        for llm_results in self.results.values():
            all_directories.update(llm_results.keys())
        
        for directory in all_directories:
            accuracies = []
            total_samples = 0
            total_correct = 0
            
            for llm_name, llm_results in self.results.items():
                if directory in llm_results:
                    data = llm_results[directory]
                    accuracies.append(data["accuracy"])
                    total_samples += data["total_samples"]
                    total_correct += data["correct_answers"]
            
            if accuracies:
                directory_means[directory] = {
                    "mean_accuracy": sum(accuracies) / len(accuracies),
                    "weighted_accuracy": total_correct / total_samples if total_samples > 0 else 0.0,
                    "total_samples": total_samples,
                    "total_correct": total_correct,
                    "num_llms": len(accuracies),
                    "llm_accuracies": {}
                }
                
                for llm_name, llm_results in self.results.items():
                    if directory in llm_results:
                        directory_means[directory]["llm_accuracies"][llm_name] = llm_results[directory]["accuracy"]
        
        all_accuracies = []
        total_samples_overall = 0
        total_correct_overall = 0
        
        for llm_results in self.results.values():
            for data in llm_results.values():
                all_accuracies.append(data["accuracy"])
                total_samples_overall += data["total_samples"]
                total_correct_overall += data["correct_answers"]
        
        dataset_mean = {
            "dataset_name": self.dataset_name,
            "mean_accuracy": sum(all_accuracies) / len(all_accuracies) if all_accuracies else 0.0,
            "weighted_accuracy": total_correct_overall / total_samples_overall if total_samples_overall > 0 else 0.0,
            "total_samples": total_samples_overall,
            "total_correct": total_correct_overall,
            "num_llms": len(self.llm_names),
            "num_directories": len(all_directories),
            "total_evaluations": len(all_accuracies)
        }
        
        summary = {
            "dataset_summary": dataset_mean,
            "llm_means": llm_means,
            "directory_means": dict(directory_means),
            "detailed_results": dict(self.results)
        }
        
        summary_file = self.output_path / "evaluation_summary.json"

        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)
        
        self.logger.info(f"Saved evaluation summary to {summary_file}")
        
        self.logger.info(f"{'='*60}")
        self.logger.info(f"EVALUATION SUMMARY - Dataset: {self.dataset_name}")
        self.logger.info(f"{'='*60}")
        self.logger.info(f"Overall Dataset Accuracy: {dataset_mean['weighted_accuracy']:.3f}")
        self.logger.info(f"Total Samples: {dataset_mean['total_samples']}")
        self.logger.info(f"Total Correct: {dataset_mean['total_correct']}")
        
        self.logger.info("Per-LLM Results:")
        for llm_name, data in llm_means.items():
            self.logger.info(f"  {llm_name}: {data['weighted_accuracy']:.3f} ({data['total_correct']}/{data['total_samples']})")
        
        self.logger.info("Per-Directory Results:")
        for dir_name, data in directory_means.items():
            self.logger.info(f"  {dir_name}: {data['weighted_accuracy']:.3f} ({data['total_correct']}/{data['total_samples']})")

def main():
    matplotlib.use('Agg')
    
    parser = argparse.ArgumentParser(
        description="Evaluate multiple LLMs on exam samples from multiple directories in parallel"
    )
    parser.add_argument(
        "--directories",
        nargs='+',
        required=True,
        help="Paths to directories containing generated_samples.yaml files"
    )
    parser.add_argument(
        "--dataset_name",
        required=True,
        help="Name of the dataset class to use"
    )
    parser.add_argument(
        "--llm_names",
        nargs='+',
        required=True,
        help="List of LLM names to evaluate"
    )
    parser.add_argument(
        "--output_path",
        default="evaluation_results",
        help="Output path for results (default: evaluation_results)"
    )
    parser.add_argument(
        "--max_workers",
        type=int,
        default=16,
        help="Maximum number of parallel workers (default: 16)"
    )
    parser.add_argument(
        "--use_raw_ts",
        action="store_true",
        help="Use raw time series in questiones instead of images"
    )
    parser.add_argument(
        "--metrics_only",
        action="store_true",
        help="Calculate metrics from existing results without running LLM inference"
    )
    
    args = parser.parse_args()

    output_path = Path(args.output_path) / args.dataset_name
    directories = [Path(directory) for directory in args.directories]
    
    logging_dir = output_path / "logs"
    logging_dir.mkdir(parents=True, exist_ok=True)
    log_filename = datetime.now().strftime("%Y-%m-%d-%H-%M-%S") + ".log"
    logger = LoggerWrapper(logging_dir / log_filename)

    valid_directories = []
    for directory in directories:
        if directory.exists():
            if args.metrics_only:
                # For metrics only, just check if directory exists
                valid_directories.append(directory)
            else:
                # For normal evaluation, check for samples file
                samples_file = directory / "generated_samples.yaml"
                if samples_file.exists():
                    valid_directories.append(directory)
                else:
                    logger.warning(f"No generated_samples.yaml found in {directory}")
        else:
            logger.warning(f"Directory {directory} does not exist")
    
    if not valid_directories:
        logger.error("No valid directories found")
        sys.exit(1)
    
    logger.info(f"Found {len(valid_directories)} valid directories")
    
    evaluator = ParallelLLMEvaluator(
        llm_names=args.llm_names,
        dataset_name=args.dataset_name,
        output_path=output_path,
        use_raw_ts=args.use_raw_ts,
        logger=logger
    )
    
    if args.metrics_only:
        evaluator.load_existing_results(valid_directories)
    else:
        evaluator.evaluate_all(valid_directories, args.max_workers)
    
    evaluator.calculate_and_save_means()
    
    logger.info(f"Complete! Results saved to: {evaluator.output_path}")

if __name__ == "__main__":
    main()