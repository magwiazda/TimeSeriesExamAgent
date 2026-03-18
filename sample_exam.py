#!/usr/bin/env python3
"""
Parallel script to generate samples from every exam in given output directories.
Uses ProcessPoolExecutor for parallelism. Class-based design.
"""

import os
import json
import yaml
import argparse
import sys
import shutil
from datetime import datetime
from typing import List, Dict, Any, Tuple
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from tqdm import tqdm
import numpy as np
import random

from utils.autonomous_generation.exam_compiler import ExamCompiler
from utils.autonomous_generation.logger_wrapper import LoggerWrapper
from utils.utils import load_class_instance_from_file, Sample
from user_input.base_dataset import BaseDataset


def _to_serializable(obj):
    """Convert numpy types to JSON-serializable Python types."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.int32, np.int64)):
        return int(obj)
    return obj


def _clean_dict(d):
    """Recursively clean dict for serialization."""
    if isinstance(d, dict):
        return {k: _clean_dict(v) for k, v in d.items()}
    if isinstance(d, list):
        return [_clean_dict(v) for v in d]
    return _to_serializable(d)


def _load_exams_from_dir(output_dir: Path) -> List[Tuple[str, int]]:
    """Load exam templates from a directory. Returns list of (template, index)."""
    if not output_dir.exists():
        return []
    exams = []
    idx = 0
    for filepath in sorted(output_dir.iterdir()):
        if filepath.is_file() and "exam.json" in filepath.name and "weak" not in filepath.name:
            try:
                with open(filepath, "r") as f:
                    exam_list = json.load(f)
                    for t in exam_list:
                        exams.append((t, idx))
                        idx += 1
            except (json.JSONDecodeError, FileNotFoundError):
                pass
    return exams


def _save_sample_plot(
    sample: Sample,
    plots_dir: Path,
    user_dataset: Any,
) -> None:
    """Generate and save plot for a single sample."""
    sid = sample.get("sample_id", "unknown")
    try:
        if "ts" in sample:
            fig = user_dataset.get_figure(np.array(sample["ts"]))
            fig.savefig(plots_dir / f"{sid}.png", dpi=150, bbox_inches="tight")
            plt.close(fig)
        elif "ts1" in sample and "ts2" in sample:
            fig1 = user_dataset.get_figure(np.array(sample["ts1"]))
            fig1.savefig(plots_dir / f"{sid}-1.png", dpi=150, bbox_inches="tight")
            plt.close(fig1)
            fig2 = user_dataset.get_figure(np.array(sample["ts2"]))
            fig2.savefig(plots_dir / f"{sid}-2.png", dpi=150, bbox_inches="tight")
            plt.close(fig2)
    except Exception:
        pass


class ParallelSampleExaminer:
    """
    Class to generate samples from exams in multiple directories in parallel.
    Uses ProcessPoolExecutor for template-level parallelism.
    """

    def __init__(
        self,
        output_dirs: List[str],
        dataset_name: str,
        num_samples_per_template: int = 1,
        save_plots: bool = True,
        logger: LoggerWrapper | None = None,
    ):
        self.output_dirs = [Path(d) for d in output_dirs]
        self.dataset_name = dataset_name
        self.num_samples_per_template = num_samples_per_template
        self.save_plots = save_plots

        if logger is not None:
            self.logger = logger
        else:
            log_dir = Path("sampling_logs")
            log_dir.mkdir(exist_ok=True)
            log_file = log_dir / (datetime.now().strftime("%Y-%m-%d-%H-%M-%S") + ".log")
            self.logger = LoggerWrapper(log_file)

    def _process_single_template_worker(self, output_dir: Path, exam_template: str, exam_index: int) -> Tuple[Path, List[Sample]]:
        """Worker for ProcessPoolExecutor. Processes one exam template: compile, sample, and optionally save plots. Returns (output_dir, samples) or (output_dir, []) on failure."""
        try:
            user_dataset = load_class_instance_from_file(self.dataset_name)
            compiler = ExamCompiler(user_dataset)
            success, result = compiler.compile_and_sample(exam_template, num_samples=self.num_samples_per_template)
            if success:
                for sample in result:
                    sample['exam_index'] = exam_index
                    try:
                        sample["exam_template"] = exam_template.encode("utf-8").decode(
                            "unicode_escape"
                        )
                    except Exception:
                        sample["exam_template"] = exam_template
                    if "sample_id" not in sample:
                        sample["sample_id"] = random.randint(0, 10**9)

                if self.save_plots:
                    plots_dir = output_dir / "plots"
                    for sample in result:
                        _save_sample_plot(sample, plots_dir, user_dataset)

                return (output_dir, result)
            else:
                self.logger.warning(f"Failed to generate sample from exam {exam_index}: {result}")
        except Exception:
            pass
        return (output_dir, [])

    def _write_directory_outputs(self, output_dir: Path, all_samples: List[Sample]) -> None:
        """Write generated_samples.yaml and generated_samples_lite.yaml for a directory."""
        if not all_samples:
            return

        all_samples.sort(key=lambda s: (s.get("exam_index", 0), s.get("sample_id", 0)))

        for sample in all_samples:
            if "sample_id" not in sample:
                sample["sample_id"] = random.randint(0, 10**12)

        output_file = output_dir / "generated_samples.yaml"
        samples_clean = [_clean_dict(s) for s in all_samples]
        with open(output_file, "w") as f:
            yaml.dump(samples_clean, f, default_flow_style=False, sort_keys=False)

        lite_samples = []
        for sample in all_samples:
            lite = {k: v for k, v in sample.items() if k not in ("ts", "ts1", "ts2")}
            lite_samples.append(_clean_dict(lite))
        lite_file = output_dir / "generated_samples_lite.yaml"
        with open(lite_file, "w") as f:
            yaml.dump(lite_samples, f, default_flow_style=False, sort_keys=False)

    def run(self, max_workers: int | None = None) -> Dict[str, int]:
        """
        Process all templates in parallel using ProcessPoolExecutor.
        Returns aggregated stats.
        """
        # Gather tasks: (output_dir, exam_template, exam_index)
        tasks = []
        dir_exam_count: Dict[Path, int] = {}
        for output_dir in self.output_dirs:
            exam_tuples = _load_exams_from_dir(output_dir)
            dir_exam_count[output_dir] = len(exam_tuples)
            for exam_template, exam_index in exam_tuples:
                tasks.append(
                    (
                        output_dir,
                        exam_template,
                        exam_index,
                    )
                )

        n_templates = len(tasks)
        if n_templates == 0:
            self.logger.warning("No templates to process")
            return {
                "processed_dirs": 0,
                "total_exams": 0,
                "total_expected": 0,
                "total_successful": 0,
                "total_failed": 0,
            }

        n_dirs = len([d for d in self.output_dirs if dir_exam_count.get(d, 0) > 0])
        workers = max_workers or min(n_templates, os.cpu_count() or 4)

        self.logger.info(f"Processing {n_templates} templates from {n_dirs} directories with {workers} workers")
        self.logger.info(f"Dataset: {self.dataset_name}")
        self.logger.info(f"Samples per template: {self.num_samples_per_template}")

        # Clear and create plots dirs before workers start (only if saving plots)
        if self.save_plots:
            for output_dir in self.output_dirs:
                if dir_exam_count.get(output_dir, 0) > 0:
                    plots_dir = output_dir / "plots"
                    if plots_dir.exists():
                        for fp in plots_dir.iterdir():
                            if fp.is_file() or fp.is_symlink():
                                fp.unlink()
                            elif fp.is_dir():
                                shutil.rmtree(fp)
                    plots_dir.mkdir(parents=True, exist_ok=True)


        # Aggregate samples by directory
        dir_samples: Dict[Path, List[Sample]] = {d: [] for d in self.output_dirs}
        total_expected = n_templates * self.num_samples_per_template
        total_successful = 0

        with ProcessPoolExecutor(max_workers=workers) as executor:
            future_to_task = {
                executor.submit(self._process_single_template_worker, *t): t
                for t in tasks
            }

            for future in tqdm(
                as_completed(future_to_task),
                total=n_templates,
                desc="Templates",
                unit="template",
            ):
                try:
                    output_dir, samples = future.result()
                    dir_samples[output_dir].extend(samples)
                    total_successful += len(samples)
                except Exception as e:
                    task = future_to_task[future]
                    self.logger.error(f"Error processing template in {task[0]}: {e}")

        # Write outputs per directory in separate process pool
        processed_dirs = 0
        write_tasks = []
        for output_dir in self.output_dirs:
            samples = dir_samples.get(output_dir, [])
            expected = dir_exam_count.get(output_dir, 0) * self.num_samples_per_template
            if expected > 0:
                processed_dirs += 1
                write_tasks.append((output_dir, samples))
                if samples:
                    self.logger.info(
                        f"{output_dir.name}: {len(samples)}/{expected} samples"
                    )
                else:
                    self.logger.warning(f"{output_dir.name}: No samples generated")

        write_workers = min(len(write_tasks), os.cpu_count() or 4) if write_tasks else 0
        if write_workers > 0:
            dirs, samples_list = zip(*write_tasks)
            with ProcessPoolExecutor(max_workers=write_workers) as write_executor:
                list(tqdm(
                    write_executor.map(
                        self._write_directory_outputs,
                        dirs,
                        samples_list,
                    ),
                    total=len(write_tasks),
                    desc="Writing",
                    unit="dir",
                ))

        total_failed = max(total_expected - total_successful, 0)
        self._log_summary(
            processed_dirs, n_dirs, n_templates, total_expected, total_successful, total_failed
        )
        return {
            "processed_dirs": processed_dirs,
            "total_exams": n_templates,
            "total_expected": total_expected,
            "total_successful": total_successful,
            "total_failed": total_failed,
        }

    def _log_summary(
        self,
        processed_dirs: int,
        total_dirs: int,
        total_exams: int,
        total_expected: int,
        total_successful: int,
        total_failed: int,
    ) -> None:
        self.logger.info("=" * 60)
        self.logger.info("OVERALL SUMMARY")
        self.logger.info("=" * 60)
        self.logger.info(f"Directories processed: {processed_dirs}/{total_dirs}")
        self.logger.info(f"Total exams: {total_exams}")
        self.logger.info(f"Total expected samples: {total_expected}")
        self.logger.info(f"Total successful: {total_successful}")
        self.logger.info(f"Total failed: {total_failed}")
        if total_expected > 0:
            rate = (total_successful / total_expected) * 100
            self.logger.info(f"Success rate: {rate:.1f}%")


def main():
    parser = argparse.ArgumentParser(
        description="Generate samples from every exam in given output directories (parallel)"
    )
    parser.add_argument(
        "--output_dirs",
        nargs="+",
        required=True,
        help="Paths to output directories containing exam JSON files",
    )
    parser.add_argument(
        "--dataset_name",
        required=True,
        help="Name of the dataset class for exam generation",
    )
    parser.add_argument(
        "--num_samples_per_template",
        type=int,
        default=1,
        help="Samples per exam template (default: 1)",
    )
    parser.add_argument(
        "--max_workers",
        type=int,
        default=None,
        help="Max parallel workers (default: min(num_templates, cpu_count))",
    )
    parser.add_argument(
        "--no_plot",
        action="store_true",
        help="Disable saving plots (default: save plots)",
    )
    args = parser.parse_args()

    examiner = ParallelSampleExaminer(
        output_dirs=args.output_dirs,
        dataset_name=args.dataset_name,
        num_samples_per_template=args.num_samples_per_template,
        save_plots=not args.no_plot,
    )
    result = examiner.run(max_workers=args.max_workers)

    if result["total_successful"] == 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
