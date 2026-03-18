import inspect
import copy
import argparse
import json
import random
import yaml
from datetime import datetime
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import re

import utils.autonomous_generation.template_examples as template_examples
from utils.autonomous_generation.exam_compiler import ExamCompiler
from utils.autonomous_generation.logger_wrapper import LoggerWrapper
from utils.autonomous_generation.llm_api import LLM_API, BaseLLM, load_llms
from utils.autonomous_generation.prompt import (
    SYSTEM_PROMPT_TEMPLATE,
    EXAM_PROMPT_TEMPLATE,
    VERIFIER_PROMPT_TEMPLATE,
    CONCEPT_PROMPT_TEMPLATE,
    FAILURE_MODES_PROMPT_TEMPLATE,
    DETRACTORS_PROMPT_TEMPLATE,
    COMPRESSION_SYSTEM_PROMPT,
    COMPRESSION_PROMPT_TEMPLATE
)
from utils.utils import (
    load_class_instance_from_file,
    MessageType,
    Sample,
    evaluate_response,
    calculate_metric,
    format_question_prompt_structured,
    USER_INPUT_DIR,
)
from utils.gui_feedback import get_user_feedback_gui

class AutomateExamGenerator:
    def __init__(
        self,
        generator_llm: str,
        verifier_llm: str,
        student_llms: list[str],
        concept_llm: str,
        num_questions: int,
        num_templates: int,
        new_templates_every_question: bool,
        exam_type: str,
        dataset_name: str,
        max_attempts: int,
        use_rag: bool,
        rag_type: str,
        use_detractors: bool,
        human_in_loop: bool,
        samples_per_student: int,
        logger: LoggerWrapper,
        run_dir: Path,
        use_compression: bool,
        compressor_llm: str,
        use_raw_ts: bool
    ):
        """
        Initialize the AutomateExamGenerator with configuration parameters.
        
        Args:
            generator_llm: Name of the LLM for generating exam questions
            verifier_llm: Name of the LLM for verifying exam validity
            student_llms: List of student LLM names for evaluating exams
            concept_llm: Name of the LLM for concept generation
            num_questions: Number of questions to generate
            num_templates: Number of templates to use
            new_templates_every_question: Whether to load new templates for each question
            exam_type: Type of exam to generate
            dataset_name: Name of the dataset to use
            max_attempts: Maximum attempts to generate a valid exam
            use_rag: Whether to use RAG for concept generation
            rag_type: Type of RAG to use (web or document)
            use_detractors: Whether to use detractors in MCQ
            human_in_loop: Whether to include human review in the loop
            samples_per_student: Number of samples per student for evaluation
            logger: Logger instance for logging
            run_dir: Directory for saving generated exams and results
            use_compression: Whether to use exam compression
            compressor_llm: Name of the LLM for compression
            use_raw_ts: Whether to use raw time series instead of images
        """
        self.exam_type = exam_type
        self.logger = logger
        self.run_dir = run_dir

        self.num_questions = num_questions

        self.student_llms_names = student_llms  # sorted by capacity low -> high
        
        self.generator_llm = load_llms(generator_llm)
        self.verifier_llm = load_llms(verifier_llm)
        self.student_llms = load_llms(student_llms)
        self.concept_llm = load_llms(concept_llm)
        if use_compression:
            assert compressor_llm is not None, "compressor_llm is required when use_compression is True"
            self.compressor_llm = load_llms(compressor_llm)

        self.new_templates_every_question = new_templates_every_question
        self.num_templates = num_templates
        self.common_context_examples = self.load_existing_exams(num_templates)
        
        self.user_dataset = load_class_instance_from_file(dataset_name)
        self.dataset_describe = self.user_dataset.describe()

        with open(USER_INPUT_DIR / dataset_name / "user_info.txt", "r") as file:
            self.user_info_text = file.read()
                
        self.compiler = ExamCompiler(self.user_dataset)
        self.max_attempts = max_attempts
        self.samples_per_student = samples_per_student

        self.use_rag = use_rag
        self.use_detractors = use_detractors
        
        if self.use_rag:
            from utils.autonomous_generation.RAG import ConceptRAG
            dataset_dir = USER_INPUT_DIR / dataset_name

            self.rag = ConceptRAG(
                concept_llm=self.concept_llm,
                rag_type=rag_type,
                logger=logger,
                exam_type=self.exam_type,
                user_info_text=self.user_info_text,
                document_dir=dataset_dir,
            )
        else:
            self.rag = None
        
        self.human_in_loop = human_in_loop
        self.use_raw_ts = use_raw_ts
        
        self.use_compression = use_compression
        
    def load_existing_exams(self, num_templates: int | None = None) -> list[str]:
        """
        Load existing exam templates from the template examples module.
        
        Args:
            num_templates: Number of templates to load (optional, loads all if None)
            
        Returns:
            List of template source code strings, randomly selected
        """

        available_templates = []
        template_idx = 1
        while True:
            function_name = f"question_{template_idx}"
            func = getattr(template_examples, function_name, None)
            if func is None:
                break
            available_templates.append(function_name)
            template_idx += 1

        total_available = len(available_templates)
        self.logger.info(f"Found {total_available} available demo exam templates")

        if num_templates is None or num_templates > total_available:
            num_templates = total_available
        selected_functions = random.sample(available_templates, num_templates)

        templates = []
        for function_name in selected_functions:
            try:
                func = getattr(template_examples, function_name)
                source_code = inspect.getsource(func)
                templates.append(source_code)
            except Exception as e:
                raise ValueError(
                    f"[ERROR] Error retrieving source for '{function_name}': {e}"
                )

        self.logger.info(f"Randomly loaded {len(templates)} demo exam templates")
        return templates
    
    def format_system_prompt(self) -> str:
        """Generate the system prompt for the generator LLM."""
        if self.new_templates_every_question:
            context_examples = self.load_existing_exams(self.num_templates)
        else:
            context_examples = self.common_context_examples
            
        return SYSTEM_PROMPT_TEMPLATE.format(
            exam_type=self.exam_type,
            context_examples=context_examples,
        )

    def format_exam_prompt(self, concept_conversation: str, concept_no: int) -> str:
        """
        Generate exam prompt based on context examples and concept information.
        
        Args:
            concept_conversation: The concept discussion to include in the prompt
            concept_no: The concept number to reference
            
        Returns:
            Formatted exam prompt string for the LLM
        """
        return EXAM_PROMPT_TEMPLATE.format(
            user_info_text=self.user_info_text,
            concept_conversation=concept_conversation,
            concept_no=concept_no,
            dataset_describe=self.dataset_describe,
        )

    def format_verifier_prompt(self, exam_template: str) -> str:
        """
        Generate prompt for the LLM verifier.
        
        Args:
            exam_template: The exam template to verify
            
        Returns:
            Formatted verifier prompt string
        """
        return VERIFIER_PROMPT_TEMPLATE.format(
            exam_type=self.exam_type, exam_template=exam_template
        )

    def format_concept_prompt(self) -> str:
        """
        Generate prompt for concept generation.
        
        Returns:
            Formatted concept prompt string
        """
        return CONCEPT_PROMPT_TEMPLATE.format(exam_type=self.exam_type, user_info=self.user_info_text)

    def format_compression_prompt(self, old_compressed: str, bad_exam: str, regeneration_prompt: str) -> str:
        """
        Format prompt for exam compression.
        
        Args:
            old_compressed: Previously compressed content
            bad_exam: Exam that failed validation
            regeneration_prompt: Prompt for regeneration
            
        Returns:
            Formatted compression prompt string
        """
        return COMPRESSION_PROMPT_TEMPLATE.format(
            old_compressed=old_compressed , bad_exam=bad_exam, error_reason=regeneration_prompt
        )

    def llm_verify_exam(self, exam_template: str) -> str:
        """
        Verify exam template using defined criteria through the verifier LLM.
        
        Args:
            exam_template: The exam template to verify
            
        Returns:
            Verifier response string
        """

        verifier_prompt = self.format_verifier_prompt(exam_template)
        messages = [{"role": "user", "content": verifier_prompt}]

        response = self.verifier_llm.completion(messages)
        return response

    def answer_exam(self, samples: list[Sample], llm: BaseLLM) -> dict:
        """
        Evaluate LLM performance on exam samples.
        
        Args:
            samples: List of formatted exam samples
            llm: LLM object to evaluate
            
        Returns:
            Dictionary containing accuracy and responses
        """

        results = {}
        responses = []

        for sample in samples:
            question_prompt = format_question_prompt_structured(sample, self.user_dataset, self.use_raw_ts)
            message = [{"role": "user", "content": question_prompt}]
            
            response_str = llm.completion(message)
            sample = evaluate_response(sample, response_str)  # update the sample with new fields
            responses.append(response_str)

        accuracy = calculate_metric(samples)

        results["responses"] = responses
        results["accuracy"] = accuracy

        return results

    def check_exam_validity_via_students(self, samples: list[Sample]) -> tuple[bool, dict]:
        """
        Check if the exam is valid by testing with students of varying capacity.
        
        Args:
            samples: List of exam samples to test
            
        Returns:
            Tuple of (validity_result, student_results_dict)
        """
        # Parallelize only when all student LLMs use the API (no local/GPU models)
        student_results = dict()
        all_students_via_api = all(
            isinstance(llm, LLM_API) for llm in self.student_llms
        )
        if all_students_via_api:
            with ThreadPoolExecutor() as executor:
                future_to_student = {
                    executor.submit(
                        self.answer_exam,
                        copy.deepcopy(samples),
                        student_llm,
                    ): student_llm
                    for student_llm in self.student_llms
                }
                for future in as_completed(future_to_student):
                    student_llm = future_to_student[future]
                    try:
                        result = future.result()
                        student_results[student_llm.model_name] = result
                        self.logger.info(
                            f"Student {student_llm.model_name} accuracy: {result['accuracy']}"
                        )
                    except Exception as exc:
                        self.logger.exception(
                            f"Student {student_llm.model_name} raised an exception: {exc}"
                        )
                        raise
        else:
            for student_llm in self.student_llms:
                samples_student = copy.deepcopy(samples)
                student_results[student_llm.model_name] = self.answer_exam(
                    samples_student, student_llm
                )
                self.logger.info(
                    f"Student {student_llm.model_name} accuracy: {student_results[student_llm.model_name]['accuracy']}"
                )
        
        result = True

        for i in range(len(self.student_llms_names) - 1):
            weaker_student = self.student_llms_names[i]
            stronger_student = self.student_llms_names[i + 1]

            if not (
                student_results[weaker_student]["accuracy"]
                <= student_results[stronger_student]["accuracy"]
            ):
                result = False

        return result, student_results

    def save_exam(self):
        """
        Save generated exams and results to JSON files in the run directory.
        """
        exam_file_path = self.run_dir / f"{self.exam_type}_exam.json"
        weak_exam_file_path = self.run_dir / f"{self.exam_type}_weak_exam.json"
        exam_results_file_path = self.run_dir / f"{self.exam_type}_exam_results.json"
        weak_exam_results_file_path = self.run_dir / f"{self.exam_type}_weak_exam_results.json"

        with open(exam_file_path, "w") as f:
            json.dump(self.exams, f, indent=4)
        with open(weak_exam_file_path, "w") as f:
            json.dump(self.weak_exams, f, indent=4)
        with open(exam_results_file_path, "w") as f:
            json.dump(self.exams_results, f, indent=4)
        with open(weak_exam_results_file_path, "w") as f:
            json.dump(self.weak_exams_results, f, indent=4)

    def get_concept_conversation(self) -> str:
        """
        Get concept conversation either through RAG or direct LLM generation.
        
        Returns:
            Concept conversation string for use in exam generation
        """
        if self.use_rag:
            query = f"{self.exam_type} time series concepts"
            response = self.rag.run(query)
        else:
            concept_prompt = self.format_concept_prompt()
            message = [{"role": "user", "content": concept_prompt}]
            response = self.concept_llm.completion(message)
            
        self.logger.info(f"Concept conversation: {response}")
        return response

    def _select_concept_number(self, concept_conversation: str) -> int:
        """
        Select one valid concept number from the concept conversation.
        Falls back to 1 if no numbered concepts are detected.
        """
        concept_numbers = []
        for line in concept_conversation.splitlines():
            line = line.strip()
            if not line:
                continue

            match = re.match(r"^(\d+)\s*[\.\)]\s+", line)
            if match:
                concept_numbers.append(int(match.group(1)))
                continue

            match = re.match(r"^concept\s+(\d+)\s*[:\-]\s+", line, flags=re.IGNORECASE)
            if match:
                concept_numbers.append(int(match.group(1)))

        concept_numbers.sort()
        if not concept_numbers:
            self.logger.warning(
                "No numbered concepts detected; defaulting to concept number 1."
            )
            return 1

        concept_no = random.choice(concept_numbers)
        self.logger.info(
            f"Detected concept numbers {concept_numbers}; selected concept number: {concept_no}"
        )
        return concept_no

    def generate_exam(self):
        """
        Generate the multiple questions with TimeSeriesExamAgent.
        
        Returns:
            Tuple of (valid_exams, weak_exams) lists
        """
        self.exams = []
        self.weak_exams = []
        self.exams_results = []
        self.weak_exams_results = []

        concept_conversation = self.get_concept_conversation()

        for i in range(self.num_questions):
            self.logger.info(f"Generating question {i + 1}/{self.num_questions}")
            try:
                self._generate_single_question(concept_conversation, i + 1)
            except Exception as e:
                self.logger.error(
                    f"Error generating question {i + 1}: {e}"
                )
                continue

        self.save_exam()
        self.logger.info(f"Exams saved to {self.run_dir}")
        self.logger.info(
            f"Generated {len(self.exams)} valid exams and {len(self.weak_exams)} weak exams."
        )

        return self.exams, self.weak_exams

    def _generate_single_question(self, concept_conversation: str, question_number: int):
        """
        Generate a single exam question with validation and retry logic.
        
        Args:
            concept_conversation: The concept discussion to use for generation
            question_number: The question number being generated (for logging)
        """

        concept_no = self._select_concept_number(concept_conversation)

        system_prompt = self.format_system_prompt()
        generation_prompt = self.format_exam_prompt(concept_conversation, concept_no)
        conversation_history = [
            {"role": "system", "content": system_prompt, "msg_type": MessageType.GENERATION},
            {"role": "user", "content": generation_prompt, "msg_type": MessageType.GENERATION},
        ]

        exam_generated_flag = False
        detractor_used = False
        for j in range(self.max_attempts):
            self.logger.info(f"Attempt {j + 1}/{self.max_attempts} to generate exam")
            
            # step 0: compress the conversation (last exam and error) if enabled
            if j >= 2 and self.use_compression:
                c1 = conversation_history[-4]["msg_type"] == MessageType.EXAM
                c2 = conversation_history[-3]["msg_type"] == MessageType.ERROR
                if not (c1 and c2):
                    self.logger.error("Message history format error for compression, turning off compression.")
                    self.logger.debug(
                        f"Compression history message types: {[m['msg_type'] for m in conversation_history]}"
                    )
                    self.use_compression = False
                    continue
                
                old_compressed = conversation_history[-5]["content"] if conversation_history[-5]["msg_type"] == MessageType.COMPRESSED else ""
                bad_exam = conversation_history[-4]["content"]
                error_reason = conversation_history[-3]["content"]
                
                compression_prompt = self.format_compression_prompt(old_compressed, bad_exam, error_reason)
                
                new_compressed = self.compressor_llm.completion([
                    {"role": "system", "content": COMPRESSION_SYSTEM_PROMPT},
                    {"role": "user", "content": compression_prompt},
                ])

                # update the conversation history with the new compressed message
                conversation_history = conversation_history[:-5] + [
                    {"role": "user", "content": new_compressed, "msg_type": MessageType.COMPRESSED},
                ] + conversation_history[-2:]
                
            
            if j == 0:
                response = self.generator_llm.completion(conversation_history, reasoning_effort="medium")
            else:
                response = self.generator_llm.completion(conversation_history)

            # remove the python code block and the ```
            exam = response.replace("python\n", "", 1).replace("```", "")

            conversation_history.append({"role": "assistant", "content": exam, "msg_type": MessageType.EXAM})

            # step 1: check if the exam is valid
            self.logger.info(f"Compiling and sampling exam.")
            status, samples_or_error = self.compiler.compile_and_sample(exam, self.samples_per_student)

            self.logger.info(f"Exam: {exam}")
            # If set, create failure modes, possible detractors and modify the template to implement the failure modes
            if status and self.use_detractors and not detractor_used:
                detractor_conversation = conversation_history.copy()
                
                detractor_conversation.append(
                    {"role": "user", "content": FAILURE_MODES_PROMPT_TEMPLATE}
                )
                mode_response = self.generator_llm.completion(detractor_conversation)

                self.failure_modes = mode_response
                self.logger.info(self.failure_modes)

                detractor_conversation.append(
                    {"role": "assistant", "content": self.failure_modes}
                )

                detractor_conversation.append(
                    {"role": "user", "content": DETRACTORS_PROMPT_TEMPLATE}
                )

                detracted_exam = self.generator_llm.completion(detractor_conversation)
                self.logger.info(detracted_exam)

                conversation_history[-1]["content"] = detracted_exam # update last assistant message in the main conversation
                detractor_used = True

            # If the exam is invalid, regenerate it
            if not status:
                self.logger.info(
                    "Invalid exam generated (compile error), regenerating exam."
                )
                self.logger.info("Error message: " + samples_or_error)
                samples_or_error += (
                    "\n\nYou made an error in the exam, regenerate it please."
                )
                conversation_history.append(
                    {"role": "user", "content": samples_or_error, "msg_type": MessageType.ERROR}
                )
                continue

            # step 2: run LLM verifier
            verifier_response = self.llm_verify_exam(exam)
            # If the LLM verifier has objections, regenerate it
            if verifier_response != "1":
                self.logger.info(
                    f"Invalid exam generated (verifier LLM rejected), regenerating exam.\nVerifier response: \n{verifier_response}"
                )
                verifier_response += (
                    "\n\nYour exam is incorrect, regenerate it please."
                )
                conversation_history.append(
                    {"role": "user", "content": verifier_response, "msg_type": MessageType.ERROR}
                )

                continue
            
            # If human in the loop is enabled, ask the human to review the exam
            if self.human_in_loop:
                self.logger.info("Human in the loop is enabled, please review the generated exam.")
                try:
                    user_input = get_user_feedback_gui(exam, f"Exam Review - Question {question_number}", logger=self.logger)
                except Exception as e:
                    self.logger.error(f"Error in GUI feedback: {e}")
                    self.logger.info("Falling back to console input...")
                    self.logger.info(f"Generated Exam:\n{exam}\n")
                    user_input = input("Is this exam ok? (y-accept / n-reject / your feedback to regenerate): ")

                if user_input.lower() == "y" or user_input.lower() == "accept":
                    self.logger.info("Exam accepted by human reviewer.")
                elif user_input.lower() == "n" or user_input.lower() == "reject":
                    self.logger.info("Human requested complete regeneration; dropping the exam.")
                    break
                else:
                    self.logger.info("Regenerating exam based on human feedback.")
                    
                    human_response = f"Human feedback:\n{user_input}\n\nRegenerate the exam."
                    conversation_history.append({"role": "user", "content": human_response, "msg_type": MessageType.ERROR})

                    self.logger.info(f"human feedback: {human_response}")
                    continue

            # step 3: check the exam validity via students
            passed, results = self.check_exam_validity_via_students(samples_or_error)
            self.logger.debug(f"Students results: {results}")
            if not passed:
                self.logger.info(
                    "Invalid exam generated, weaker student has higher accuracy than stronger student, appending to weak_exams"
                )
                self.weak_exams.append(exam)
                self.weak_exams_results.append(results)
            else:
                self.logger.info("Valid exam generated")
                self.exams.append(exam)
                self.exams_results.append(results)
            
            self.save_exam()

            exam_generated_flag = True
            break  # break out of the loop if a valid exam is generated

        if not exam_generated_flag:
            self.logger.info(
                f"Failed to generate a valid exam after {self.max_attempts} attempts"
            )


def main():
    parser = argparse.ArgumentParser(description="Automate Exam Generator")
    parser.add_argument("--config", type=str, default=None, help="Path to a YAML config file. All fields below can be set there; CLI flags override config values.")
    # Individual overrides (all optional when a config file is provided)
    parser.add_argument("--generator_llm", type=str, default=None, help="LLM name for generating the exam")
    parser.add_argument("--verifier_llm", type=str, default=None, help="LLM name for verifying the exam")
    parser.add_argument("--student_llms", type=str, nargs="+", default=None, help="List of student LLM names")
    parser.add_argument("--concept_llm", type=str, default=None, help="LLM name for getting relevant concepts via RAG")
    parser.add_argument("--num_questions", type=int, default=None, help="Number of questions to generate")
    parser.add_argument("--num_templates", type=int, default=None, help="Number of existing templates to use")
    parser.add_argument("--new_templates_every_question", action="store_true", default=None, help="Use new templates for every question")
    parser.add_argument("--exam_type", type=str, default=None, help="Type of the exam (e.g. finance)")
    parser.add_argument("--dataset_name", type=str, default=None, help="Name of the dataset to use")
    parser.add_argument("--output_dir", type=str, default=None, help="Path to save logs and generated exam")
    parser.add_argument("--max_attempts", type=int, default=None, help="Maximum attempts to generate a valid exam")
    parser.add_argument("--use_rag", action="store_true", default=None, help="Use RAG to augment concept generation")
    parser.add_argument("--rag_type", type=str, default=None, help="web or document")
    parser.add_argument("--use_detractors", action="store_true", default=None, help="Use detractors to trick MCQ")
    parser.add_argument("--use_compression", action="store_true", default=None, help="Use exam compression")
    parser.add_argument("--compressor_llm", type=str, default=None, help="LLM for exam compression")
    parser.add_argument("--human_in_loop", action="store_true", default=None, help="Use human in the loop")
    parser.add_argument("--use_raw_ts", action="store_true", default=None, help="Use raw time series instead of images")
    parser.add_argument("--samples_per_student", type=int, default=None, help="Number of samples per student")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility (does not control LLM sampling)")

    args = parser.parse_args()

    # Load config file and merge with CLI args (CLI takes precedence)
    cfg: dict = {}
    if args.config is not None:
        with open(args.config, "r") as f:
            cfg = yaml.safe_load(f) or {}

    def _get(field, default=None):
        """Return CLI value if explicitly set, otherwise fall back to config, then default."""
        cli_val = getattr(args, field, None)
        if cli_val is not None:
            return cli_val
        return cfg.get(field, default)

    # Required fields
    generator_llm = _get("generator_llm")
    verifier_llm = _get("verifier_llm")
    student_llms = _get("student_llms")
    concept_llm = _get("concept_llm")
    exam_type = _get("exam_type")
    dataset_name = _get("dataset_name")
    for name, val in [("generator_llm", generator_llm), ("verifier_llm", verifier_llm),
                      ("student_llms", student_llms), ("concept_llm", concept_llm), ("exam_type", exam_type), ("dataset_name", dataset_name)]:
        if not val:
            parser.error(f"--{name} is required (set via CLI or config file)")

    seed = _get("seed", 42)
    if seed is not None:
        random.seed(seed)

    output_dir = Path(_get("output_dir", "output"))
    run_id = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    run_dir = output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    log_file = run_dir / "generation.log"
    logger = LoggerWrapper(log_file)

    exam_generator = AutomateExamGenerator(
        generator_llm=generator_llm,
        verifier_llm=verifier_llm,
        student_llms=student_llms,
        concept_llm=concept_llm,
        num_questions=_get("num_questions", 5),
        num_templates=_get("num_templates", 3),
        new_templates_every_question=_get("new_templates_every_question", False),
        exam_type=exam_type,
        dataset_name=dataset_name,
        max_attempts=_get("max_attempts", 3),
        use_rag=_get("use_rag", False),
        rag_type=_get("rag_type", "web"),
        use_detractors=_get("use_detractors", False),
        human_in_loop=_get("human_in_loop", False),
        use_raw_ts=_get("use_raw_ts", False),
        logger=logger,
        run_dir=run_dir,
        use_compression=_get("use_compression", False),
        compressor_llm=_get("compressor_llm"),
        samples_per_student=_get("samples_per_student", 3),
    )

    logger.info("Starting the Automate Exam Generator...")
    logger.info(f"Config file: {args.config}")
    logger.info(f"Resolved arguments: generator_llm={generator_llm}, verifier_llm={verifier_llm}, "
                f"student_llms={student_llms}, seed={seed}")

    exam_generator.generate_exam()


if __name__ == "__main__":
    main()
