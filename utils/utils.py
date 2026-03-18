import importlib.util
from pathlib import Path
import sys
import base64
import io
from enum import Enum
from typing import Any, Callable
import matplotlib.pyplot as plt

from user_input.base_dataset import BaseDataset

# type alias for sample dictionary
Sample = dict[str, Any]

USER_INPUT_DIR = Path("user_input")

class MessageType(str, Enum):
    GENERATION = "generation"
    EXAM = "exam"
    ERROR = "error"
    COMPRESSED = "compressed"

def load_class_instance_from_file(folder: str, filename: str = "user_dataset.py", class_name: str = "UserDataset") -> BaseDataset:
    """Load a class instance from a file as Python module."""
    path = USER_INPUT_DIR / folder / filename
    module_name = f"{folder}_user_dataset"
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    cls = getattr(module, class_name)
    return cls()

def encode_image_to_base64(fig: plt.Figure, dpi: int = 50) -> str:
    """Convert matplotlib figure to base64 encoded string for image embedding by LLMs."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format='png', dpi=dpi, bbox_inches='tight')
    buffer.seek(0)
    image_base64 = base64.b64encode(buffer.read()).decode('utf-8')
    buffer.close()
    return image_base64


def _default_series_to_image_b64(ts_data, user_dataset: BaseDataset) -> str:
    """Plot time series data and encode it to base64 string."""
    fig = user_dataset.get_figure(ts_data)
    image_b64 = encode_image_to_base64(fig)
    plt.close(fig)
    return image_b64


def format_question_prompt_structured(
    sample: Sample,
    user_dataset: BaseDataset,
    use_raw_ts: bool = False,
    series_to_image_b64: Callable[[Any], str] | None = None,
) -> list[dict]:
    """Format a question prompt for a given sample. Create a structured prompt ready to be used by LLMs.
    
    Args:
        sample: The sample to format the prompt for
        user_dataset: The dataset to use for the prompt creation and image encoding
        use_raw_ts: Whether to use the raw time series data or the image encoded time series data
        series_to_image_b64: A function to encode the time series data to an image
        
    Returns:
        Structured prompt ready to be used by LLMs
    """

    options_string = "\n".join(
        [f"{chr(65 + i)}) {option}" for i, option in enumerate(sample["options"])]
    )

    student_prompt = f"""You are a model that answers time series related questions, respond to the following question of type {sample["question_type"]}.\n\nIn your answer include your final choice by writing your the letter of chosen option in [] e.g. [A]. You answer can contain reasoning, but absolutelly do not include their letter in [].\n\n{sample["question"]}.\n\nChoose From Following Options:\n{options_string}\n\n"""

    if "question_hint" in sample:
        student_prompt += f"""Here is a hint that might help you: \n{sample["question_hint"]}.\n"""

    if "relevant_concepts" in sample:
        student_prompt += f"""Here are some relevant concepts: \n{sample["relevant_concepts"]}\n"""

    image_encoder = series_to_image_b64 or (lambda ts: _default_series_to_image_b64(ts, user_dataset))

    if not use_raw_ts:
        content = []
        if "ts" in sample:
            student_prompt += "The time series is on the picture.\n"
            content.append({"type": "text", "text": student_prompt})
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{image_encoder(sample['ts'])}"},
                }
            )
        else:
            student_prompt += "The two time series are on the pictures.\n"
            content.append({"type": "text", "text": student_prompt})
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{image_encoder(sample['ts1'])}"},
                }
            )
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{image_encoder(sample['ts2'])}"},
                }
            )
    else:
        if "ts" in sample:
            student_prompt += f"""Here is the time series: \n{sample["ts"]}.\n"""
        else:
            student_prompt += f"""Here are 2 time series: \n{sample["ts1"]}\nand\n {sample["ts2"]}.\n"""
        content = [{"type": "text", "text": student_prompt}]

    return content


def evaluate_response(sample: Sample, response: str) -> Sample:
    """Evaluate a response to a question and store the results in the sample dictionary."""
    # evaluate the response and store the results
    sample['response'] = response

    letters = {'A', 'B', 'C', 'D'}
    answer_option_letter = chr(sample['options'].index(sample['answer']) + 65)
    other_letters = letters - {answer_option_letter}
    # check if correct answer is present and all other options are not in response
    correct = f'[{answer_option_letter}]'.lower() in response.lower() and \
                all([f'[{letter}]'.lower() not in response.lower() for letter in other_letters])
    sample['correct'] = correct

    for key in ['ts', 'ts1', 'ts2']:
        if key in sample:
            del sample[key]

    return sample

def calculate_metric(results: list[Sample], metric: str = 'accuracy') -> float:
    """Calculate a metric based on the results."""
    if metric == 'accuracy':
        total = len(results)
        if total == 0:
            return 0.0
        correct = sum([1 for result in results if result['correct']])
        return correct / total
    else:
        raise ValueError(f'Metric {metric} is not supported')