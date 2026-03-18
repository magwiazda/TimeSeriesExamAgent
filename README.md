See also: [TimeSeriesExam](https://github.com/moment-timeseries-foundation-model/TimeSeriesExam)

# Domain-Specific Time Series Exam Generation System

![Pipeline Overview](assets/architecture.jpg)

## 🎯 Introduction

We introduce TimeSeriesExamAgent, a scalable and domain-agnostic framework for automatically generating and validating time series reasoning benchmarks.
Existing benchmarks lack scalability, are limited to a few specific domains, while
building them remains labor intensive. Automated solutions for benchmark creation have been proposed, but these typically rely on a single-step generation process
without verification, leading to lower-quality exams. Our framework addresses these limitations by enabling domain experts to easily create high-quality, domain-specific exams from their own datasets. A domain expert provides a dataset, a natural language description, and a simple data-loading method. The agent then orchestrates the generation pipeline, including creating question templates, robustness verification from multiple perspectives, and iterative refinement. 

## 🎯 Overview

This project implements an autonomous exam generation pipeline that:
- **Generates** domain-specific time series questions using state-of-the-art LLMs
- **Validates** questions through automated verification processes
- **Evaluates** LLM performance on time series reasoning tasks
- **Supports** multiple domains: medical, financial, weather and bearing

## 🏗️ System Architecture

### Core Components

1. **Autonomous Exam Generator (`time_series_exam_agent.py`)**
   - Multi-LLM pipeline with generator, verifier, and student models
   - Template-based question generation with domain-specific concepts
   - RAG (Retrieval-Augmented Generation) support for enhanced context
   - Human-in-the-loop validation option

2. **Exam Sampling (`sample_exam.py`)**
   - Creates samples from generated templates
   - Visualizes time series data for reference

4. **Model evaluation (`evaluate_llms.py`)**
   - Evaluates multiple LLMs on generated questions
   - Creates per model and per directory performance reports with models' answers and scores

### Key Features

- **Multi-Domain Support**: ecg (MITBIH and PTBXL), medical (MIMIC IV - Waveforms), financial (yfinance)
- **LLM-Agnostic**: Works with OpenAI GPT, Anthropic Claude, Google Gemini, and Hugging Face models
- **Automated Validation**: Multi-stage verification including syntax, logic, and domain relevance
- **Image Support**: Visual time series representation for vision-language models
- **Extensible Architecture**: Easy addition of new domains and datasets

## 🚀 Quick Start

### Installation

Supported operating systems:
 - Linux
 - macOS
 - Windows

```bash
git clone https://github.com/magwiazda/TimeSeriesExamAgent
cd TimeSeriesExamAgent

conda create --name tsea python=3.13
conda activate tsea

pip install -r requirements.txt
```

Linux / macOS:
```bash
export MPLBACKEND=Agg
export ANTHROPIC_API_KEY=sk-...
export OPENAI_API_KEY=sk-...
export HF_TOKEN=hf_...
export HUGGINGFACE_API_KEY=$HF_TOKEN
export GEMINI_API_KEY=...
```

Windows:
```ps1
$env:MPLBACKEND = "Agg"
$env:ANTHROPIC_API_KEY="..."
$env:OPENAI_API_KEY="..."
$env:HF_TOKEN="..."
$env:HUGGINGFACE_API_KEY = $env:HF_TOKEN
$env:GEMINI_API_KEY="..."
$env:DEEPSEEK_API_KEY="..."
```

### Basic Usage

#### Generate Exam Questions

```bash
python time_series_exam_agent.py --config tsea_config.yaml
```

#### Sample and Plot Questions from Templates

```bash
python sample_exam.py \
    --output_dirs output/... \
    --dataset_name ptbxl \
    --num_samples_per_template 5
```

#### Evaluate LLMs on generated questions

```bash
python evaluate_llms.py \
    --directories output/... \
    --dataset_name ptbxl \
    --llm_names gpt-4o huggingface/scaleway/google/gemma-3-27b-it  \
    --output_path evaluation_results
```


## 🔧 Configuration

### Command Line Arguments

#### Exam Generation (`time_series_exam_agent.py`)

| Argument | Description | Example |
|----------|-------------|---------|
| `--generator_llm` | LLM for question generation | `anthropic/claude-sonnet-4` |
| `--verifier_llm` | LLM for question validation | `gpt-4o` |
| `--student_llms` | LLMs to evaluate (space-separated) | `gpt-4o-mini gpt-4o` |
| `--num_questions` | Number of questions to generate | `5` |
| `--dataset_name` | Target dataset | `ptbxl`, `mitbih`, `yfinance` |
| `--exam_type` | Domain type | `ECG`, `medical`, `finance` |
| `--human_in_loop` | Enable human validation | `--human_in_loop` |
| `--use_rag` | Enable RAG for concept generation | `--use_rag` |
| `--use_detractors` | Generate plausible wrong answers | `--use_detractors` |

#### Evaluation (`evaluate_llms.py`)

| Argument | Description | Example |
|----------|-------------|---------|
| `--directories` | Paths to generated exam directories (more then one accepted at once) | `output/2025-08-27-09-10-52 output/2025-08-27-09-12-32` |
| `--llm_names` | Models to evaluate | `gpt-4o o4-mini huggingface/scaleway/google/gemma-3-27b-it` |
| `--dataset_name` | Dataset for evaluation | `ptbxl`, `mitbih`,  `yfinance` |
| `--max_workers` | Parallel evaluation workers | `15` |

### Dataset Configuration

Each dataset requires:
- `config.yaml`: Dataset-specific parameters
- `user_info.txt`: Domain description and requirements
- `user_dataset.py`: Dataset interface implementation

## Own usage

### Adding New Datasets

1. Create dataset directory in `user_input/`
2. Implement `UserDataset` class inheriting from `BaseDataset`
3. Add `config.yaml` with dataset parameters
4. Create `user_info.txt` with problem description
5. Test with existing pipeline

### Adding New LLM

If is supported by LiteLLM, use its name as argument to scripts. \
For local/unsupported models:
1. Extend `utils/autonomous_generation/llm_api.py` with new model class
2. Test with existing question templates

### Extending Evaluation Metrics

1. Add new metric functions to `evaluate/evaluate.py`
2. Update `calculate_metric()` function
3. Extend command-line arguments as needed

### Supported Models

LiteLLM is used as common LLM inferface. Models listed here (https://docs.litellm.ai/docs/providers) should be supported by TimeSeriesExamAgent.

Verified working models (2 Mar 2026):
- OpenAI:
    - o4-mini
    - gpt-4o
    - gpt-4o-mini
    - gpt-5
    - gpt-5-mini
    - gpt-5.4-pro
- Anthropic:
    - anthropic/claude-sonnet-4-20250514
    - anthropic/claude-opus-4-20250514
    - anthropic/claude-sonnet-4-6
    - anthropic/claude-opus-4-6
    - anthropic/claude-3-haiku-20240307
- Google:
    - gemini/gemini-2.5-flash
    - gemini/gemini-2.5-pro
    - gemini/gemini-3-flash-preview
    - gemini/gemini-3.1-pro-preview
    - gemini/gemini-3.1-flash-image-preview
- Deepseek:
    - deepseek/deepseek-chat
    - deepseek/deepseek-reasoner
- Hugging Face:
    - huggingface/hyperbolic/Qwen/Qwen2.5-VL-72B-Instruct
    - huggingface/hyperbolic/Qwen/Qwen2.5-VL-7B-Instruct
    - huggingface/scaleway/google/gemma-3-27b-it

### Logging

Logs are saved to `generation.log` in output directories.





