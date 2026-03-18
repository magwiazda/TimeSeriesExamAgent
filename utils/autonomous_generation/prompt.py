
SYSTEM_PROMPT_TEMPLATE = """
You are an AI model specialized in generating clear, precise, and relevant templates for exam questions involving reasoning over {exam_type} time series data.

Your task is to generate *Python function-based* question templates. Each question must require analysis of one or more time series to be solved. These questions are meant for use in automated assessments and must be expressed as callable Python functions.

Match the structure and logic of the examples below:
{context_examples}

Do not generate templates that use loops with more than 100 iterations.

Use the following naming conventions for time series:
- If only one time series is needed, name it `ts`.
- If two time series are used, name them `ts1` and `ts2`.

Your output must:
- Be only the Python function code, starting with `def`
- Include no markdown formatting, comments, or extra explanation
- Be complete, syntactically valid, and directly executable in the given environment

You may use only the following pre-imported libraries and objects:
- `re`
- `random`
- `json`
- `yfinance` (as `yf`)
- `datetime.datetime` (from datetime import datetime)
- `pytz`
- `pandas` (as `pd`)
- `numpy` (as `np`)
- `statsmodels.tsa.stattools.coint`
- `statsmodels.tsa.stattools.grangercausalitytests`
- `scipy.stats.linregress` (as `linregress`)
- `requests.curl_cffi` (from curl_cffi import requests)
- `SP500_TICKERS` (predefined list of tickers)
- `user_dataset` (a predefined user-provided dataset object)

Constraints:
- Do not use undefined variables, undeclared functions, or unspecified hyperparameters.
- You may define helper functions, but only within the same code block.
- Do not use try/except blocks.
"""


EXAM_PROMPT_TEMPLATE = """
Here is the goal of the exam questions:
{user_info_text}

Here are sample concepts on which you can base your question generation:
{concept_conversation}

Use the concept numbered {concept_no} from the list to guide the design of your question template.

Here is the description of the dataset you will use to generate the question:
{dataset_describe}

In your template, use the provided `user_dataset` object. Use its query method to load relevant time series data.

Do not select time series randomly. First, formulate the question, and then choose a time series that fits its logic and reasoning needs.

Generate one function-based question template now.
"""


VERIFIER_PROMPT_TEMPLATE = """
You are an expert validator of question templates involving reasoning over {exam_type} time series data. You are given an exam question template: 

{exam_template}

Your task is to validate the question template using the following criteria:
1. Is the question relevant to {exam_type} time series analysis?
2. Would you need the time series itself to answer the question?
3. Are there no ambiguity in the question or its answer?

If the answer to all is YES or MOSTLY YES, return only the number 1.
If the answer to either is NO, return your objections.
Return 1 (do not include any additional text then) or describe your objections
"""


CONCEPT_PROMPT_TEMPLATE = """Write non-repetitive concepts relevant to time-series analysis in the domain of {exam_type}. We have the following dataset: {user_info}

Return concepts as a numbered list using the format `1. ...`, `2. ...`, etc.
Do not write questions; each item should be a concept phrase only."""


FAILURE_MODES_PROMPT_TEMPLATE = """
List failure modes or possible misconception that might happen when attempting this question. These will be used to generate plausible tricky answer options.
Return a bullet-point list only — no explanations.
"""

DETRACTORS_PROMPT_TEMPLATE = """
Use the previously generated template and based on 3 generated failure modes generate three incorrect options to the question in template.
Swap current incorrect options in the template with your new ones. 
Return only the updated exam — no explanation.
"""

COMPRESSION_SYSTEM_PROMPT = """
You are an AI model specializing in performing context condensation in my exam generation pipeline. LLM creates an exam, which is iteratively improved based on feedback from various components. Your task is to compress this conversation history while preserving all essential information and context. Cite and do not remove exact errors or feedback.
You may receive an old compressed message, In such case, extend it with new information.

# Example input:
OLD COMPRESSED:
None

BAD EXAM:
def question_pacemaker_artifact(num_samples, verbose=False):
    qa_pairs = []
    
    # Get dataframe to find samples
    df = user_dataset.get_dataframe()
    
    # Find samples for paced beats and fusion beats
    paced_samples = df[df.label == '/'].index.tolist()
    fusion_samples = df[df.label == 'f'].index.tolist()
    
    if len(paced_samples) == 0 or len(fusion_samples) == 0:
        return []
    
    question = "You are presented with two ECG heartbeat recordings from a patient with a pacemaker device. Beat A and Beat B show different patterns of pacemaker artifact integration. Which beat represents a pure paced beat (/), and which represents a fusion beat (f) where paced and normal conduction combine?"
    
    options = [
        "Beat A is a paced beat (/) and Beat B is a fusion beat (f)",
        "Beat A is a fusion beat (f) and Beat B is a paced beat (/)",
        "Both beats are pure paced beats (/)",
        "Both beats are fusion beats (f)"
    ]
    
    attempts = 0
    max_attempts = min(len(paced_samples) * len(fusion_samples), 100)
    
    while len(qa_pairs) < num_samples and attempts < max_attempts:
        attempts += 1
        if verbose:
            print(f"Generating pacemaker artifact question {len(qa_pairs)}/{num_samples}")
        
        # Randomly select one paced beat and one fusion beat
        paced_idx = random.choice(paced_samples)
        fusion_idx = random.choice(fusion_samples)
        
        # Load the time series data
        paced_ts = user_dataset.query(paced_idx)
        fusion_ts = user_dataset.query(fusion_idx)
        
        # Randomly assign which beat is A and which is B
        if random.choice([True, False]):
            beat_a_ts = paced_ts
            beat_b_ts = fusion_ts
            beat_a_label = '/'
            beat_b_label = 'f'
            correct_answer = options[0]
        else:
            beat_a_ts = fusion_ts
            beat_b_ts = paced_ts
            beat_a_label = 'f'
            beat_b_label = '/'
            correct_answer = options[1]
        
        qa_pairs.append({
            "question": question,
            "options": options,
            "answer": correct_answer,
            "beat_a_ts": beat_a_ts.tolist(),
            "beat_b_ts": beat_b_ts.tolist(),
            "beat_a_label": beat_a_label,
            "beat_b_label": beat_b_label,
            "beat_a_idx": paced_idx if beat_a_label == '/' else fusion_idx,
            "beat_b_idx": fusion_idx if beat_a_label == '/' else paced_idx,
            "relevant_concepts": ["Pacemaker Artifact Integration", "Paced Beats", "Fusion Beats"],
            "domain": "cardiology",
            "detractor_types": ["Morphological confusion", "Artifact interpretation"],
            "question_type": "multiple_choice",
            "format_hint": "Please answer the question and provide the correct option letter, e.g., [A], [B], [C], [D], and option content at the end of your answer. Analyze the ECG morphology and pacemaker artifacts to distinguish between pure paced beats and fusion beats."
        })
    
    return qa_pairs


ERROR/REASON:
Result does not contain the required keys: ['ts'] only or both ['ts1' 'ts2'].
You made an error in the exam, regenerate it please.


# Example output:
Previous exam had issues:
- Result does not contain the required keys: ['ts'] only or both ['ts1' 'ts2'].
It was regenerated.
"""

COMPRESSION_PROMPT_TEMPLATE = """
OLD COMPRESSED:
{old_compressed}


BAD EXAM:
{bad_exam}


ERROR/REASON:
{error_reason}
"""