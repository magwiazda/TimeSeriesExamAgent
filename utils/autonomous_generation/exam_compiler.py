"""
import library for compiling exam templates
"""

import io
import re
import random
import json
import sys
from utils.utils import Sample
import yfinance as yf
from datetime import datetime
import pytz
import pandas as pd
from statsmodels.tsa.stattools import coint, grangercausalitytests
import numpy as np
from scipy.stats import linregress
from curl_cffi import requests
import traceback
from concurrent.futures import ThreadPoolExecutor

from user_input.base_dataset import BaseDataset


class ExamCompiler:
    def __init__(self, user_dataset: BaseDataset):
        self.user_dataset = user_dataset

    def compile_and_sample(self, exam_template: str, num_samples: int, timeout_per_sample: int = 60) -> tuple[bool, str | list[Sample]]:
        """Run compilation with timeout per sample (default: 60s). Cross-platform."""
        total_timeout = timeout_per_sample * num_samples

        def run():
            return self._run_compile_and_sample(exam_template, num_samples)

        try:
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(run)
                try:
                    return future.result(timeout=total_timeout)
                except TimeoutError:
                    return False, "Time exceeded"
        except Exception as e:
            tb = traceback.format_exc()
            return False, f"Error: {e}\n{tb}"

    def _run_compile_and_sample(self, exam_template: str, num_samples: int) -> tuple[bool, list[Sample]]:
        """Run the compilation and sampling process. 
        
        Args:
            exam_template: The exam template to compile and sample
            num_samples: The number of samples to generate
            
        Returns:
            Tuple containing a boolean indicating success or failure and a list of samples
        """

        # 1. Check if the exam template is a valid Python function
        match = re.search(r"def\s+(\w+)\s*\(", exam_template)
        if not match:
            return False, "No function definition found in the exam template."

        func_name = match.group(1)

        namespace = {
            "re": re,
            "random": random,
            "json": json,
            "yf": yf,
            "datetime": datetime,
            "pytz": pytz,
            "pd": pd,
            "coint": coint,
            "grangercausalitytests": grangercausalitytests,
            "np": np,
            "linregress": linregress,
            "requests": requests,
            "user_dataset": self.user_dataset,
        }

        # Register the function in the namespace
        exec(exam_template, namespace)
        func = namespace.get(func_name)

        # 2. Check if the function is callable
        if not callable(func):
            return False, "The function is not callable or not found in the namespace."

        # Redirect stdout to suppress print statements from templates
        old_stdout = sys.stdout
        try:
            sys.stdout = io.StringIO()
            result = func(num_samples, True)
        finally:
            sys.stdout = old_stdout

        # 3. Check if the function generated the expected number of samples
        num_samples_generated = len(result)
        if num_samples_generated < num_samples:
            return False, f"The function generated {num_samples_generated} samples, but expected {num_samples}."

        # 4. Check if the result contains the required keys
        sample = result[0]
        ts_present = "ts" in sample
        ts1_ts2_present = "ts1" in sample and "ts2" in sample
        if ts_present == ts1_ts2_present:
            return False, "Result does not contain the required keys: ['ts'] only or both ['ts1' 'ts2']."

        # 5. Check if the answer is a valid option
        if sample["answer"] not in sample["options"]:
            return False, f"The answer is not a valid option: {sample['answer']}"

        return True, result


if __name__ == "__main__":
    exam_template = """def question_1(num_samples, verbose=False):
        #test for cointegration
        hyperparameters = {'max_dates_for_same_pair': 5, 
                        'min_proportion_of_cointegration_pairs': 0.3,
                        'coinegration_pvalue': 0.01,
                        'max_attempts': 500}
        qa_pairs = []
        
        config = user_dataset.get_config("user_input/ptbxl.yaml")
        dataset = user_dataset.PTBXL_dataset(config, phase='test')

        question = 'Given the daily stock charts of {ticker1} and {ticker2}, do the two prices show a stable, long-term relationship where they tend to move together despite short-term fluctuations?'
        options = ['Yes, because the two prices tend to revert to a common trend over time, despite occasional deviations.', 
                'No', 
                'Yes, because the companies operate in the same industry, so their prices naturally follow similar trends.', 
                'Yes, both reasons above are correct.']
        

        attemptted_tickers = dict()
        enough_cointegration_pairs = False
        attempts = 0

        while len(qa_pairs) < num_samples and (not enough_cointegration_pairs) and attempts < hyperparameters['max_attempts']:
            attempts += 1
            if verbose: print(f'[Question 1] Generating question {len(qa_pairs)}/ {num_samples}')
            pair = random.sample(SP500_TICKERS, 2)
            pair = sorted(pair)
            ticker1, ticker2 = pair

            yf_client1, yf_client2 = (yf.Ticker(ticker1), yf.Ticker(ticker2))
            daily_data1 = yf_client1.history(period='max', interval='1d')
            daily_data2 = yf_client2.history(period='max', interval='1d')

            if daily_data1.empty or daily_data2.empty:
                print(f'[Question 1] Skipping {pair} as daily data is empty')
                continue
            start_year = max(daily_data1.index[0].year, daily_data2.index[0].year)
            if start_year >= 2023:
                print(f'[Question 1] Skipping {pair} as start year is 2023')
                continue
            start_year = random.choice(range(start_year, 2024))
            if (ticker1, ticker2) not in attemptted_tickers:
                attemptted_tickers[ticker1, ticker2] = {start_year}
            else:  # inserted
                if len(attemptted_tickers[ticker1, ticker2]) == hyperparameters['max_dates_for_same_pair']:
                    print(f'[Question 1] Skipping {pair} as already attempted 5 times')
                    continue
                while start_year in attemptted_tickers[ticker1, ticker2]:
                    start_year = random.choice(range(start_year, 2024))
                attemptted_tickers[ticker1, ticker2].add(start_year)

            start_date = datetime(start_year + 1, 1, 1, tzinfo=pytz.timezone('America/New_York'))
            end_date = datetime(start_year + 2, 1, 1, tzinfo=pytz.timezone('America/New_York'))
            daily_data1 = daily_data1[(daily_data1.index >= start_date) & (daily_data1.index < end_date)]
            daily_data2 = daily_data2[(daily_data2.index >= start_date) & (daily_data2.index < end_date)]

            if len(daily_data1)!= len(daily_data2):
                print(f'[Question 1] Skipping {pair} as daily data is empty or length mismatch')
                continue

            daily_data1 = daily_data1['Close'].to_list()
            daily_data2 = daily_data2['Close'].to_list()
            coint_pvalue = coint(daily_data1, daily_data2)[1]
            if coint_pvalue > hyperparameters['coinegration_pvalue']:
                answer = 'No'
            else: 
                answer = 'Yes, because the two prices tend to revert to a common trend over time, despite occasional deviations.'
            question_text = question.format(ticker1=ticker1, ticker2=ticker2)
            option_texts = options

            qa_pairs.append({'question': question_text, 
                            'options': option_texts, 
                            'answer': answer, 
                            'ticker1': ticker1, 
                            'ticker2': ticker2, 
                            'ts1': daily_data1, 
                            'ts2': daily_data2, 
                            'relevant_concepts': ['Cointegration'], 
                            'domain': 'finance', 
                            'detractor_types': ['Incorrect reasoning'], 
                            'question_type': 'multiple_choice', 
                            'format_hint': 'Please answer the question and provide the correct option letter, e.g., A), B), C), D), and option content at the end of your answer. All information need to answer the question is given. If you are unsure, please provide your best guess.'})
            
            if len(qa_pairs) == num_samples:
                num_cointegration_pairs = 0
                for sample in qa_pairs:
                    if sample['answer']!= 'No':
                        num_cointegration_pairs += 1
                if num_cointegration_pairs < int(hyperparameters['min_proportion_of_cointegration_pairs'] * num_samples):
                    for i in range(len(qa_pairs)):
                        if qa_pairs[i]['answer'] == 'No':
                            qa_pairs.pop(i)
                            break
                else:  # inserted
                    enough_cointegration_pairs = True
                if verbose: print(f'[Question 1] num_cointegration_pairs: {num_cointegration_pairs}')
        return qa_pairs
    """

    exam_compiler = ExamCompiler()
    success, samples = exam_compiler.compile_and_sample(exam_template, num_samples=5)
    if success:
        print("[INFO] Compilation successful. Sample questions:")
        for sample in samples:
            print(sample)
    else:
        print("[ERROR] Compilation failed.")
