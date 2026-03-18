import random
import yfinance as yf
from datetime import datetime
import pytz
import pandas as pd
from statsmodels.tsa.stattools import coint, grangercausalitytests
from statsmodels.stats.diagnostic import acorr_ljungbox
import numpy as np
from scipy.stats import linregress
import requests

###################### utility functions#######################


def get_price(ticker: str, method: str, start_date, end_date, frequency):
    session = requests.Session(impersonate="chrome")
    yf_client = yf.Ticker(ticker, session=session)
    if method == "date":
        data = yf_client.history(start=start_date, end=end_date, interval=frequency)
        if data.empty:
            print(f"Skipping {ticker} as daily data is empty")
    else:  # inserted
        if method == "random_year":
            data = yf_client.history(period="max", interval=frequency)
            if data.empty:
                print(f"Skipping {ticker} as daily data is empty")
            start_year = data.index[0].year
            if start_year >= 2023:
                print(f"Skipping {ticker} as start year is 2023")
            start_year = random.choice(range(start_year, 2024))
            start_date = datetime(
                start_year + 1, 1, 1, tzinfo=pytz.timezone("America/New_York")
            )
            end_date = datetime(
                start_year + 2, 1, 1, tzinfo=pytz.timezone("America/New_York")
            )
            data = data[(data.index >= start_date) & (data.index < end_date)]
    return data["Close"].to_list()


def get_pairs_prices(
    ticker1: str,
    ticker2: str,
    method: str,
    attemptted_tickers: dict = None,
    end_date=None,
    start_year=None,
    frequency="1d",
):
    session = requests.Session(impersonate="chrome")
    """\n    returns either pair of list (prices) or None, None if data is not available\n    """  # inserted
    yf_client1, yf_client2 = (
        yf.Ticker(ticker1, session=session),
        yf.Ticker(ticker2, session=session),
    )
    if method == "date":
        data1 = yf_client1.history(start=start_date, end=end_date, interval=frequency)
        data2 = yf_client2.history(start=start_date, end=end_date, interval=frequency)
        if data1.empty or data2.empty:
            print(f"Skipping {(ticker1, ticker2)} as daily data is empty")
            return (None, None)

    elif method == "random_year":
        yf_client1, yf_client2 = (
            yf.Ticker(ticker1, session=session),
            yf.Ticker(ticker2, session=session),
        )
        data1 = yf_client1.history(period="max", interval="1d")
        data2 = yf_client2.history(period="max", interval="1d")
        if data1.empty or data2.empty:
            print(f"Skipping {(ticker1, ticker2)} as daily data is empty")
            return (None, None, None)
        start_year = int(max(data1.index[0].year, data2.index[0].year))
        if start_year >= 2023:
            print(f"Skipping {(ticker1, ticker2)} as start year is 2023")
            return (None, None, None)

        while start_year in attemptted_tickers.get((ticker1, ticker2), set()):
            start_year = random.choice(range(start_year, 2024))

        start_date = datetime(
            start_year + 1, 1, 1, tzinfo=pytz.timezone("America/New_York")
        )
        end_date = datetime(
            start_year + 2, 1, 1, tzinfo=pytz.timezone("America/New_York")
        )
        data1 = data1[(data1.index >= start_date) & (data1.index < end_date)]
        data2 = data2[(data2.index >= start_date) & (data2.index < end_date)]

        if data1.empty or data2.empty:
            print(f"Skipping {(ticker1, ticker2)} as daily data is empty")
            return (None, None, None)

        elif len(data1) != len(data2):
            print(
                f"Skipping {(ticker1, ticker2)} as daily data is empty or length mismatch. {ticker1} length: {len(data1)}, {ticker2} length: {len(data2)}"
            )
            return (None, None, None)
    else:
        raise ValueError("Unsupported method. Choose from 'date', 'start_year'.")
    data1 = data1["Close"].to_list()
    data2 = data2["Close"].to_list()

    if method == "random_year":
        return (start_year, data1, data2)

    return (data1, data2)


def get_volatility(price_list, period="daily"):
    """\n    Calculates the volatility of a given list of prices.\n    \n    Args:\n    - price_list (list of floats): List of prices.\n    - period (str): Periodicity of the data (\'daily\', \'weekly\', \'monthly\').\n    \n    Returns:\n    - float: Estimated volatility.\n"""  # inserted
    returns = [
        price_list[i + 1] / price_list[i] - 1 for i in range(len(price_list) - 1)
    ]
    std_dev = np.std(returns)
    if period == "daily":
        volatility = std_dev * np.sqrt(252)
        return volatility
    if period == "weekly":
        volatility = std_dev * np.sqrt(52)
        return volatility
    if period == "monthly":
        volatility = std_dev * np.sqrt(12)
        return volatility
    raise ValueError("Unsupported period. Choose from 'daily', 'weekly', or 'monthly'.")


def get_earnings_df(ticker: str):
    session = requests.Session(impersonate="chrome")
    client = yf.Ticker(ticker, session=session)
    try:
        earning_history_df = client.earnings_dates.dropna().sort_index()
        earning_history_df["Reported EPS"]
        earning_history_df["Surprise(%)"]
    except:
        return None
    else:  # inserted
        return earning_history_df


def get_beta(market, stock, type="price"):
    if type == "price":
        market = np.diff(market) / market[:(-1)]
        stock = np.diff(stock) / stock[:(-1)]
    return np.cov(market, stock)[0][1] / np.var(market, ddof=1)


def is_volatility_cluster(sequence, threshold=0.05):
    returns = np.diff(sequence) / sequence[:(-1)]
    squared_returns = returns**2
    ljung_box_result = acorr_ljungbox(squared_returns, lags=[10], return_df=True)
    return ljung_box_result["lb_pvalue"].to_list()[0] < threshold


def is_trend(sequence, threshold=0.6, direction="increasing"):
    """\n    Determines if the sequence has an increasing trend based on a threshold.\n    \n    Args:\n    - sequence (list of float/int): The sequence of numbers to analyze.\n    - threshold (float): Percentage of increasing pairs needed for an increasing trend (0 < threshold <= 1).\n    \n    Returns:\n    - bool: True if the sequence has an increasing trend, False otherwise.\n"""  # inserted
    if type(sequence) == pd.Series:
        sequence = sequence.to_list()
    if len(sequence) < 2:
        return False
    increases = sum(
        (1 for i in range(1, len(sequence)) if sequence[i] > sequence[i - 1])
    )
    decreases = sum(
        (1 for i in range(1, len(sequence)) if sequence[i] < sequence[i - 1])
    )
    increase_percentage = increases / (len(sequence) - 1)
    decrease_percentage = decreases / (len(sequence) - 1)
    if direction == "increasing":
        return increase_percentage >= threshold
    if direction == "decreasing":
        return decrease_percentage >= threshold
    raise ValueError(f"Invalid direction: {direction}")


def is_trend_reg(time_series, threshold=0.6, direction="increasing"):
    """\n    Determines if a time series has a general upward or downward trend.\n    \n    Args:\n    - time_series (list or np.array): A sequence of numerical values representing the time series.\n    \n    Returns:\n    - str: \'upward\' if the trend is increasing, \'downward\' if decreasing, \'no clear trend\' if flat.\n"""  # inserted
    time_series = np.array(time_series)
    time_series = (time_series - np.mean(time_series)) / np.std(time_series)
    x = np.arange(len(time_series))
    x = (x - np.mean(x)) / np.std(x)
    slope, intercept, r_value, p_value, std_err = linregress(x, time_series)
    if direction not in ["increasing", "decreasing"]:
        raise ValueError(f"Invalid direction: {direction}")
    if slope > threshold and direction == "increasing" and (p_value < 0.05):
        return True
    if slope < -threshold and direction == "decreasing" and (p_value < 0.05):
        return True
    return False


def is_sign(sequence, threshold=0.6, direction="positive"):
    """\n    return true if sequence has > threshold positive values if direction is positive\n    return true if sequence has > threshold negative values if direction is negative\n"""  # inserted
    if type(sequence) == pd.Series:
        sequence = sequence.to_list()
    if len(sequence) == 0:
        return False
    if direction == "positive":
        return sum((1 for i in sequence if i > 0)) / len(sequence) >= threshold
    if direction == "negative":
        return sum((1 for i in sequence if i < 0)) / len(sequence) >= threshold
    raise ValueError(f"Invalid direction: {direction}")


###################### utility functions#######################


def question_1(num_samples, verbose=False):
    session = requests.Session(impersonate="chrome")
    # test for cointegration
    hyperparameters = {
        "max_dates_for_same_pair": 5,
        "min_proportion_of_cointegration_pairs": 0.3,
        "coinegration_pvalue": 0.01,
        "max_attempts": 500,
    }
    qa_pairs = []

    question = "Given the daily stock charts of {ticker1} and {ticker2}, do the two prices show a stable, long-term relationship where they tend to move together despite short-term fluctuations?"
    options = [
        "Yes, because the two prices tend to revert to a common trend over time, despite occasional deviations.",
        "No",
        "Yes, because the companies operate in the same industry, so their prices naturally follow similar trends.",
        "Yes, both reasons above are correct.",
    ]

    attemptted_tickers = dict()
    enough_cointegration_pairs = False
    attempts = 0

    while (
        len(qa_pairs) < num_samples
        and (not enough_cointegration_pairs)
        and attempts < hyperparameters["max_attempts"]
    ):
        attempts += 1
        if verbose:
            print(f"[Question 1] Generating question {len(qa_pairs)}/ {num_samples}")
        pair = random.sample(SP500_TICKERS, 2)
        pair = sorted(pair)
        ticker1, ticker2 = pair

        yf_client1, yf_client2 = (
            yf.Ticker(ticker1, session=session),
            yf.Ticker(ticker2, session=session),
        )
        daily_data1 = yf_client1.history(period="max", interval="1d")
        daily_data2 = yf_client2.history(period="max", interval="1d")

        if daily_data1.empty or daily_data2.empty:
            print(f"[Question 1] Skipping {pair} as daily data is empty")
            continue
        start_year = max(daily_data1.index[0].year, daily_data2.index[0].year)
        if start_year >= 2023:
            print(f"[Question 1] Skipping {pair} as start year is 2023")
            continue
        start_year = random.choice(range(start_year, 2024))
        if (ticker1, ticker2) not in attemptted_tickers:
            attemptted_tickers[ticker1, ticker2] = {start_year}
        else:  # inserted
            if (
                len(attemptted_tickers[ticker1, ticker2])
                == hyperparameters["max_dates_for_same_pair"]
            ):
                print(f"[Question 1] Skipping {pair} as already attempted 5 times")
                continue
            while start_year in attemptted_tickers[ticker1, ticker2]:
                start_year = random.choice(range(start_year, 2024))
            attemptted_tickers[ticker1, ticker2].add(start_year)

        start_date = datetime(
            start_year + 1, 1, 1, tzinfo=pytz.timezone("America/New_York")
        )
        end_date = datetime(
            start_year + 2, 1, 1, tzinfo=pytz.timezone("America/New_York")
        )
        daily_data1 = daily_data1[
            (daily_data1.index >= start_date) & (daily_data1.index < end_date)
        ]
        daily_data2 = daily_data2[
            (daily_data2.index >= start_date) & (daily_data2.index < end_date)
        ]

        if len(daily_data1) != len(daily_data2):
            print(
                f"[Question 1] Skipping {pair} as daily data is empty or length mismatch"
            )
            continue

        daily_data1 = daily_data1["Close"].to_list()
        daily_data2 = daily_data2["Close"].to_list()
        coint_pvalue = coint(daily_data1, daily_data2)[1]
        if coint_pvalue > hyperparameters["coinegration_pvalue"]:
            answer = "No"
        else:
            answer = "Yes, because the two prices tend to revert to a common trend over time, despite occasional deviations."
        question_text = question.format(ticker1=ticker1, ticker2=ticker2)
        option_texts = options

        qa_pairs.append(
            {
                "question": question_text,
                "options": option_texts,
                "answer": answer,
                "ticker1": ticker1,
                "ticker2": ticker2,
                "ts1": daily_data1,
                "ts2": daily_data2,
                "relevant_concepts": ["Cointegration"],
                "domain": "finance",
                "detractor_types": ["Incorrect reasoning"],
                "question_type": "multiple_choice",
                "format_hint": "Please answer the question and provide the correct option letter, e.g., [A], [B], [C], [D], and option content at the end of your answer. All information need to answer the question is given. If you are unsure, please provide your best guess.",
            }
        )

        if len(qa_pairs) == num_samples:
            num_cointegration_pairs = 0
            for sample in qa_pairs:
                if sample["answer"] != "No":
                    num_cointegration_pairs += 1
            if num_cointegration_pairs < int(
                hyperparameters["min_proportion_of_cointegration_pairs"] * num_samples
            ):
                for i in range(len(qa_pairs)):
                    if qa_pairs[i]["answer"] == "No":
                        qa_pairs.pop(i)
                        break
            else:  # inserted
                enough_cointegration_pairs = True
            if verbose:
                print(
                    f"[Question 1] num_cointegration_pairs: {num_cointegration_pairs}"
                )
    return qa_pairs


def question_2(num_samples, verbose=False):
    session = requests.Session(impersonate="chrome")
    hyperparameters = {
        "max_dates_for_same_pair": 5,
        "min_proportion_of_cointegration_pairs": 0.2,
        "min_proportion_of_granger_causality_pairs": 0.2,
        "granger_max_lag": 5,
        "max_attempts": 500,
        "pvalue": 0.01,
    }

    question = "Given the historical daily price charts of {ticker1} and {ticker2}, which of the following statement is most likely true based on the observed relationship in their price movements over time?"
    options = [
        "{causal_ticker}'s price consistently changes shortly before similar changes are observed in {effect_ticker}'s price, suggesting that trends in {causal_ticker} might be influencing those in {effect_ticker}.",
        "{ticker1}'s price fluctuates independently, with no clear pattern relative to {ticker2}'s movements.",
        "{ticker1} and {ticker2} move in sync, with price changes occurring simultaneously despite short term fluctuations.",
        "All of the above.",
    ]

    def template_assignment(string):
        if "move in sync" in string:
            return 2
        elif "fluctuates independently" in string:
            return 1
        elif "consistently changes" in string:
            return 0
        else:
            raise ValueError("Invalid string")

    qa_pairs = []
    num_samples = num_samples
    attemptted_tickers = dict()
    enough_cointegration_pairs = False
    enough_granger_causality_pairs = False

    attempts = 0
    while (
        len(qa_pairs) < num_samples
        and (not enough_cointegration_pairs)
        and (not enough_granger_causality_pairs)
        and attempts < hyperparameters["max_attempts"]
    ):
        attempts += 1
        if verbose:
            print(f"[Question 2] Generating question {len(qa_pairs)} / {num_samples}")

        pair = random.sample(SP500_TICKERS, 2)
        pair = sorted(pair)
        ticker1, ticker2 = pair

        if (ticker1, ticker2) in attemptted_tickers and len(
            attemptted_tickers[ticker1, ticker2]
        ) >= hyperparameters["max_dates_for_same_pair"]:
            print(f"[Question 2] Skipping {pair} as already attempted 5 times")
            continue
        elif (ticker1, ticker2) not in attemptted_tickers:
            attemptted_tickers[ticker1, ticker2] = set()

        start_year, daily_data1, daily_data2 = get_pairs_prices(
            ticker1, ticker2, "random_year", attemptted_tickers=attemptted_tickers
        )
        if start_year is None:
            # one of the stock is very new, hardcode to never ask again
            attemptted_tickers[ticker1, ticker2] = set(
                list(range(hyperparameters["max_dates_for_same_pair"] + 1))
            )
            continue
        attemptted_tickers[ticker1, ticker2].add(start_year)

        if daily_data1 is None or daily_data2 is None:
            print(f"[Question 2] Skipping {(ticker1, ticker2)} as daily data is empty")
            continue

        try:
            coint_pvalue = coint(daily_data1, daily_data2)[1]
            granger_pvalue_forward = grangercausalitytests(
                np.array([daily_data1, daily_data2]).T,
                hyperparameters["granger_max_lag"],
            )[hyperparameters["granger_max_lag"]][0]["ssr_ftest"][1]
            granger_pvalue_backward = grangercausalitytests(
                np.array([daily_data2, daily_data1]).T,
                hyperparameters["granger_max_lag"],
            )[hyperparameters["granger_max_lag"]][0]["ssr_ftest"][1]
        except Exception as e:
            print(
                f"[Question 2] Skipping {(ticker1, ticker2)} as cointegration or granger causality test failed: {e}"
            )
            continue

        if coint_pvalue < hyperparameters["pvalue"] and (
            granger_pvalue_forward < hyperparameters["pvalue"]
            or granger_pvalue_backward < hyperparameters["pvalue"]
        ):
            print(
                f"[Question 2] Skipping {pair} as cointegrated and granger causality test is significant"
            )
            continue
        if (
            coint_pvalue > hyperparameters["pvalue"]
            and granger_pvalue_forward > hyperparameters["pvalue"]
            and (granger_pvalue_backward > hyperparameters["pvalue"])
        ):
            answer = options[1].format(ticker1=ticker1, ticker2=ticker2)
            causal_ticker, effect_ticker = (None, None)
        else:  # inserted
            if (
                coint_pvalue < hyperparameters["pvalue"]
                and granger_pvalue_forward > hyperparameters["pvalue"]
                and (granger_pvalue_backward > hyperparameters["pvalue"])
            ):
                answer = options[2].format(ticker1=ticker1, ticker2=ticker2)
                causal_ticker, effect_ticker = (None, None)
            else:  # inserted
                if (
                    coint_pvalue > hyperparameters["pvalue"]
                    and granger_pvalue_forward < hyperparameters["pvalue"]
                    and (granger_pvalue_backward > hyperparameters["pvalue"])
                ):
                    answer = options[0].format(
                        causal_ticker=ticker2, effect_ticker=ticker1
                    )
                    causal_ticker = ticker2
                    effect_ticker = ticker1
                else:  # inserted
                    if (
                        coint_pvalue > hyperparameters["pvalue"]
                        and granger_pvalue_forward > hyperparameters["pvalue"]
                        and (granger_pvalue_backward < hyperparameters["pvalue"])
                    ):
                        answer = options[0].format(
                            causal_ticker=ticker1, effect_ticker=ticker2
                        )
                        causal_ticker = ticker1
                        effect_ticker = ticker2
                    else:  # inserted
                        continue
        question_text = question.format(ticker1=ticker1, ticker2=ticker2)
        option_texts = [
            option.format(
                causal_ticker=causal_ticker,
                effect_ticker=effect_ticker,
                ticker1=ticker1,
                ticker2=ticker2,
            )
            for option in options
        ]
        qa_pairs.append(
            {
                "question": question_text,
                "options": option_texts,
                "answer": answer,
                "ticker1": ticker1,
                "ticker2": ticker2,
                "ts1": daily_data1,
                "ts2": daily_data2,
                "relevant_concepts": ["Cointegration", "Granger Causality"],
                "domain": "finance",
                "detractor_types": ["Incorrect reasoning"],
                "question_type": "multiple_choice",
                "format_hint": "Please answer the question and provide the correct option letter, e.g., [A], [B], [C], [D], and option content at the end of your answer. All information need to answer the question is given. If you are unsure, please provide your best guess.",
            }
        )

        if len(qa_pairs) == num_samples:
            num_cointegration_pairs = 0
            num_granger_causality_pairs = 0

            option1_idxes = []
            option0_idxes = []
            option2_idxes = []

            for i in range(len(qa_pairs)):
                sample = qa_pairs[i]
                if template_assignment(sample["answer"]) == 0:
                    option0_idxes.append(i)
                elif template_assignment(sample["answer"]) == 1:
                    option1_idxes.append(i)
                elif template_assignment(sample["answer"]) == 2:
                    option2_idxes.append(i)

            num_cointegration_pairs = len(option2_idxes)
            num_granger_causality_pairs = len(option0_idxes)
            num_cointegration_required = int(
                hyperparameters["min_proportion_of_cointegration_pairs"] * num_samples
            )
            num_granger_causality_required = int(
                hyperparameters["min_proportion_of_granger_causality_pairs"]
                * num_samples
            )

            if (
                num_cointegration_pairs < num_cointegration_required
                or num_granger_causality_pairs < num_granger_causality_required
            ):
                qa_pairs_option0 = [
                    qa_pairs[i] for i in range(len(qa_pairs)) if i in option0_idxes
                ][:num_cointegration_required]
                qa_pairs_option2 = [
                    qa_pairs[i] for i in range(len(qa_pairs)) if i in option2_idxes
                ][:num_granger_causality_required]
                qa_pairs = qa_pairs_option0 + qa_pairs_option2
                if verbose:
                    print(
                        f"[Question 2] num_cointegration_pairs: {num_cointegration_pairs}, num_granger_causality_pairs: {num_granger_causality_pairs}"
                    )
            else:
                enough_cointegration_pairs = True
                enough_granger_causality_pairs = True

    return qa_pairs


def question_3(num_samples, verbose=False):
    session = requests.Session(impersonate="chrome")
    hyperparameters = {"beta_threshold": 0.8, "trend_threshold": 0.8}
    question = "Given the daily S&P 500 Index ({y1}-{y3}) and {ticker} stock price chart ({y1}-{y2}), how will the price of the stock likely change in the future ({y2}-{y3})?"
    options = [
        "The stock price will increase because the stock price has high positive beta with the S&P 500 index, and that the index increased from {y2} to {y3}.",
        "The stock price will decrease because the stock price has high negative beta with the S&P 500 index, and that the index decreased from {y2} to {y3}.",
        "The stock price will increase because the stock price has high negative beta with the S&P 500 index, and that the index increased from {y2} to {y3}.",
        "The stock price will decrease because the stock price has high positive beta with the S&P 500 index, and that the index decreased from {y2} to {y3}.",
    ]

    qa_pairs = []
    num_samples = num_samples
    attemptted_tickers = set()
    sp500_data_history = dict()

    while len(qa_pairs) < num_samples:
        if verbose:
            print(f"[Question 3] Generating question {len(qa_pairs)}")
        ticker = random.choice(SP500_TICKERS)
        if ticker in attemptted_tickers:
            continue
        attemptted_tickers.add(ticker)
        yf_client = yf.Ticker(ticker, session=session)
        daily_data = yf_client.history(period="max", interval="1d")
        if daily_data.empty:
            print(f"[Question 3] Skipping {ticker} as daily data is empty")
            continue
        start_year = daily_data.index[0].year
        if start_year >= 2020:
            print(f"[Question 3] Skipping {ticker} as start year is 2020")
            continue

        start_year = random.choice(range(start_year, 2020))
        start_date = datetime(
            start_year, 1, 1, tzinfo=pytz.timezone("America/New_York")
        )
        end_date_1 = datetime(
            start_year + 1, 1, 1, tzinfo=pytz.timezone("America/New_York")
        )
        end_date_2 = datetime(
            start_year + 2, 1, 1, tzinfo=pytz.timezone("America/New_York")
        )
        end_date_3 = datetime(
            start_year + 3, 1, 1, tzinfo=pytz.timezone("America/New_York")
        )
        y1, y2, y3 = (start_year, start_year + 1, start_year + 2)
        sp500_data = sp500_data_history.get(
            start_year,
            yf.Ticker("^GSPC", session=session)
            .history(start=start_date, end=end_date_3, interval="1d")["Close"]
            .to_list(),
        )
        sp500_data_history[start_year] = sp500_data
        ticker_data = daily_data[
            (daily_data.index >= start_date) & (daily_data.index < end_date_2)
        ]["Close"].to_list()
        ticker_data_future = daily_data[
            (daily_data.index >= end_date_2) & (daily_data.index < end_date_3)
        ]["Close"].to_list()
        if (
            len(ticker_data) == 0
            or len(ticker_data_future) == 0
            or len(sp500_data) == 0
        ):
            print(f"[Question 3] Skipping {ticker} as daily data is empty")
            continue

        beta = get_beta(sp500_data[: len(ticker_data)], ticker_data)
        is_trend_upward_ticker = is_trend_reg(
            ticker_data_future,
            threshold=hyperparameters["trend_threshold"],
            direction="increasing",
        )
        is_trend_downward_ticker = is_trend_reg(
            ticker_data_future,
            threshold=hyperparameters["trend_threshold"],
            direction="decreasing",
        )
        is_trend_upward_sp500 = is_trend_reg(
            sp500_data[len(ticker_data) :],
            threshold=hyperparameters["trend_threshold"],
            direction="increasing",
        )
        is_trend_downward_sp500 = is_trend_reg(
            sp500_data[len(ticker_data) :],
            threshold=hyperparameters["trend_threshold"],
            direction="decreasing",
        )

        if (
            beta > hyperparameters["beta_threshold"]
            and is_trend_upward_sp500
            and is_trend_upward_ticker
        ):
            answer = options[0].format(y2=y2, y3=y3)
        else:  # inserted
            if (
                beta > hyperparameters["beta_threshold"]
                and is_trend_downward_sp500
                and is_trend_downward_ticker
            ):
                answer = options[3].format(y2=y2, y3=y3)
            else:  # inserted
                continue

        question_text = question.format(ticker=ticker, y1=y1, y2=y2, y3=y3)
        option_texts = [option.format(y2=y2, y3=y3) for option in options]
        qa_pairs.append(
            {
                "question": question_text,
                "options": option_texts,
                "answer": answer,
                "ticker": ticker,
                "ts1": sp500_data,
                "ts2": ticker_data,
                "ts3": ticker_data_future,
                "relevant_concepts": ["Beta", "Trend"],
                "domain": "finance",
                "detractor_types": ["Incorrect reasoning"],
                "question_type": "multiple_choice",
                "format_hint": "Please answer the question and provide the correct option letter, e.g., [A], [B], [C], [D], and option content at the end of your answer. All information need to answer the question is given. If you are unsure, please provide your best guess.",
            }
        )
    return qa_pairs


def question_4(num_samples, verbose=False):
    session = requests.Session(impersonate="chrome")
    hyperparameters = {
        "max_dates_for_same_pair": 5,
        "alpha_threshold": 0.01,
        "min_proportion_of_volatility_clustered_pairs": 0.4,
    }

    question = "You are given both the price and return of stock {ticker}. Does the time series suggest that {ticker} exhibit volatility clustering, where periods of high volatility are followed by more high volatility and vice versa?"

    options = [
        "Yes, the stock exhibits volatility clustering, as high volatility periods tend to cluster together.",
        "No, the stock does not exhibit volatility clustering, as periods of high volatility are followed by periods of low volatility.",
        "No, the stock does not exhibit volatility clustering, as periods of high volatility are followed by more high volatility. ",
        "None of the above.",
    ]

    qa_pairs = []
    num_samples = num_samples
    attemptted_tickers = dict()

    while len(qa_pairs) < num_samples:
        if verbose:
            print(f"[Question 4] Generating question {len(qa_pairs)} / {num_samples}")
        ticker = random.choice(SP500_TICKERS)
        yf_client = yf.Ticker(ticker, session=session)

        daily_data = yf_client.history(period="max", interval="1d")
        if daily_data.empty:
            print(f"[Question 4] Skipping {ticker} as daily data is empty")
            continue
        start_year = daily_data.index[0].year
        if start_year >= 2024:
            print(f"[Question 4] Skipping {ticker} as start year is 2023")
            continue
        start_year = random.choice(range(start_year, 2024))
        if ticker not in attemptted_tickers:
            attemptted_tickers[ticker] = {start_year}
        else:  # inserted
            if (
                len(attemptted_tickers[ticker])
                == hyperparameters["max_dates_for_same_pair"]
            ):
                print(f"[Question 4] Skipping {ticker} as already attempted 5 times")
                continue
            while start_year in attemptted_tickers[ticker]:
                start_year = random.choice(range(start_year, 2024))
            attemptted_tickers[ticker].add(start_year)

        start_date = datetime(
            start_year, 1, 1, tzinfo=pytz.timezone("America/New_York")
        )
        end_date = datetime(
            start_year + 1, 1, 1, tzinfo=pytz.timezone("America/New_York")
        )
        daily_data = daily_data[
            (daily_data.index >= start_date) & (daily_data.index < end_date)
        ]
        if len(daily_data) == 0:
            print(f"[Question 4] Skipping {ticker} as daily data is empty")
            continue
        daily_data = daily_data["Close"].to_list()
        daily_data_return = np.diff(daily_data) / daily_data[:(-1)]
        is_volatility_clustered = is_volatility_cluster(
            daily_data, threshold=hyperparameters["alpha_threshold"]
        )
        if is_volatility_clustered:
            answer = options[0]
        else:  # inserted
            answer = options[1]

        question_text = question.format(ticker=ticker)
        option_texts = options
        qa_pairs.append(
            {
                "question": question_text,
                "options": option_texts,
                "answer": answer,
                "ticker": ticker,
                "ts1": daily_data,
                "ts2": daily_data_return,
                "relevant_concepts": ["Volatility Clustering"],
                "domain": "finance",
                "detractor_types": ["Incorrect reasoning"],
                "question_type": "multiple_choice",
                "format_hint": "Please answer the question and provide the correct option letter, e.g., [A], [B], [C], [D], and option content at the end of your answer. All information need to answer the question is given. If you are unsure, please provide your best guess.",
            }
        )

        if len(qa_pairs) == num_samples:
            num_volatility_clustered_pairs = 0
            for sample in qa_pairs:
                if sample["answer"] == options[0]:
                    num_volatility_clustered_pairs += 1
            if num_volatility_clustered_pairs < int(
                hyperparameters["min_proportion_of_volatility_clustered_pairs"]
                * num_samples
            ):
                for i in range(len(qa_pairs)):
                    if qa_pairs[i]["answer"] == options[1]:
                        qa_pairs.pop(i)
                        break
    return qa_pairs


def question_5(num_samples, verbose=False):
    session = requests.Session(impersonate="chrome")
    question = "A company's stock price shows positive correlation with {asset} price. Given the {asset} daily price timeseries, what is the most likely statement about stock price in the same period?"

    options = [
        "The stock price will increase because the stock price has positive correlation with {asset} price, and the {asset} price has been increasing.",
        "The stock price will decrease because the stock price has positive correlation with {asset} price, and the {asset} price has been decreasing.",
        "The stock price will increase because the stock price has positive correlation with {asset} price, and the {asset} price has been decreasing.",
        "The stock price will decrease because the stock price has negative correlation with {asset} price, and the {asset} price has been decreasing.",
    ]

    qa_pairs = []
    num_samples = num_samples
    attemptted_assets = dict()
    asset_names = {
        "bitcoin": "BTC-USD",
        "ethereum": "ETH-USD",
        "gold": "GC=F",
        "crude oil": "CL=F",
        "soybean oil": "ZL=F",
        "natural gas": "NG=F",
    }
    while len(qa_pairs) < num_samples:
        if verbose:
            print(f"[Question 5] Generating question {len(qa_pairs)} / {num_samples}")
        asset = random.choice(list(asset_names.keys()))
        asset_ticker = asset_names[asset]
        yf_client = yf.Ticker(asset_ticker, session=session)

        daily_data = yf_client.history(period="max", interval="1d")
        if daily_data.empty:
            print(f"[Question 5] Skipping {asset} as daily data is empty")
            continue
        start_year = daily_data.index[0].year
        if start_year >= 2023:
            print(f"[Question 5] Skipping {asset} as start year is 2023")
            continue
        start_year = random.choice(range(start_year, 2023))
        if asset in attemptted_assets and start_year in attemptted_assets[asset]:
            continue
        if asset not in attemptted_assets:
            attemptted_assets[asset] = {start_year}
        else:
            attemptted_assets[asset].add(start_year)

        start_date = datetime(
            start_year, 1, 1, tzinfo=pytz.timezone("America/New_York")
        )
        end_date = datetime(
            start_year + 1, 1, 1, tzinfo=pytz.timezone("America/New_York")
        )
        daily_data = daily_data[
            (daily_data.index >= start_date) & (daily_data.index < end_date)
        ]
        if len(daily_data) == 0:
            print(f"[Question 5] Skipping {asset} as daily data is empty")
            continue
        daily_data = daily_data["Close"].to_list()
        is_trend_upward = is_trend_reg(
            daily_data, threshold=0.8, direction="increasing"
        )
        is_trend_downward = is_trend_reg(
            daily_data, threshold=0.8, direction="decreasing"
        )

        if is_trend_upward:
            answer = options[0].format(asset=asset)
        else:  # inserted
            if is_trend_downward:
                answer = options[1].format(asset=asset)
            else:  # inserted
                continue

        question_text = question.format(asset=asset)
        option_texts = [option.format(asset=asset) for option in options]
        qa_pairs.append(
            {
                "question": question_text,
                "options": option_texts,
                "answer": answer,
                "asset": asset,
                "ts": daily_data,
                "relevant_concepts": ["Correlation", "Trend"],
                "domain": "finance",
                "detractor_types": ["Incorrect reasoning"],
                "question_type": "multiple_choice",
                "format_hint": "Please answer the question and provide the correct option letter, e.g., [A], [B], [C], [D], and option content at the end of your answer. All information need to answer the question is given. If you are unsure, please provide your best guess.",
            }
        )
    return qa_pairs


def question_6(num_samples, verbose=False):
    session = requests.Session(impersonate="chrome")
    hyperparameters = {"trend_threshold": 0.8, "max_dates_for_same_pair": 10}
    question = "Given the historical exchange rate timeseries between the {country_1_currency} and the {country_2_currency} in year {year}, and which of the following statement about an {country_1} exporter company is most likely true?"
    options = [
        "Its stock price will likely increase, as the {country_1_currency} has depreciated against the {country_2_currency}, making the company's exports more competitive",
        "Its stock price will likely decrease, as the {country_1_currency} has appreciated against the {country_2_currency}, reducing the competitiveness of the company's exports",
        "Its stock price will remain unaffected, as exchange rates do not influence export companies.",
        "The stock price will likely decrease, as the {country_1_currency} has depreciated against the {country_2_currency}, making the company's exports less competitive",
    ]

    qa_pairs = []
    num_samples = num_samples
    attemped_tickers = dict()
    currency_pairs = {
        "EURUSD=X": ("EUR", "USD"),
        "JPY=X": ("USD", "JPY"),
        "GBPUSD=X": ("GBP", "USD"),
        "EURGBP=X": ("EUR", "GBP"),
        "AUDUSD=X": ("AUD", "USD"),
        "NZDUSD=X": ("NZD", "USD"),
        "EURJPY=X": ("EUR", "JPY"),
        "EURCAD=X": ("EUR", "CAD"),
        "CNY=X": ("USD", "CNY"),
        "SGD=X": ("USD", "SGD"),
    }
    currency_to_country = {
        "EUR": "Eurozone",
        "USD": "United States",
        "JPY": "Japan",
        "GBP": "United Kingdom",
        "AUD": "Australia",
        "NZD": "New Zealand",
        "CAD": "Canada",
        "CNY": "China",
        "SGD": "Singapore",
    }

    while len(qa_pairs) < num_samples:
        if verbose:
            print(f"[Question 6] Generating question {len(qa_pairs)}")

        currency = random.choice(list(currency_pairs.keys()))
        yf_client = yf.Ticker(currency, session=session)
        daily_data = yf_client.history(period="max", interval="1d")
        if daily_data.empty:
            print(f"[Question 6] Skipping {currency} as daily data is empty")
            continue
        start_year = daily_data.index[0].year
        if start_year >= 2024:
            print(f"[Question 6] Skipping {currency} as start year is 2023")
            continue
        start_year = random.choice(range(start_year, 2024))
        if (
            currency in attemped_tickers
            and len(attemped_tickers[currency])
            == hyperparameters["max_dates_for_same_pair"]
        ):
            continue
        if currency not in attemped_tickers:
            attemped_tickers[currency] = {start_year}
        else:
            if start_year in attemped_tickers[currency]:
                continue
            attemped_tickers[currency].add(start_year)

        start_date = datetime(
            start_year, 1, 1, tzinfo=pytz.timezone("America/New_York")
        )
        end_date = datetime(
            start_year + 1, 1, 1, tzinfo=pytz.timezone("America/New_York")
        )
        daily_data = daily_data[
            (daily_data.index >= start_date) & (daily_data.index < end_date)
        ]

        if len(daily_data) == 0:
            print(f"[Question 6] Skipping {currency} as daily data is empty")
            continue

        daily_data = daily_data["Close"].to_list()
        country_1_currency, country_2_currency = currency_pairs[currency]
        country_1 = currency_to_country[country_1_currency]

        is_trend_upward = is_trend_reg(
            daily_data,
            threshold=hyperparameters["trend_threshold"],
            direction="increasing",
        )
        is_trend_downward = is_trend_reg(
            daily_data,
            threshold=hyperparameters["trend_threshold"],
            direction="decreasing",
        )
        if is_trend_upward:
            answer = options[1].format(
                country_1_currency=country_1_currency,
                country_2_currency=country_2_currency,
            )
        else:
            if is_trend_downward:
                answer = options[0].format(
                    country_1_currency=country_1_currency,
                    country_2_currency=country_2_currency,
                )
            else:
                continue

        question_text = question.format(
            country_1_currency=country_1_currency,
            country_2_currency=country_2_currency,
            year=start_year,
            country_1=country_1,
        )
        option_texts = [
            option.format(
                country_1_currency=country_1_currency,
                country_2_currency=country_2_currency,
            )
            for option in options
        ]
        qa_pairs.append(
            {
                "question": question_text,
                "options": option_texts,
                "answer": answer,
                "currency": currency,
                "ts": daily_data,
                "relevant_concepts": ["Exchange Rate", "Trend"],
                "domain": "finance",
                "detractor_types": ["Incorrect reasoning"],
                "question_type": "multiple_choice",
                "ticker": currency,
                "format_hint": "Please answer the question and provide the correct option letter, e.g., [A], [B], [C], [D], and option content at the end of your answer. All information need to answer the question is given. If you are unsure, please provide your best guess.",
            }
        )
    return qa_pairs


def question_7(num_samples, verbose=False):
    session = requests.Session(impersonate="chrome")
    hyperparameters = {"pct_more_than_threshold": 0.6}
    question = "You are given daily stock price chart for stock {ticker1} and {ticker2}. Which of the given stocks has higher volatility?"
    options = [
        "{higher_ticker}: The stock price shows sharp fluctuations and high volatility over the past year.",
        "{higher_ticker}: The stock price shows a steady increase with minor fluctuations over the past year.",
        "Both charts have similar volatility levels.",
    ]
    qa_pairs = []
    num_samples = num_samples
    attemptted_tickers = dict()

    while len(qa_pairs) < num_samples:
        if verbose:
            print(f"[Question 7] Generating question {len(qa_pairs)}")
        pair = random.sample(SP500_TICKERS, 2)
        pair = sorted(pair)
        ticker1, ticker2 = pair

        if (ticker1, ticker2) in attemptted_tickers and len(
            attemptted_tickers[ticker1, ticker2]
        ) >= hyperparameters["max_dates_for_same_pair"]:
            print(f"Skipping {pair} as already attempted 5 times")
            continue
        elif (ticker1, ticker2) not in attemptted_tickers:
            attemptted_tickers[ticker1, ticker2] = set()

        start_year, daily_data1, daily_data2 = get_pairs_prices(
            ticker1, ticker2, "random_year", attemptted_tickers=attemptted_tickers
        )
        if start_year is None:
            # one of the stock is very new, hardcode to never ask again
            attemptted_tickers[ticker1, ticker2] = set(
                list(range(hyperparameters["max_dates_for_same_pair"] + 1))
            )
            continue
        attemptted_tickers[ticker1, ticker2].add(start_year)

        if daily_data1 is None or daily_data2 is None:
            print(f"Skipping {(ticker1, ticker2)} as daily data is empty")
            continue

        volatility1 = get_volatility(daily_data1)
        volatility2 = get_volatility(daily_data2)

        if volatility1 > volatility2:
            percent_more_than_threshold = (volatility1 - volatility2) / volatility2
            if percent_more_than_threshold > hyperparameters["pct_more_than_threshold"]:
                higher_ticker = ticker1
            else:  # inserted
                higher_ticker = None
        elif volatility2 > volatility1:
            percent_more_than_threshold = (volatility2 - volatility1) / volatility1
            if percent_more_than_threshold > hyperparameters["pct_more_than_threshold"]:
                higher_ticker = ticker2
            else:  # inserted
                higher_ticker = None
        else:  # inserted
            higher_ticker = None

        if higher_ticker is None:
            continue

        answer = options[0].format(higher_ticker=higher_ticker)
        question_text = question.format(ticker1=ticker1, ticker2=ticker2)
        option_texts = [
            option.format(higher_ticker=higher_ticker) for option in options
        ]

        qa_pairs.append(
            {
                "question": question_text,
                "options": option_texts,
                "answer": answer,
                "ticker1": ticker1,
                "ticker2": ticker2,
                "ts1": daily_data1,
                "ts2": daily_data2,
                "relevant_concepts": ["Volatility"],
                "domain": "finance",
                "detractor_types": ["Incorrect reasoning"],
                "question_type": "multiple_choice",
                "format_hint": "Please answer the question and provide the correct option letter, e.g., [A], [B], [C], [D], and option content at the end of your answer. All information need to answer the question is given. If you are unsure, please provide your best guess.",
            }
        )
    return qa_pairs


def question_8(num_samples, verbose=False):
    session = requests.Session(impersonate="chrome")
    """
    Generate questions testing understanding of the relationship between trading volume and stock price movements.
    This tests if students can identify how volume confirms or contradicts price trends.
    """
    hyperparameters = {
        "max_dates_for_same_ticker": 5,
        "correlation_threshold": 0.4,
        "max_attempts": 300,
        "min_proportion_of_correlated_pairs": 0.6,
    }

    question = "Based on the daily price and trading volume chart of {ticker} over the past year, how would you describe the relationship between price movement and trading volume?"

    options = [
        "There is a strong positive correlation, with price increases typically accompanied by higher trading volumes.",
        "There is a strong negative correlation, with price increases typically accompanied by lower trading volumes.",
        "There is no significant correlation between price movements and trading volume.",
        "Price increases are associated with decreasing volume, while price decreases are associated with increasing volume.",
    ]

    qa_pairs = []
    attempted_tickers = {}
    attempts = 0

    while len(qa_pairs) < num_samples and attempts < hyperparameters["max_attempts"]:
        attempts += 1
        if verbose:
            print(f"[Question 8]: Generating question {len(qa_pairs)} / {num_samples}")

        ticker = random.choice(SP500_TICKERS)

        if (
            ticker in attempted_tickers
            and len(attempted_tickers[ticker])
            >= hyperparameters["max_dates_for_same_ticker"]
        ):
            print(f"Skipping {ticker} as already attempted maximum times")
            continue

        yf_client = yf.Ticker(ticker, session=session)
        daily_data = yf_client.history(period="max", interval="1d")

        if daily_data.empty:
            print(f"Skipping {ticker} as daily data is empty")
            continue

        start_year = daily_data.index[0].year
        if start_year >= 2023:
            print(f"Skipping {ticker} as start year is 2023")
            continue

        start_year = random.choice(range(start_year, 2023))

        if ticker not in attempted_tickers:
            attempted_tickers[ticker] = {start_year}
        else:
            if start_year in attempted_tickers[ticker]:
                continue
            attempted_tickers[ticker].add(start_year)

        start_date = datetime(
            start_year, 1, 1, tzinfo=pytz.timezone("America/New_York")
        )
        end_date = datetime(
            start_year + 1, 1, 1, tzinfo=pytz.timezone("America/New_York")
        )

        daily_data = daily_data[
            (daily_data.index >= start_date) & (daily_data.index < end_date)
        ]

        if len(daily_data) < 200:  # Need sufficient trading days
            print(f"Skipping {ticker} as not enough trading days in selected period")
            continue

        prices = daily_data["Close"].to_list()
        volumes = daily_data["Volume"].to_list()

        if len(prices) != len(volumes) or len(prices) == 0:
            print(f"Skipping {ticker} due to data mismatch")
            continue

        # make sure there is no zero volume
        if 0 in volumes:
            print(f"Skipping {ticker} as there is zero volume")
            continue

        returns = np.diff(prices) / prices[:-1]

        volume_changes = np.diff(volumes) / volumes[:-1]

        try:
            corr_all = np.corrcoef(returns, volume_changes)[0, 1]
            pos_indices = np.where(returns > 0)[0]
            if len(pos_indices) > 20:  # Need enough data points
                pos_returns = returns[pos_indices]
                pos_volumes = volume_changes[pos_indices]
                corr_pos = np.corrcoef(pos_returns, pos_volumes)[0, 1]
            else:
                corr_pos = 0

            neg_indices = np.where(returns < 0)[0]
            if len(neg_indices) > 20:  # Need enough data points
                neg_returns = returns[neg_indices]
                neg_volumes = volume_changes[neg_indices]
                corr_neg = np.corrcoef(neg_returns, neg_volumes)[0, 1]
            else:
                corr_neg = 0

            if abs(corr_all) > hyperparameters["correlation_threshold"]:
                if corr_all > 0:
                    answer = options[0]
                else:
                    answer = options[1]
            elif (
                corr_pos > hyperparameters["correlation_threshold"]
                and corr_neg > hyperparameters["correlation_threshold"]
            ):
                continue
            else:
                answer = options[2]

            question_text = question.format(ticker=ticker)

            qa_pairs.append(
                {
                    "question": question_text,
                    "options": options,
                    "answer": answer,
                    "ticker": ticker,
                    "ts1": prices,
                    "ts2": volumes,
                    "relevant_concepts": [
                        "Volume-Price Relationship",
                        "Market Indicators",
                    ],
                    "domain": "finance",
                    "detractor_types": ["Incorrect reasoning"],
                    "question_type": "multiple_choice",
                    "format_hint": "Please answer the question and provide the correct option letter, e.g., [A], [B], [C], [D], and option content at the end of your answer. All information need to answer the question is given. If you are unsure, please provide your best guess.",
                }
            )
        except Exception as e:
            print(f"Error processing {ticker}: {e}")
            continue

        if len(qa_pairs) == num_samples:
            num_correlated_pairs = 0
            for sample in qa_pairs:
                if sample["answer"] == options[0] or sample["answer"] == options[1]:
                    num_correlated_pairs += 1
            if num_correlated_pairs < int(
                hyperparameters["min_proportion_of_correlated_pairs"] * num_samples
            ):
                for i in range(len(qa_pairs)):
                    if qa_pairs[i]["answer"] == options[2]:
                        qa_pairs.pop(i)
                        break
            if verbose:
                print(
                    f"[Question 8] Number of correlated pairs: {num_correlated_pairs}"
                )

    return qa_pairs


def question_9(num_samples, verbose=False):
    session = requests.Session(impersonate="chrome")
    """
    Generate questions testing understanding of autocorrelation in stock returns.
    This tests if students can identify patterns where returns exhibit serial correlation.
    """
    hyperparameters = {
        "max_dates_for_same_ticker": 5,
        "correlation_threshold": 0.25,  # Threshold for significant autocorrelation
        "max_lag": 1,  # Maximum lag to test for autocorrelation
        "max_attempts": 300,
        "min_proportion_of_autocorrelated_pairs": 0.6,
    }

    question = "Given the daily returns of {ticker} over the past year, which of the following statements is most accurate regarding the pattern of returns?"

    options = [
        "The stock exhibits positive autocorrelation in returns, where positive returns are likely to be followed by more positive returns (momentum effect).",
        "The stock exhibits negative autocorrelation in returns, where positive returns are likely to be followed by negative returns (mean reversion effect).",
        "The stock returns follow a random walk pattern with no significant autocorrelation, suggesting market efficiency.",
        "The stock exhibits a cyclical pattern with alternating positive and negative autocorrelation at different lags.",
    ]

    qa_pairs = []
    attempted_tickers = {}
    attempts = 0

    def analyze_autocorrelation(prices, max_lag=5):
        """
        Analyze autocorrelation in stock returns

        Args:
            prices (list): List of stock prices
            max_lag (int): Maximum lag to test

        Returns:
            (str, float, list): Type of autocorrelation, strength, and autocorrelation values
        """
        import numpy as np
        from statsmodels.tsa.stattools import acf

        returns = np.diff(prices) / prices[:-1]

        try:
            acf_values = acf(returns, nlags=max_lag, fft=False)

            acf_values = acf_values[1:]

            significant_acf = [
                abs(val) > hyperparameters["correlation_threshold"]
                for val in acf_values
            ]

            if not any(significant_acf):
                return "random", 0, acf_values

            pos_count = sum(
                1
                for val in acf_values
                if val > hyperparameters["correlation_threshold"]
            )
            neg_count = sum(
                1
                for val in acf_values
                if val < -hyperparameters["correlation_threshold"]
            )

            if pos_count > 0 and neg_count > 0:
                alternating = all(
                    (acf_values[i] * acf_values[i + 1] < 0)
                    for i in range(len(acf_values) - 1)
                    if abs(acf_values[i]) > hyperparameters["correlation_threshold"]
                    and abs(acf_values[i + 1])
                    > hyperparameters["correlation_threshold"]
                )

                if alternating:
                    return "cyclical", max(abs(val) for val in acf_values), acf_values
                else:
                    return "random", 0, acf_values
            elif pos_count > 0:
                return "positive", max(acf_values), acf_values
            else:
                return "negative", min(acf_values), acf_values

        except Exception as e:
            print(f"Error in autocorrelation calculation: {e}")
            return "random", 0, []

    while len(qa_pairs) < num_samples and attempts < hyperparameters["max_attempts"]:
        attempts += 1
        if verbose:
            print(f"[Question 9]: Generating question {len(qa_pairs)} / {num_samples}")

        ticker = random.choice(SP500_TICKERS)

        if (
            ticker in attempted_tickers
            and len(attempted_tickers[ticker])
            >= hyperparameters["max_dates_for_same_ticker"]
        ):
            print(f"Skipping {ticker} as already attempted maximum times")
            continue

        yf_client = yf.Ticker(ticker, session=session)
        daily_data = yf_client.history(period="max", interval="1d")

        if daily_data.empty:
            print(f"Skipping {ticker} as daily data is empty")
            continue

        start_year = daily_data.index[0].year
        if start_year >= 2023:
            print(f"Skipping {ticker} as start year is 2023")
            continue

        start_year = random.choice(range(start_year, 2023))

        if ticker not in attempted_tickers:
            attempted_tickers[ticker] = {start_year}
        else:
            if start_year in attempted_tickers[ticker]:
                continue
            attempted_tickers[ticker].add(start_year)

        start_date = datetime(
            start_year, 1, 1, tzinfo=pytz.timezone("America/New_York")
        )
        end_date = datetime(
            start_year + 1, 1, 1, tzinfo=pytz.timezone("America/New_York")
        )

        daily_data = daily_data[
            (daily_data.index >= start_date) & (daily_data.index < end_date)
        ]

        if len(daily_data) < 200:  # Need sufficient trading days
            print(f"Skipping {ticker} as not enough trading days in selected period")
            continue

        prices = daily_data["Close"].to_list()

        try:
            acf_type, acf_strength, acf_values = analyze_autocorrelation(
                prices, max_lag=hyperparameters["max_lag"]
            )

            returns = np.diff(prices) / prices[:-1]

            if (
                acf_type == "positive"
                and abs(acf_strength) > hyperparameters["correlation_threshold"]
            ):
                answer = options[0]
            elif (
                acf_type == "negative"
                and abs(acf_strength) > hyperparameters["correlation_threshold"]
            ):
                answer = options[1]
            elif (
                acf_type == "cyclical"
                and abs(acf_strength) > hyperparameters["correlation_threshold"]
            ):
                answer = options[3]
            else:
                answer = options[2]

            question_text = question.format(ticker=ticker)

            qa_pairs.append(
                {
                    "question": question_text,
                    "options": options,
                    "answer": answer,
                    "ticker": ticker,
                    "ts": prices,
                    "returns": returns.tolist(),
                    "acf_values": acf_values.tolist()
                    if isinstance(acf_values, np.ndarray)
                    else acf_values,
                    "relevant_concepts": [
                        "Autocorrelation",
                        "Market Efficiency",
                        "Time Series Analysis",
                    ],
                    "domain": "finance",
                    "detractor_types": ["Incorrect reasoning"],
                    "question_type": "multiple_choice",
                    "format_hint": "Please answer the question and provide the correct option letter, e.g., [A], [B], [C], [D], and option content at the end of your answer. All information need to answer the question is given. If you are unsure, please provide your best guess.",
                }
            )
        except Exception as e:
            print(f"Error processing {ticker}: {e}")
            continue

        if len(qa_pairs) == num_samples:
            num_autocorrelated_pairs = 0
            for sample in qa_pairs:
                if sample["answer"] == options[0] or sample["answer"] == options[1]:
                    num_autocorrelated_pairs += 1
            if num_autocorrelated_pairs < int(
                hyperparameters["min_proportion_of_autocorrelated_pairs"] * num_samples
            ):
                for i in range(len(qa_pairs)):
                    if (
                        qa_pairs[i]["answer"] == options[2]
                        or qa_pairs[i]["answer"] == options[3]
                    ):
                        qa_pairs.pop(i)
                        break
            if verbose:
                print(
                    f"[Question 9] Number of autocorrelated pairs: {num_autocorrelated_pairs}"
                )

    return qa_pairs
