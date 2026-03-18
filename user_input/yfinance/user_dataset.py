from io import StringIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from curl_cffi import requests
from matplotlib.ticker import MaxNLocator
from tqdm import tqdm

from user_input.base_dataset import BaseDataset


class UserDataset(BaseDataset):
    def __init__(self):
        super().__init__()
        self.config = self.get_config(Path(__file__).resolve().parent / "config.yaml")

        metadata_cache_file = getattr(
            self.config, "metadata_cache_file", "yfinance_metadata.csv"
        )
        self._session = requests.Session(impersonate="chrome")
        self.df = self._load_ticker_metadata(Path(self.config.basepath) / metadata_cache_file)

    def _load_sp500_tickers(self) -> list[str]:
        """Load S&P 500 tickers from Wikipedia with proper headers."""
        url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
        headers = {"User-Agent": "Mozilla/5.0"}
        response = requests.get(url, headers=headers)
        response.raise_for_status()
        sp500_df = pd.read_html(StringIO(response.text))[0]
        return sp500_df["Symbol"].tolist()

    def _load_ticker_list(self) -> list[str]:
        """Load ticker list based on configuration."""
        if hasattr(self.config, 'use_sp500') and self.config.use_sp500:
            tickers = self._load_sp500_tickers()
            print(f"Loaded {len(tickers)} S&P 500 tickers")
        else:
            tickers = getattr(self.config, 'tickers', ['AAPL', 'GOOGL', 'MSFT', 'TSLA', 'AMZN'])
            print(f"Using configured tickers: {tickers}")

        exclude_tickers = getattr(self.config, 'exclude_tickers', [])
        if exclude_tickers:
            tickers = [t for t in tickers if t not in exclude_tickers]
            print(f"Excluded {len(exclude_tickers)} tickers, {len(tickers)} remaining")

        print(f"Dataset will support {len(tickers)} tickers")
        return tickers

    def _load_ticker_metadata(self, cache_path: Path | None) -> pd.DataFrame:
        """Load or cache ticker metadata."""
        if cache_path and cache_path.exists():
            print(f"Loading metadata from cache: {cache_path}")
            return pd.read_csv(cache_path, index_col=0)

        print("Loading ticker metadata...")
        tickers = self._load_ticker_list()
        df_data = []
        for i, ticker in enumerate(tqdm(tickers, desc="Loading metadata")):
            row = {'ticker_id': i, 'ticker': ticker}
            try:
                yf_client = yf.Ticker(ticker, session=self._session)
                info = yf_client.info
                summary = info.get('longBusinessSummary') or ''
                row.update({
                    'company_name': info.get('longName', ticker),
                    'sector': info.get('sector', 'Unknown'),
                    'industry': info.get('industry', 'Unknown'),
                    'market_cap': info.get('marketCap', None),
                    'country': info.get('country', 'Unknown'),
                    'currency': info.get('currency', 'USD'),
                    'exchange': info.get('exchange', 'Unknown'),
                    'business_summary': summary[:200] + '...' if summary else '',
                })
            except Exception as e:
                print(f"Could not load metadata for {ticker}: {str(e)}")
                row.update({
                    'company_name': ticker,
                    'sector': 'Unknown',
                    'industry': 'Unknown',
                    'market_cap': None,
                    'country': 'Unknown',
                    'currency': 'USD',
                    'exchange': 'Unknown',
                    'business_summary': '',
                })
            df_data.append(row)

        df = pd.DataFrame(df_data)
        df.set_index('ticker_id', inplace=True)

        if cache_path:
            print(f"Saving metadata to cache: {cache_path}")
            df.to_csv(cache_path)
        return df
            
    def __len__(self):
        return len(self.df)
    
    def query(self, ticker_id: int, 
              start_date: str | None = None, 
              end_date: str | None = None,
              period: str | None = None,
              interval: str | None = None) -> list[float]:
        """
        Query Close prices by ticker_id from dataframe.
        
        Args:
            ticker_id: Ticker ID from the dataframe index
            start_date: Start date for data (YYYY-MM-DD format)
            end_date: End date for data (YYYY-MM-DD format)
            period: Period for data (e.g., '1y', '2y', 'max')
            interval: Data interval (e.g., '1d', '1h', '5m')
        
        Returns:
            List of Close prices (float values)
        """
        if ticker_id not in self.df.index:
            raise IndexError(f"Ticker ID {ticker_id} not found in dataframe")
        
        ticker_symbol = self.df.loc[ticker_id, 'ticker']
        
        if period is None:
            period = getattr(self.config, 'period', '2y')
        if interval is None:
            interval = getattr(self.config, 'interval', '1d')
        
        yf_client = yf.Ticker(ticker_symbol, session=self._session)
        
        try:
            if start_date and end_date:
                data = yf_client.history(
                    start=start_date, 
                    end=end_date,
                    interval=interval,
                    auto_adjust=True,
                    prepost=True
                )
            else:
                data = yf_client.history(
                    period=period,
                    interval=interval,
                    auto_adjust=True,
                    prepost=True
                )
            
            if data.empty:
                raise ValueError(f"No data available for ticker {ticker_symbol}")
            
            if 'Close' not in data.columns:
                raise ValueError(f"No Close price data available for ticker {ticker_symbol}")
            
            close_data = data['Close'].dropna()
            
            if len(close_data) == 0:
                raise ValueError(f"No valid Close price data after cleaning for ticker {ticker_symbol}")
            
            return close_data.tolist()
            
        except Exception as e:
            raise RuntimeError(f"Failed to fetch data for {ticker_symbol}: {str(e)}")
    
    def describe(self):
        df = self.get_dataframe()
        
        description = ""
        for column in df.columns:
            if df[column].dtype.name == 'category':
                df[column] = df[column].cat.as_ordered()
            
            if column in ['market_cap']:
                non_null_values = df[column].dropna()
                if len(non_null_values) > 0:
                    description += f"{column} Statistics:\n"
                    description += f"  Count: {len(non_null_values)}\n"
                    description += f"  Mean: ${non_null_values.mean():,.0f}\n"
                    description += f"  Min: ${non_null_values.min():,.0f}\n"
                    description += f"  Max: ${non_null_values.max():,.0f}\n\n"
                continue
            elif column in ['business_summary']:
                continue
            
            value_counts = df[column].value_counts()
            if len(value_counts) < 8:
                description += f"{column} Value Counts:\n"
                description += f"{value_counts.to_string()}\n\n"
            else:
                top_4 = value_counts.head(4)
                bottom_2 = value_counts.tail(2)
                description += f"{column} Value Counts:\n"
                description += f"{top_4.to_string()}\n"
                description += "...\n"
                description += f"{bottom_2.to_string()}\n\n"
        
        desc = f"{description}\n\nYFinance Dataset (Simple Interface)\n"
        desc += f"Number of tickers: {len(self)}\n"
        desc += f"Default interval: {getattr(self.config, 'interval', '1d')}\n"
        desc += f"Default period: {getattr(self.config, 'period', '2y')}\n"
        desc += f"Metadata: Cached for fast access\n"
        desc += f"Price data: Fetched on-demand\n\n"
        
        desc += f"USAGE PATTERN:\n"
        desc += f"1. Get dataframe: df = dataset.get_dataframe()\n"
        desc += f"2. Filter dataframe: filtered_df = df[df['sector'] == 'Technology']\n"
        desc += f"3. Query by ticker_id: prices = dataset.query(ticker_id)\n\n"
        
        desc += f"Example:\n"
        desc += f"# Get all tickers\n"
        desc += f"df = dataset.get_dataframe()\n"
        desc += f"print(df.head())\n\n"
        desc += f"# Filter for technology companies\n"
        desc += f"tech_df = df[df['sector'] == 'Technology']\n\n"
        desc += f"# Get close prices for first tech company\n"
        desc += f"ticker_id = tech_df.index[0]\n"
        desc += f"prices = dataset.query(ticker_id)  # Returns list of floats\n"
        desc += f"print(f'Got {{len(prices)}} price points')\n\n"
        
        if len(self) > 0:
            try:
                example_ticker_id = self.df.index[0]
                example_ticker = self.df.loc[example_ticker_id, 'ticker']
                
                print(f"Fetching sample data for {example_ticker}...")
                sample_prices = self.query(example_ticker_id, period='100d')  # Small sample
                
                desc += f"Sample query result (ticker_id={example_ticker_id}, ticker='{example_ticker}'):\n"
                desc += f"prices = dataset.query({example_ticker_id})\n"
                desc += f"Result: List of {len(sample_prices)} float values\n"
                desc += f"First 5 prices: {sample_prices[:5]}\n"
                desc += f"Last 5 prices: {sample_prices[-5:]}\n"
                
            except Exception as e:
                desc += f"\nCould not load example data: {str(e)}\n"
        
        desc += f"\nDataFrame columns available for filtering:\n"
        desc += f"- ticker: Stock symbol\n"
        desc += f"- company_name: Full company name\n"
        desc += f"- sector: Business sector\n"
        desc += f"- industry: Specific industry\n"
        desc += f"- market_cap: Market capitalization\n"
        desc += f"- country: Company country\n"
        desc += f"- currency: Trading currency\n"
        desc += f"- exchange: Stock exchange\n"
        
        return desc

    @staticmethod
    def get_figure(series: np.ndarray) -> plt.Figure:
        """Create a simple financial plot for a single 1D time series."""
        series = np.asarray(series).flatten()

        fig, ax = plt.subplots(figsize=(16, 5))
        ax.plot(series, color='blue', linewidth=1.2)

        ax.set_ylabel("Value", fontsize=14)
        ax.set_xlabel("Time (days)", fontsize=14)
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis='both', which='major', labelsize=12)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=20))

        plt.tight_layout()
        return fig


if __name__ == "__main__":
    dataset = UserDataset()
    print(dataset.describe())
