from abc import ABC, abstractmethod
from typing import Any
import pandas as pd
import yaml
from argparse import Namespace
import numpy as np
import matplotlib.pyplot as plt


class BaseDataset(ABC):
    """
    Abstract base class for querying time-series data and auxiliary information.
    """
    
    def __init__(self):
        self.df = pd.DataFrame()
    
    def get_config(self, config_path) -> Namespace:
        with open(config_path) as file:
            try:
                config = yaml.safe_load(file)
            except yaml.YAMLError as exc:
                print(exc)
            args = Namespace(**config)
            return args

    @abstractmethod
    def query(self, index: Any) -> Any:
        """
        Query a time-series by index or ID.

        Returns:
            Time_series_data
        """
        pass
    
    @abstractmethod
    def get_figure(self, data) -> plt.Figure:
        """
        Create a matplotlib figure for the given time-series data.

        Args:
            data: Time-series data to plot.

        Returns:
            A matplotlib Figure containing the plotted time-series data.
        """
        pass
    
    def get_dataframe(self) -> pd.DataFrame:
        """
        Return the dataframe with the data.
        """
        return self.df

    def describe(self) -> str:
        """
        Returns a description of the data source.
        """
        description = ""
        for column in self.df.columns:
            if self.df[column].dtype.name == 'category':
                self.df[column] = self.df[column].cat.as_ordered()
            value_counts = self.df[column].value_counts()
            description += f"{column} Value Counts:\n{value_counts}\n"
            description += f"Min: {self.df[column].min()}, Max: {self.df[column].max()}\n\n"
        return description