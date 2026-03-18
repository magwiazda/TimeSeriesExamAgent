from wfdb import rdrecord, rdann
from sklearn import preprocessing
from scipy.signal import find_peaks
import numpy as np
import pandas as pd
from tqdm import tqdm
import wfdb
from user_input.base_dataset import BaseDataset
from pathlib import Path
import matplotlib.pyplot as plt


def _extract_sample_info(data_path: Path, filelist: list[str], input_size: int) -> list[dict]:
    """Extract sample information without loading all signals into memory."""
    sample_info = []
    sample_id = 0
    
    for idx, filename in enumerate(filelist):
        record = rdrecord(str(data_path / filename), smooth_frames=True)
        signals0 = preprocessing.scale(np.nan_to_num(record.p_signal[:,0])).tolist()
        peaks, _ = find_peaks(signals0, distance=150)

        for peak in tqdm(peaks[1:-1], desc=f"File: {idx}/{len(filelist)}"):
            start, end = peak-input_size//2, peak+input_size//2
            ann = rdann(
                str(data_path / filename),
                extension='atr',
                sampfrom=start,
                sampto=end,
                return_label_elements=['symbol'],
            )
            annSymbol = ann.symbol

            if len(annSymbol) == 1:
                sample_info.append({
                    'sample_id': sample_id,
                    'filename': filename,
                    'peak_position': peak,
                    'start_position': start,
                    'end_position': end,
                    'label': annSymbol[0]
                })
                sample_id += 1

    return sample_info

    
class UserDataset(BaseDataset):
    def __init__(self):
        super().__init__()
        self.config = self.get_config(Path(__file__).resolve().parent / "config.yaml")
        self._texts = np.array([])
        
        self.basepath = Path(self.config.basepath)
        if not self.basepath.exists():
            self._download_data()
        
        filelist = [p.stem for p in self.basepath.glob("*.hea")]

        info_cache_path = self.basepath / "all_sample_info.npy"
        if info_cache_path.exists():
            self._sample_info = np.load(info_cache_path, allow_pickle=True).tolist()
        else:
            self._sample_info = _extract_sample_info(self.basepath, filelist, self.config.input_size)
            for i, info in enumerate(self._sample_info):
                info['sample_id'] = i
            np.save(info_cache_path, self._sample_info)

        self.n_classes = len(set([info['label'] for info in self._sample_info]))
        self.df = self._create_dataframe()

    def _download_data(self):
        """Download the MIT-BIH dataset if it doesn't exist."""
        wfdb.dl_database('mitdb', str(self.basepath))

    def _create_dataframe(self) -> pd.DataFrame:
        """Create DataFrame with sample information."""
        df_data = []
        for info in self._sample_info:
            df_data.append({
                'sample_id': info['sample_id'],
                'filename': info['filename'],
                'peak_position': info['peak_position'],
                'start_position': info['start_position'],
                'end_position': info['end_position'],
                'label': info['label'],
            })
        
        df = pd.DataFrame(df_data)
        df.set_index('sample_id', inplace=True)
        return df

    def get_dataframe(self) -> pd.DataFrame:
        """Return DataFrame with sample information."""
        return self.df[['label']]

    def query(self, sample_id: int) -> np.ndarray:
        """
        Query time series data for a single sample ID by loading it on-demand.
        
        Args:
            sample_id: Sample ID to query
            
        Returns:
            timeseries_data: numpy array of shape (n_leads, n_timepoints)
        """
        if sample_id >= len(self._sample_info) or sample_id < 0:
            raise ValueError(f"Sample ID {sample_id} not found in dataset")
        
        info = self._sample_info[sample_id]
        filename = info['filename']
        start = info['start_position']
        end = info['end_position']
        
        data_path = Path(self.config.basepath)
        record = rdrecord(str(data_path / filename), smooth_frames=True)
        
        signals0 = preprocessing.scale(np.nan_to_num(record.p_signal[:, 0]))
        signals1 = preprocessing.scale(np.nan_to_num(record.p_signal[:, 1]))
        
        segment0 = signals0[start:end]
        segment1 = signals1[start:end]
        
        return np.array([segment0, segment1])

    def __len__(self):
        return len(self._sample_info)
    
    @staticmethod
    def get_figure(ecg_data: np.ndarray) -> plt.Figure:
        ecg_data = np.array(ecg_data)

        if isinstance(ecg_data[0], (list, np.ndarray)):  # multiple signals
            n_signals = len(ecg_data)
            length = len(ecg_data[0])
            x = np.arange(length) / 360

            fig, axes = plt.subplots(n_signals, 1, figsize=(10, 4 * n_signals), sharex=True)

            if n_signals == 1:
                axes = [axes]  # ensure iterable

            colors = ['red', 'darkred', 'orange', 'purple']  # extend if more signals
            for i, signal in enumerate(ecg_data):
                axes[i].plot(x, signal, color=colors[i % len(colors)])
                axes[i].set_ylabel("Amplitude (mV)")
                axes[i].grid(True)

            axes[-1].set_xlabel("Time (seconds)")

        else:  # single signal
            length = len(ecg_data)
            x = np.arange(length) / 360

            fig, ax = plt.subplots(figsize=(10, 4))
            ax.plot(x, ecg_data, color='red')
            ax.set_xlabel("Time (seconds)")
            ax.set_ylabel("Amplitude (mV)")
            ax.grid(True)

        plt.tight_layout()
        return fig
    
    def get_all_sample_ids(self) -> list[int]:
        """Return all sample IDs available in the dataset."""
        return list(range(len(self._sample_info)))

    def describe(self) -> str:
        """Return a description of the dataset."""
        df = self.get_dataframe()
        
        desc = f"MIT-BIH Dataset (All Data)\n"
        desc += f"Number of samples: {len(self)}\n"
        desc += f"Number of classes: {self.n_classes}\n"
        desc += f"Input size: {self.config.input_size}\n"
        desc += f"ECG leads: 2 (signals 0 and 1)\n\n"
        
        desc += "Label Distribution:\n"
        label_counts = df.label.value_counts()
        for label, count in label_counts.items():
            desc += f"  {label}: {count} samples\n"
        
        target_label = 'S'
        s_samples = df[df.label == target_label]
        
        sample_id = s_samples.index[0]
        desc += f"\nExample query (finding timeseries with label '{target_label}'):\n"
        desc += f"df = user_dataset.get_dataframe()\n"
        desc += f"s_samples = df[df.label == '{target_label}']\n"
        desc += f"sample_id = s_samples.index[0]  # sample_id = {sample_id}\n"
        ts = self.query(sample_id)
        desc += f"ts = user_dataset.query(sample_id)\n\n"
        
        desc += f"Resulting ts shape: {ts.shape}\n"
        desc += f"Label for this sample: {df.loc[sample_id, 'label']}\n"
        
        return desc

if __name__ == "__main__":
    dataset = UserDataset()
    print(dataset.describe())