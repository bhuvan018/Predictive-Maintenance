
import os
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Tuple, List, Dict, Optional
import yaml


class NASABearingDataLoader:
    
    
    def __init__(self, dataset_path: str, config_path: str = "config.yaml"):
        
        self.dataset_path = dataset_path
        self.config = self._load_config(config_path)
        self.sampling_rate = self.config.get('data', {}).get('sampling_rate', 20000)
        self.samples_per_file = self.config.get('data', {}).get('samples_per_file', 20480)
        
    def _load_config(self, config_path: str) -> dict:
        
        try:
            with open(config_path, 'r') as f:
                return yaml.safe_load(f)
        except FileNotFoundError:
            print(f"Warning: Config file {config_path} not found. Using defaults.")
            return {}
    
    def parse_timestamp(self, filename: str) -> datetime:
        
        try:
            
            basename = os.path.basename(filename)
            timestamp_str = basename.split('.')[0:6]  
            timestamp_str = '.'.join(timestamp_str)
            
            return datetime.strptime(timestamp_str, '%Y.%m.%d.%H.%M.%S')
        except Exception as e:
            print(f"Error parsing timestamp from {filename}: {e}")
            return datetime.min
    
    def load_single_file(self, filepath: str) -> np.ndarray:
        
        try:
            
            data = []
            with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        values = line.split()
                        
                        values = [float(v) for v in values if v]
                        if values:
                            data.append(values)
            
            if not data:
                print(f"Warning: File {filepath} is empty")
                return np.array([])
            
            
            data_array = np.array(data)
            
            
            if data_array.ndim == 1:
                data_array = data_array.reshape(-1, 1)
            
            return data_array
            
        except Exception as e:
            print(f"Error loading file {filepath}: {e}")
            return np.array([])
    
    def load_all_files(self, sort_by_time: bool = True, max_samples: Optional[int] = None) -> Tuple[np.ndarray, List[datetime], List[str]]:
        
        if not os.path.exists(self.dataset_path):
            raise FileNotFoundError(f"Dataset path not found: {self.dataset_path}")
        
        
        files = [f for f in os.listdir(self.dataset_path) 
                if os.path.isfile(os.path.join(self.dataset_path, f))]
        
        if not files:
            raise ValueError(f"No files found in {self.dataset_path}")
        
        
        file_info = []
        for filename in files:
            filepath = os.path.join(self.dataset_path, filename)
            timestamp = self.parse_timestamp(filename)
            file_info.append((timestamp, filepath, filename))
        
       
        if sort_by_time:
            file_info.sort(key=lambda x: x[0])
        
        
        data_chunks = []
        timestamps = []
        filepaths = []
        total_samples = 0
        
        print(f"Loading files (max_samples={max_samples if max_samples else 'all'})...")
        for timestamp, filepath, filename in file_info:
            if max_samples is not None and total_samples >= max_samples:
                print(f"Reached max_samples ({max_samples}), stopping load.")
                break
                
            data = self.load_single_file(filepath)
            if data.size > 0:
                
                if max_samples is not None:
                    remaining_samples = max_samples - total_samples
                    if len(data) > remaining_samples:
                        data = data[:remaining_samples]
                        print(f"Loaded {filename} (truncated to {len(data)} samples): {data.shape}")
                    else:
                        print(f"Loaded {filename}: {data.shape}")
                else:
                    print(f"Loaded {filename}: {data.shape}")
                
                data_chunks.append(data)
                timestamps.append(timestamp)
                filepaths.append(filepath)
                total_samples += len(data)
        
        if not data_chunks:
            raise ValueError("No valid data files found")
        
        
        data_array = np.vstack(data_chunks)
        
        print(f"Total data loaded: {data_array.shape}")
        if len(timestamps) > 0:
            print(f"Time span: {timestamps[0]} to {timestamps[-1]}")
        
        return data_array, timestamps, filepaths
    
    def create_time_series(self, data: np.ndarray, timestamps: List[datetime]) -> pd.DataFrame:
        
        
        time_index = []
        time_delta = pd.Timedelta(seconds=1/self.sampling_rate)
        
        for i, ts in enumerate(timestamps):
            file_start_time = ts
            for j in range(self.samples_per_file):
                sample_time = file_start_time + j * time_delta
                time_index.append(sample_time)
        
        
        time_index = time_index[:len(data)]
        
       
        column_names = [f'channel_{i+1}' for i in range(data.shape[1])]
        df = pd.DataFrame(data[:len(time_index)], index=time_index[:len(data)], columns=column_names)
        
        return df
    
    def identify_failure_points(self, timestamps: List[datetime], 
                               data: np.ndarray = None) -> Dict[str, datetime]:
        
        failures = {}
        
        if data is not None:
            
            rms_values = np.sqrt(np.mean(data**2, axis=1))
            
            
            mean_rms = np.mean(rms_values)
            std_rms = np.std(rms_values)
            threshold = mean_rms + 3 * std_rms
            
            
            failure_indices = np.where(rms_values > threshold)[0]
            
            if len(failure_indices) > 0:
                
                failure_idx = failure_indices[0]
                
                file_idx = failure_idx // self.samples_per_file
                if file_idx < len(timestamps):
                    failures['estimated_failure'] = timestamps[file_idx]
                    failures['failure_index'] = failure_idx
        else:
            
            if len(timestamps) > 0:
                failures['last_timestamp'] = timestamps[-1]
        
        return failures
    
    def get_dataset_info(self) -> Dict:
       
        files = [f for f in os.listdir(self.dataset_path) 
                if os.path.isfile(os.path.join(self.dataset_path, f))]
        
        if not files:
            return {}
        
        
        timestamps = [self.parse_timestamp(f) for f in files]
        timestamps = [ts for ts in timestamps if ts != datetime.min]
        timestamps.sort()
        
        info = {
            'num_files': len(files),
            'first_timestamp': timestamps[0] if timestamps else None,
            'last_timestamp': timestamps[-1] if timestamps else None,
            'duration_hours': None,
            'sampling_rate': self.sampling_rate,
            'samples_per_file': self.samples_per_file
        }
        
        if len(timestamps) >= 2:
            duration = timestamps[-1] - timestamps[0]
            info['duration_hours'] = duration.total_seconds() / 3600
        
        return info


def load_dataset(dataset_path: str = "data/NASA_Bearing_Dataset/1st_test/1st_test",
                 config_path: str = "config.yaml",
                 max_samples: Optional[int] = None) -> Tuple[np.ndarray, List[datetime], List[str]]:
    
    loader = NASABearingDataLoader(dataset_path, config_path)
    return loader.load_all_files(max_samples=max_samples)


if __name__ == "__main__":
    
    loader = NASABearingDataLoader("data/NASA_Bearing_Dataset/1st_test/1st_test")
    
    
    info = loader.get_dataset_info()
    print("\nDataset Info:")
    for key, value in info.items():
        print(f"  {key}: {value}")
    
    
    print("\nLoading sample files...")
    data, timestamps, filepaths = loader.load_all_files()
    
    print(f"\nLoaded {len(filepaths)} files")
    print(f"Data shape: {data.shape}")
    print(f"First timestamp: {timestamps[0]}")
    print(f"Last timestamp: {timestamps[-1]}")

