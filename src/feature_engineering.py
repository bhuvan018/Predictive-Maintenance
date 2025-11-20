"""
Feature Engineering for Motor Failure Prediction

This module extracts time-domain and frequency-domain features from vibration signals.
Features include RMS, Kurtosis, Skewness, FFT coefficients, and more.
"""

import numpy as np
import pandas as pd
from datetime import datetime
from scipy import signal
from scipy.fft import fft, fftfreq
from scipy.stats import kurtosis, skew
from sklearn.preprocessing import StandardScaler
from typing import Tuple, List, Optional
import yaml


class FeatureExtractor:
    
    
    def __init__(self, config_path: str = "config.yaml"):
        
        self.config = self._load_config(config_path)
        self.scaler = StandardScaler()
        self.fitted = False
        
    def _load_config(self, config_path: str) -> dict:
        
        try:
            with open(config_path, 'r') as f:
                return yaml.safe_load(f)
        except FileNotFoundError:
            print(f"Warning: Config file {config_path} not found. Using defaults.")
            return {}
    
    def extract_time_domain_features(self, signal_data: np.ndarray) -> np.ndarray:
        
        if signal_data.ndim == 1:
            signal_data = signal_data.reshape(-1, 1)
        
        num_channels = signal_data.shape[1]
        features = []
        
        for ch in range(num_channels):
            channel_data = signal_data[:, ch]
            
            
            channel_data = channel_data[np.isfinite(channel_data)]
            
            if len(channel_data) == 0:
                
                features.append([0.0] * 8)
                continue
            
            
            rms = np.sqrt(np.mean(channel_data**2))
            peak = np.max(np.abs(channel_data))
            peak_to_peak = np.max(channel_data) - np.min(channel_data)
            variance = np.var(channel_data)
            mean_val = np.mean(channel_data)
            
            
            kurt = kurtosis(channel_data, fisher=True)
            
           
            skewness = skew(channel_data)
            
            
            crest_factor = peak / rms if rms > 0 else 0.0
            
            features.append([rms, peak, peak_to_peak, kurt, skewness, 
                           crest_factor, variance, mean_val])
        
        features = np.array(features).T  
        
        
        if num_channels == 1:
            features = features.flatten()
        
        return features
    
    def extract_frequency_domain_features(self, signal_data: np.ndarray, 
                                         sampling_rate: float = 20000) -> np.ndarray:
        
        
        if signal_data.ndim == 1:
            signal_data = signal_data.reshape(-1, 1)
        
        num_channels = signal_data.shape[1]
        features = []
        
        for ch in range(num_channels):
            channel_data = signal_data[:, ch]
            
            
            channel_data = channel_data[np.isfinite(channel_data)]
            
            if len(channel_data) == 0:
                features.append([0.0] * 6)
                continue
            
            
            fft_vals = fft(channel_data)
            fft_magnitude = np.abs(fft_vals)
            fft_power = fft_magnitude**2
            
            
            frequencies = fftfreq(len(channel_data), 1/sampling_rate)
            
            positive_freq_idx = frequencies >= 0
            frequencies = frequencies[positive_freq_idx]
            fft_power = fft_power[positive_freq_idx]
            
            if len(fft_power) == 0:
                features.append([0.0] * 6)
                continue
            
            
            total_power = np.sum(fft_power)
            if total_power > 0:
                normalized_power = fft_power / total_power
            else:
                normalized_power = fft_power
            
            # Dominant frequency
            dominant_freq_idx = np.argmax(fft_power)
            dominant_freq = frequencies[dominant_freq_idx]
            
            # Spectral centroid (center of mass)
            spectral_centroid = np.sum(frequencies * normalized_power) if np.sum(normalized_power) > 0 else 0.0
            
            # Spectral rolloff 
            cumulative_power = np.cumsum(normalized_power)
            rolloff_idx = np.where(cumulative_power >= 0.85)[0]
            spectral_rolloff = frequencies[rolloff_idx[0]] if len(rolloff_idx) > 0 else frequencies[-1]
            
            # Spectral flux (rate of change)
            # Simplified: standard deviation of power spectrum
            spectral_flux = np.std(fft_power)
            
            # Bandwidth (spread of frequencies)
            bandwidth = np.sqrt(np.sum(((frequencies - spectral_centroid)**2) * normalized_power)) if np.sum(normalized_power) > 0 else 0.0
            
            # Total power
            total_power_feature = total_power
            
            features.append([dominant_freq, spectral_centroid, spectral_rolloff, 
                           spectral_flux, bandwidth, total_power_feature])
        
        features = np.array(features).T 
        
        
        if num_channels == 1:
            features = features.flatten()
        
        return features
    
    def extract_all_features(self, signal_data: np.ndarray, 
                           sampling_rate: float = 20000) -> np.ndarray:
       
        time_features = self.extract_time_domain_features(signal_data)
        freq_features = self.extract_frequency_domain_features(signal_data, sampling_rate)
        
        
        if time_features.ndim == 1 and freq_features.ndim == 1:
            all_features = np.concatenate([time_features, freq_features])
        else:
            all_features = np.vstack([time_features, freq_features])
        
        return all_features
    
    def create_windows(self, data: np.ndarray, window_size: int, 
                      overlap: float = 0.5) -> np.ndarray:
        
        if data.ndim == 1:
            data = data.reshape(-1, 1)
        
        step_size = int(window_size * (1 - overlap))
        num_windows = (len(data) - window_size) // step_size + 1
        
        windows = []
        for i in range(num_windows):
            start_idx = i * step_size
            end_idx = start_idx + window_size
            if end_idx <= len(data):
                windows.append(data[start_idx:end_idx])
        
        if len(windows) == 0:
            
            padded_data = np.pad(data, ((0, window_size - len(data)), (0, 0)), mode='edge')
            windows = [padded_data]
        
        return np.array(windows)
    
    def create_sequences(self, windows: np.ndarray, sequence_length: int, 
                        sampling_rate: float = 20000) -> Tuple[np.ndarray, np.ndarray]:
        
        num_windows = len(windows)
        window_size = windows.shape[1]
        num_channels = windows.shape[2] if windows.ndim > 2 else 1
        
        # Calculate number of features per window
        sample_window = windows[0]
        if sample_window.ndim == 1:
            sample_window = sample_window.reshape(-1, 1)
        sample_features = self.extract_all_features(sample_window, sampling_rate)
        num_features = len(sample_features) if sample_features.ndim == 1 else sample_features.size
        
        # Extract features for all windows
        window_features = []
        for i in range(num_windows):
            window_data = windows[i]
            if window_data.ndim == 1:
                window_data = window_data.reshape(-1, 1)
            features = self.extract_all_features(window_data, sampling_rate)
            # Flatten if multi-channel
            if features.ndim > 1:
                features = features.flatten()
            window_features.append(features)
        
        window_features = np.array(window_features)  # Shape: (num_windows, num_features)
        
        # Create sequences
        num_sequences = num_windows - sequence_length + 1
        if num_sequences <= 0:
            # Pad if necessary
            padding = sequence_length - num_windows
            window_features = np.pad(window_features, ((0, padding), (0, 0)), mode='edge')
            num_sequences = 1
        
        sequences = []
        for i in range(num_sequences):
            seq = window_features[i:i+sequence_length]
            sequences.append(seq)
        
        sequences = np.array(sequences)  # Shape: (num_sequences, sequence_length, num_features)
        
        # Labels will be created separately based on failure threshold
        labels = np.zeros(len(sequences))  # Placeholder
        
        return sequences, labels
    
    def create_labels(self, timestamps: List, failure_time: Optional[datetime] = None,
                     failure_threshold_hours: float = 24) -> np.ndarray:
       
        if failure_time is None:
            # If no failure time specified, use last timestamp as proxy
            if len(timestamps) > 0:
                failure_time = timestamps[-1]
            else:
                return np.zeros(len(timestamps))
        
        labels = np.zeros(len(timestamps))
        threshold_timedelta = pd.Timedelta(hours=failure_threshold_hours)
        
        for i, ts in enumerate(timestamps):
            time_to_failure = failure_time - ts
            if time_to_failure <= threshold_timedelta and time_to_failure.total_seconds() >= 0:
                labels[i] = 1  # Faulty
        
        return labels
    
    def fit_scaler(self, features: np.ndarray):
       
        self.scaler.fit(features)
        self.fitted = True
    
    def transform_features(self, features: np.ndarray) -> np.ndarray:
        
        if not self.fitted:
            raise ValueError("Scaler must be fitted before transforming features")
        
        return self.scaler.transform(features)
    
    def fit_transform_features(self, features: np.ndarray) -> np.ndarray:
        
        self.fit_scaler(features)
        return self.transform_features(features)
    
    def create_sequences_batch(self, windows: np.ndarray, sequence_length: int,
                               sampling_rate: float = 20000, batch_size: int = 1000,
                               start_idx: int = 0) -> Tuple[np.ndarray, int]:
       
        num_windows = len(windows)
        window_size = windows.shape[1]
        
        # Calculate number of features per window from first window
        sample_window = windows[0]
        if sample_window.ndim == 1:
            sample_window = sample_window.reshape(-1, 1)
        sample_features = self.extract_all_features(sample_window, sampling_rate)
        num_features = len(sample_features) if sample_features.ndim == 1 else sample_features.size
        
        # Process windows in batches
        end_idx = min(start_idx + batch_size + sequence_length - 1, num_windows)
        batch_windows = windows[start_idx:end_idx]
        
        if len(batch_windows) == 0:
            return np.array([]).reshape(0, sequence_length, num_features), start_idx
        
        # Extract features for batch windows
        window_features = []
        for i in range(len(batch_windows)):
            window_data = batch_windows[i]
            if window_data.ndim == 1:
                window_data = window_data.reshape(-1, 1)
            features = self.extract_all_features(window_data, sampling_rate)
            if features.ndim > 1:
                features = features.flatten()
            window_features.append(features)
        
        window_features = np.array(window_features)  # Shape: (batch_windows, num_features)
        
        # Create sequences from this batch
        # We can create sequences from indices 0 to len(batch_windows) - sequence_length
        num_sequences_in_batch = len(window_features) - sequence_length + 1
        if num_sequences_in_batch <= 0:
            return np.array([]).reshape(0, sequence_length, num_features), end_idx
        
        sequences_batch = []
        for i in range(num_sequences_in_batch):
            seq = window_features[i:i+sequence_length]
            sequences_batch.append(seq)
        
        sequences_batch = np.array(sequences_batch)  # Shape: (num_sequences_in_batch, sequence_length, num_features)
        
        # Next start index: move forward by batch_size (not including overlap)
        next_start_idx = start_idx + batch_size
        
        return sequences_batch, next_start_idx
    
    def process_data_in_batches(self, data: np.ndarray, window_size: int, 
                                overlap: float = 0.5, sequence_length: int = 100,
                                sampling_rate: float = 20000, batch_size: int = 1000,
                                output_path: Optional[str] = None) -> Tuple[int, int]:
       
        windows = self.create_windows(data, window_size, overlap)
        num_windows = len(windows)
        
        # Get feature size from first window
        sample_window = windows[0]
        if sample_window.ndim == 1:
            sample_window = sample_window.reshape(-1, 1)
        sample_features = self.extract_all_features(sample_window, sampling_rate)
        num_features = len(sample_features) if sample_features.ndim == 1 else sample_features.size
        
        # Process in batches
        all_sequences = []
        start_idx = 0
        batch_num = 0
        
        print(f"Processing {num_windows} windows in batches of {batch_size}...")
        
        while start_idx < num_windows:
            sequences_batch, next_start_idx = self.create_sequences_batch(
                windows, sequence_length, sampling_rate, batch_size, start_idx
            )
            
            if len(sequences_batch) > 0:
                all_sequences.append(sequences_batch)
                
                # Save batch if output path provided
                if output_path:
                    batch_path = output_path.replace('.npy', f'_batch_{batch_num}.npy')
                    np.save(batch_path, sequences_batch)
                    print(f"Saved batch {batch_num}: {len(sequences_batch)} sequences to {batch_path}")
            
            start_idx = next_start_idx
            batch_num += 1
            
            if batch_num % 10 == 0:
                print(f"Processed {batch_num} batches, {start_idx}/{num_windows} windows...")
        
        # Concatenate all batches
        if all_sequences:
            total_sequences = np.vstack(all_sequences)
            print(f"Total sequences created: {len(total_sequences)}")
            return len(total_sequences), num_features
        else:
            return 0, num_features


def extract_features_from_data(data: np.ndarray, window_size: int = 2048,
                               overlap: float = 0.5, sequence_length: int = 100,
                               sampling_rate: float = 20000) -> Tuple[np.ndarray, np.ndarray]:
   
    extractor = FeatureExtractor()
    
    # Create windows
    windows = extractor.create_windows(data, window_size, overlap)
    
    # Create sequences
    sequences, _ = extractor.create_sequences(windows, sequence_length, sampling_rate)
    
    # Extract features for each window (for analysis)
    window_features = []
    for window in windows:
        if window.ndim == 1:
            window = window.reshape(-1, 1)
        features = extractor.extract_all_features(window, sampling_rate)
        # Flatten if multi-channel
        if features.ndim > 1:
            features = features.flatten()
        window_features.append(features)
    
    window_features = np.array(window_features)
    
    return sequences, window_features


if __name__ == "__main__":
    
    print("Testing feature extraction...")
    
    
    t = np.linspace(0, 1, 2048)
    signal_data = np.sin(2 * np.pi * 50 * t) + 0.1 * np.random.randn(2048)
    signal_data = signal_data.reshape(-1, 1)
    
    extractor = FeatureExtractor()
    
    # Test time-domain features
    time_features = extractor.extract_time_domain_features(signal_data)
    print(f"Time-domain features shape: {time_features.shape}")
    print(f"Time-domain features: {time_features}")
    
    # Test frequency-domain features
    freq_features = extractor.extract_frequency_domain_features(signal_data, sampling_rate=20000)
    print(f"\nFrequency-domain features shape: {freq_features.shape}")
    print(f"Frequency-domain features: {freq_features}")
    
    # Test all features
    all_features = extractor.extract_all_features(signal_data, sampling_rate=20000)
    print(f"\nAll features shape: {all_features.shape}")
    print(f"Total number of features: {len(all_features)}")

