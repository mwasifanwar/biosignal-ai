# utils/data_loader.py
import numpy as np
import pickle
import json
from typing import Dict, List, Tuple, Any
from pathlib import Path

class NeuralDataLoader:
    def __init__(self, data_dir: str = "./data"):
        self.data_dir = Path(data_dir)
        self.supported_formats = ['.npy', '.npz', '.pkl', '.json']
    
    def load_eeg_data(self, file_path: str) -> Dict[str, Any]:
        file_path = self.data_dir / file_path
        
        if file_path.suffix == '.npy':
            data = np.load(file_path)
            return {'data': data, 'type': 'eeg', 'format': 'numpy'}
        
        elif file_path.suffix == '.npz':
            data = np.load(file_path)
            return {**data, 'type': 'eeg', 'format': 'npz'}
        
        elif file_path.suffix == '.pkl':
            with open(file_path, 'rb') as f:
                data = pickle.load(f)
            return {**data, 'type': 'eeg', 'format': 'pickle'}
        
        else:
            raise ValueError(f"Unsupported file format: {file_path.suffix}")
    
    def load_fmri_data(self, file_path: str) -> Dict[str, Any]:
        file_path = self.data_dir / file_path
        
        if file_path.suffix == '.npy':
            data = np.load(file_path)
            return {'data': data, 'type': 'fmri', 'format': 'numpy'}
        
        elif file_path.suffix == '.npz':
            data = np.load(file_path)
            return {**data, 'type': 'fmri', 'format': 'npz'}
        
        else:
            raise ValueError(f"Unsupported file format for fMRI: {file_path.suffix}")
    
    def load_bci_session(self, session_file: str) -> Dict[str, Any]:
        session_path = self.data_dir / session_file
        
        if session_path.suffix == '.json':
            with open(session_path, 'r') as f:
                session_data = json.load(f)
            return session_data
        
        else:
            raise ValueError(f"Unsupported session format: {session_path.suffix}")
    
    def save_processed_data(self, data: Dict[str, Any], file_path: str):
        file_path = self.data_dir / file_path
        
        if file_path.suffix == '.npy':
            np.save(file_path, data['data'])
        
        elif file_path.suffix == '.npz':
            np.savez(file_path, **data)
        
        elif file_path.suffix == '.pkl':
            with open(file_path, 'wb') as f:
                pickle.dump(data, f)
        
        else:
            raise ValueError(f"Unsupported output format: {file_path.suffix}")
    
    def create_synthetic_eeg_data(self, num_samples: int = 1000, num_channels: int = 19, 
                                duration: float = 5.0, sampling_rate: int = 256) -> Dict[str, Any]:
        time_points = int(duration * sampling_rate)
        time_axis = np.linspace(0, duration, time_points)
        
        synthetic_data = np.zeros((num_samples, num_channels, time_points))
        labels = np.random.randint(0, 4, num_samples)
        
        for i in range(num_samples):
            for channel in range(num_channels):
                noise = np.random.normal(0, 0.1, time_points)
                
                if labels[i] == 0:
                    signal = 0.5 * np.sin(2 * np.pi * 10 * time_axis)
                elif labels[i] == 1:
                    signal = 0.5 * np.sin(2 * np.pi * 12 * time_axis)
                elif labels[i] == 2:
                    signal = 0.3 * np.sin(2 * np.pi * 8 * time_axis)
                else:
                    signal = 0.4 * np.sin(2 * np.pi * 15 * time_axis)
                
                synthetic_data[i, channel, :] = signal + noise
        
        return {
            'data': synthetic_data,
            'labels': labels,
            'sampling_rate': sampling_rate,
            'channels': num_channels,
            'duration': duration
        }
    
    def create_synthetic_fmri_data(self, num_samples: int = 100, 
                                 dimensions: Tuple[int, int, int] = (64, 64, 64),
                                 num_timepoints: int = 200) -> Dict[str, Any]:
        synthetic_data = np.zeros((num_samples, *dimensions, num_timepoints))
        labels = np.random.randint(0, 3, num_samples)
        
        for i in range(num_samples):
            base_signal = np.random.normal(0, 1, dimensions)
            
            if labels[i] == 0:
                activation_region = base_signal[20:30, 20:30, 20:30]
                activation_region += np.random.normal(2, 0.5, activation_region.shape)
            elif labels[i] == 1:
                activation_region = base_signal[40:50, 40:50, 40:50]
                activation_region += np.random.normal(1.5, 0.3, activation_region.shape)
            
            for t in range(num_timepoints):
                time_variation = np.sin(2 * np.pi * t / 50) * 0.1
                synthetic_data[i, ..., t] = base_signal + time_variation
        
        return {
            'data': synthetic_data,
            'labels': labels,
            'dimensions': dimensions,
            'timepoints': num_timepoints
        }
    
    def split_dataset(self, data: Dict[str, Any], train_ratio: float = 0.7, 
                     val_ratio: float = 0.15, test_ratio: float = 0.15) -> Dict[str, Dict[str, Any]]:
        total_samples = len(data['data'])
        indices = np.random.permutation(total_samples)
        
        train_end = int(train_ratio * total_samples)
        val_end = train_end + int(val_ratio * total_samples)
        
        train_indices = indices[:train_end]
        val_indices = indices[train_end:val_end]
        test_indices = indices[val_end:]
        
        splits = {}
        
        splits['train'] = {
            'data': data['data'][train_indices],
            'labels': data['labels'][train_indices] if 'labels' in data else None
        }
        
        splits['val'] = {
            'data': data['data'][val_indices],
            'labels': data['labels'][val_indices] if 'labels' in data else None
        }
        
        splits['test'] = {
            'data': data['data'][test_indices],
            'labels': data['labels'][test_indices] if 'labels' in data else None
        }
        
        return splits
    
    def normalize_data(self, data: np.ndarray, method: str = 'standard') -> np.ndarray:
        if method == 'standard':
            mean = np.mean(data, axis=-1, keepdims=True)
            std = np.std(data, axis=-1, keepdims=True)
            return (data - mean) / (std + 1e-8)
        
        elif method == 'minmax':
            min_val = np.min(data, axis=-1, keepdims=True)
            max_val = np.max(data, axis=-1, keepdims=True)
            return (data - min_val) / (max_val - min_val + 1e-8)
        
        else:
            raise ValueError(f"Unsupported normalization method: {method}")
    
    def add_noise(self, data: np.ndarray, noise_level: float = 0.1) -> np.ndarray:
        noise = np.random.normal(0, noise_level, data.shape)
        return data + noise
    
    def augment_data(self, data: np.ndarray, labels: np.ndarray, 
                    augmentation_factor: int = 2) -> Tuple[np.ndarray, np.ndarray]:
        augmented_data = []
        augmented_labels = []
        
        for i in range(len(data)):
            original_sample = data[i]
            original_label = labels[i]
            
            augmented_data.append(original_sample)
            augmented_labels.append(original_label)
            
            for _ in range(augmentation_factor - 1):
                augmented_sample = original_sample.copy()
                
                augmentation_type = np.random.choice(['noise', 'shift', 'scale'])
                
                if augmentation_type == 'noise':
                    noise = np.random.normal(0, 0.05, original_sample.shape)
                    augmented_sample += noise
                
                elif augmentation_type == 'shift':
                    shift = np.random.randint(-5, 5)
                    if len(original_sample.shape) == 1:
                        augmented_sample = np.roll(original_sample, shift)
                    else:
                        augmented_sample = np.roll(original_sample, shift, axis=-1)
                
                elif augmentation_type == 'scale':
                    scale_factor = np.random.uniform(0.8, 1.2)
                    augmented_sample *= scale_factor
                
                augmented_data.append(augmented_sample)
                augmented_labels.append(original_label)
        
        return np.array(augmented_data), np.array(augmented_labels)