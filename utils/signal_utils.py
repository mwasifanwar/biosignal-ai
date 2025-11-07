# utils/signal_utils.py
import numpy as np
from scipy import signal, stats
from typing import Dict, List, Tuple, Any

class SignalProcessor:
    def __init__(self, sampling_rate: int = 256):
        self.sampling_rate = sampling_rate
    
    def filter_signal(self, data: np.ndarray, filter_type: str = 'bandpass', 
                     lowcut: float = 0.5, highcut: float = 45.0) -> np.ndarray:
        nyquist = 0.5 * self.sampling_rate
        
        if filter_type == 'bandpass':
            low = lowcut / nyquist
            high = highcut / nyquist
            b, a = signal.butter(4, [low, high], btype='band')
        
        elif filter_type == 'highpass':
            cutoff = lowcut / nyquist
            b, a = signal.butter(4, cutoff, btype='high')
        
        elif filter_type == 'lowpass':
            cutoff = highcut / nyquist
            b, a = signal.butter(4, cutoff, btype='low')
        
        else:
            raise ValueError(f"Unsupported filter type: {filter_type}")
        
        if len(data.shape) == 1:
            filtered_data = signal.filtfilt(b, a, data)
        else:
            filtered_data = np.zeros_like(data)
            for i in range(data.shape[0]):
                filtered_data[i] = signal.filtfilt(b, a, data[i])
        
        return filtered_data
    
    def remove_artifacts(self, data: np.ndarray, method: str = 'ica') -> np.ndarray:
        if method == 'ica':
            return self._ica_artifact_removal(data)
        elif method == 'regression':
            return self._regression_artifact_removal(data)
        else:
            raise ValueError(f"Unsupported artifact removal method: {method}")
    
    def _ica_artifact_removal(self, data: np.ndarray) -> np.ndarray:
        from sklearn.decomposition import FastICA
        
        ica = FastICA(n_components=data.shape[0], random_state=42)
        components = ica.fit_transform(data.T)
        
        artifact_components = self._identify_artifact_components(components)
        
        components[:, artifact_components] = 0
        cleaned_data = ica.inverse_transform(components).T
        
        return cleaned_data
    
    def _identify_artifact_components(self, components: np.ndarray) -> List[int]:
        artifact_components = []
        
        for i in range(components.shape[1]):
            component = components[:, i]
            
            kurtosis_val = stats.kurtosis(component)
            correlation_with_eyeblink = self._estimate_eyeblink_correlation(component)
            
            if kurtosis_val > 5 or correlation_with_eyeblink > 0.7:
                artifact_components.append(i)
        
        return artifact_components
    
    def _estimate_eyeblink_correlation(self, component: np.ndarray) -> float:
        eyeblink_template = self._create_eyeblink_template(len(component))
        correlation = np.corrcoef(component, eyeblink_template)[0, 1]
        return abs(correlation) if not np.isnan(correlation) else 0
    
    def _create_eyeblink_template(self, length: int) -> np.ndarray:
        t = np.linspace(0, 1, length)
        template = np.exp(-50 * (t - 0.5)**2)
        return template
    
    def _regression_artifact_removal(self, data: np.ndarray) -> np.ndarray:
        cleaned_data = data.copy()
        
        reference_channels = [0, 1]
        signal_channels = list(range(2, data.shape[0]))
        
        for channel in signal_channels:
            X = data[reference_channels].T
            y = data[channel]
            
            coefficients = np.linalg.lstsq(X, y, rcond=None)[0]
            predicted_artifact = X @ coefficients
            
            cleaned_data[channel] = y - predicted_artifact
        
        return cleaned_data
    
    def extract_epochs(self, data: np.ndarray, events: np.ndarray, 
                      epoch_start: float = -0.2, epoch_end: float = 0.8) -> np.ndarray:
        start_sample = int(epoch_start * self.sampling_rate)
        end_sample = int(epoch_end * self.sampling_rate)
        epoch_length = end_sample - start_sample
        
        epochs = np.zeros((len(events), data.shape[0], epoch_length))
        
        for i, event in enumerate(events):
            start_idx = event + start_sample
            end_idx = event + end_sample
            
            if start_idx >= 0 and end_idx <= data.shape[1]:
                epochs[i] = data[:, start_idx:end_idx]
        
        return epochs
    
    def compute_erp(self, epochs: np.ndarray) -> np.ndarray:
        return np.mean(epochs, axis=0)
    
    def time_frequency_analysis(self, data: np.ndarray, method: str = 'wavelet') -> Dict[str, Any]:
        if method == 'wavelet':
            return self._wavelet_transform(data)
        elif method == 'stft':
            return self._stft_transform(data)
        else:
            raise ValueError(f"Unsupported time-frequency method: {method}")
    
    def _wavelet_transform(self, data: np.ndarray) -> Dict[str, Any]:
        import pywt
        
        scales = np.arange(1, 128)
        frequencies = pywt.scale2frequency('morl', scales) * self.sampling_rate
        
        time_freq_data = {}
        
        for channel in range(data.shape[0]):
            coefficients, freqs = pywt.cwt(data[channel], scales, 'morl', 
                                         sampling_period=1.0/self.sampling_rate)
            time_freq_data[f'channel_{channel}'] = {
                'coefficients': coefficients,
                'frequencies': freqs,
                'power': np.abs(coefficients)**2
            }
        
        return time_freq_data
    
    def _stft_transform(self, data: np.ndarray) -> Dict[str, Any]:
        time_freq_data = {}
        
        for channel in range(data.shape[0]):
            f, t, Zxx = signal.stft(data[channel], self.sampling_rate, 
                                   nperseg=256, noverlap=128)
            time_freq_data[f'channel_{channel}'] = {
                'frequencies': f,
                'times': t,
                'coefficients': Zxx,
                'power': np.abs(Zxx)**2
            }
        
        return time_freq_data
    
    def compute_connectivity(self, data: np.ndarray, method: str = 'plv') -> np.ndarray:
        num_channels = data.shape[0]
        connectivity_matrix = np.zeros((num_channels, num_channels))
        
        for i in range(num_channels):
            for j in range(i + 1, num_channels):
                if method == 'plv':
                    connectivity = self._phase_locking_value(data[i], data[j])
                elif method == 'coherence':
                    connectivity = self._coherence(data[i], data[j])
                elif method == 'correlation':
                    connectivity = np.corrcoef(data[i], data[j])[0, 1]
                else:
                    raise ValueError(f"Unsupported connectivity method: {method}")
                
                connectivity_matrix[i, j] = connectivity
                connectivity_matrix[j, i] = connectivity
        
        return connectivity_matrix
    
    def _phase_locking_value(self, signal1: np.ndarray, signal2: np.ndarray) -> float:
        analytic1 = signal.hilbert(signal1)
        analytic2 = signal.hilbert(signal2)
        
        phase1 = np.angle(analytic1)
        phase2 = np.angle(analytic2)
        
        phase_diff = phase1 - phase2
        plv = np.abs(np.mean(np.exp(1j * phase_diff)))
        
        return plv
    
    def _coherence(self, signal1: np.ndarray, signal2: np.ndarray) -> float:
        f, Cxy = signal.coherence(signal1, signal2, self.sampling_rate, nperseg=256)
        
        avg_coherence = np.mean(Cxy[(f >= 1) & (f <= 40)])
        return avg_coherence
    
    def detect_events(self, data: np.ndarray, threshold: float = 3.0) -> Dict[str, Any]:
        events = {
            'spikes': [],
            'artifacts': [],
            'oscillations': []
        }
        
        for channel in range(data.shape[0]):
            channel_data = data[channel]
            
            z_scores = np.abs(stats.zscore(channel_data))
            spike_indices = np.where(z_scores > threshold)[0]
            
            for idx in spike_indices:
                if 10 < idx < len(channel_data) - 10:
                    events['spikes'].append({
                        'channel': channel,
                        'sample': idx,
                        'amplitude': channel_data[idx]
                    })
            
            large_amplitude = np.abs(channel_data) > 5 * np.std(channel_data)
            artifact_indices = np.where(large_amplitude)[0]
            
            for idx in artifact_indices:
                events['artifacts'].append({
                    'channel': channel,
                    'sample': idx,
                    'amplitude': channel_data[idx]
                })
        
        return events
    
    def resample_signal(self, data: np.ndarray, new_rate: int) -> np.ndarray:
        if new_rate == self.sampling_rate:
            return data
        
        num_samples = int(data.shape[1] * new_rate / self.sampling_rate)
        resampled_data = np.zeros((data.shape[0], num_samples))
        
        for channel in range(data.shape[0]):
            resampled_data[channel] = signal.resample(data[channel], num_samples)
        
        return resampled_data