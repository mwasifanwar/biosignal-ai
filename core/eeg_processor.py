# core/eeg_processor.py
import numpy as np
import scipy.signal as signal
import pywt
from typing import Dict, List, Tuple, Any
from scipy import stats
import numpy.fft as fft

class EEGProcessor:
    def __init__(self, sampling_rate: int = 256):
        self.sampling_rate = sampling_rate
        self.bands = {
            'delta': (0.5, 4),
            'theta': (4, 8),
            'alpha': (8, 13),
            'beta': (13, 30),
            'gamma': (30, 45)
        }
        self.standard_channels = ['Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8', 
                                 'T7', 'C3', 'Cz', 'C4', 'T8', 'P7', 'P3', 
                                 'Pz', 'P4', 'P8', 'O1', 'O2']
    
    def preprocess_eeg(self, eeg_data: np.ndarray, channels: List[str] = None) -> Dict[str, Any]:
        processed = {}
        
        processed['original_data'] = eeg_data.copy()
        processed['cleaned_data'] = self._remove_artifacts(eeg_data)
        processed['filtered_data'] = self._apply_bandpass_filter(processed['cleaned_data'])
        processed['normalized_data'] = self._normalize_signals(processed['filtered_data'])
        
        processed['features'] = self.extract_features(processed['normalized_data'])
        processed['quality_metrics'] = self._compute_quality_metrics(processed['cleaned_data'])
        
        return processed
    
    def _remove_artifacts(self, eeg_data: np.ndarray) -> np.ndarray:
        cleaned_data = eeg_data.copy()
        
        for channel in range(cleaned_data.shape[0]):
            channel_data = cleaned_data[channel, :]
            
            median = np.median(channel_data)
            mad = stats.median_abs_deviation(channel_data)
            
            threshold = 3 * mad
            outliers = np.abs(channel_data - median) > threshold
            
            if np.any(outliers):
                clean_signal = self._interpolate_outliers(channel_data, outliers)
                cleaned_data[channel, :] = clean_signal
            
            cleaned_data[channel, :] = self._remove_line_noise(cleaned_data[channel, :])
        
        return cleaned_data
    
    def _interpolate_outliers(self, signal_data: np.ndarray, outliers: np.ndarray) -> np.ndarray:
        clean_signal = signal_data.copy()
        indices = np.arange(len(signal_data))
        
        good_indices = indices[~outliers]
        bad_indices = indices[outliers]
        
        if len(good_indices) > 0:
            clean_signal[bad_indices] = np.interp(bad_indices, good_indices, signal_data[good_indices])
        
        return clean_signal
    
    def _remove_line_noise(self, signal_data: np.ndarray) -> np.ndarray:
        notch_freq = 50.0
        quality_factor = 30.0
        
        b, a = signal.iirnotch(notch_freq, quality_factor, self.sampling_rate)
        filtered_signal = signal.filtfilt(b, a, signal_data)
        
        return filtered_signal
    
    def _apply_bandpass_filter(self, eeg_data: np.ndarray, lowcut: float = 0.5, highcut: float = 45.0) -> np.ndarray:
        nyquist = 0.5 * self.sampling_rate
        low = lowcut / nyquist
        high = highcut / nyquist
        
        b, a = signal.butter(4, [low, high], btype='band')
        filtered_data = np.zeros_like(eeg_data)
        
        for channel in range(eeg_data.shape[0]):
            filtered_data[channel, :] = signal.filtfilt(b, a, eeg_data[channel, :])
        
        return filtered_data
    
    def _normalize_signals(self, eeg_data: np.ndarray) -> np.ndarray:
        normalized_data = np.zeros_like(eeg_data)
        
        for channel in range(eeg_data.shape[0]):
            channel_data = eeg_data[channel, :]
            mean_val = np.mean(channel_data)
            std_val = np.std(channel_data)
            
            if std_val > 0:
                normalized_data[channel, :] = (channel_data - mean_val) / std_val
            else:
                normalized_data[channel, :] = channel_data - mean_val
        
        return normalized_data
    
    def extract_features(self, eeg_data: np.ndarray) -> Dict[str, np.ndarray]:
        features = {}
        
        features['band_powers'] = self._compute_band_powers(eeg_data)
        features['wavelet_features'] = self._compute_wavelet_features(eeg_data)
        features['statistical_features'] = self._compute_statistical_features(eeg_data)
        features['connectivity_features'] = self._compute_connectivity_features(eeg_data)
        features['complexity_features'] = self._compute_complexity_features(eeg_data)
        
        return features
    
    def _compute_band_powers(self, eeg_data: np.ndarray) -> Dict[str, np.ndarray]:
        band_powers = {}
        
        for band_name, (low_freq, high_freq) in self.bands.items():
            band_power = np.zeros(eeg_data.shape[0])
            
            for channel in range(eeg_data.shape[0]):
                freqs, psd = signal.welch(eeg_data[channel, :], self.sampling_rate, nperseg=256)
                
                band_mask = (freqs >= low_freq) & (freqs <= high_freq)
                band_power[channel] = np.sum(psd[band_mask])
            
            band_powers[band_name] = band_power
        
        return band_powers
    
    def _compute_wavelet_features(self, eeg_data: np.ndarray, wavelet: str = 'db4') -> Dict[str, np.ndarray]:
        wavelet_features = {}
        
        for channel in range(eeg_data.shape[0]):
            channel_data = eeg_data[channel, :]
            
            coeffs = pywt.wavedec(channel_data, wavelet, level=4)
            
            for level, coeff in enumerate(coeffs):
                feature_name = f'wavelet_level_{level}'
                if feature_name not in wavelet_features:
                    wavelet_features[feature_name] = np.zeros(eeg_data.shape[0])
                
                wavelet_features[feature_name][channel] = np.std(coeff)
        
        return wavelet_features
    
    def _compute_statistical_features(self, eeg_data: np.ndarray) -> Dict[str, np.ndarray]:
        statistical_features = {}
        
        feature_names = ['mean', 'std', 'variance', 'skewness', 'kurtosis', 
                        'rms', 'line_length', 'zero_crossings']
        
        for name in feature_names:
            statistical_features[name] = np.zeros(eeg_data.shape[0])
        
        for channel in range(eeg_data.shape[0]):
            channel_data = eeg_data[channel, :]
            
            statistical_features['mean'][channel] = np.mean(channel_data)
            statistical_features['std'][channel] = np.std(channel_data)
            statistical_features['variance'][channel] = np.var(channel_data)
            statistical_features['skewness'][channel] = stats.skew(channel_data)
            statistical_features['kurtosis'][channel] = stats.kurtosis(channel_data)
            statistical_features['rms'][channel] = np.sqrt(np.mean(channel_data**2))
            statistical_features['line_length'][channel] = np.sum(np.abs(np.diff(channel_data)))
            statistical_features['zero_crossings'][channel] = len(np.where(np.diff(np.signbit(channel_data)))[0])
        
        return statistical_features
    
    def _compute_connectivity_features(self, eeg_data: np.ndarray) -> Dict[str, np.ndarray]:
        connectivity_features = {}
        
        num_channels = eeg_data.shape[0]
        
        plv_matrix = np.zeros((num_channels, num_channels))
        coherence_matrix = np.zeros((num_channels, num_channels))
        
        for i in range(num_channels):
            for j in range(i + 1, num_channels):
                signal1 = eeg_data[i, :]
                signal2 = eeg_data[j, :]
                
                plv = self._phase_locking_value(signal1, signal2)
                coherence = self._coherence(signal1, signal2)
                
                plv_matrix[i, j] = plv
                plv_matrix[j, i] = plv
                coherence_matrix[i, j] = coherence
                coherence_matrix[j, i] = coherence
        
        connectivity_features['plv_matrix'] = plv_matrix
        connectivity_features['coherence_matrix'] = coherence_matrix
        connectivity_features['global_synchronization'] = np.mean(plv_matrix)
        
        return connectivity_features
    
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
    
    def _compute_complexity_features(self, eeg_data: np.ndarray) -> Dict[str, np.ndarray]:
        complexity_features = {}
        
        for channel in range(eeg_data.shape[0]):
            channel_data = eeg_data[channel, :]
            
            sample_entropy = self._sample_entropy(channel_data)
            hurst_exponent = self._hurst_exponent(channel_data)
            fractal_dimension = self._fractal_dimension(channel_data)
            
            if 'sample_entropy' not in complexity_features:
                complexity_features['sample_entropy'] = np.zeros(eeg_data.shape[0])
            if 'hurst_exponent' not in complexity_features:
                complexity_features['hurst_exponent'] = np.zeros(eeg_data.shape[0])
            if 'fractal_dimension' not in complexity_features:
                complexity_features['fractal_dimension'] = np.zeros(eeg_data.shape[0])
            
            complexity_features['sample_entropy'][channel] = sample_entropy
            complexity_features['hurst_exponent'][channel] = hurst_exponent
            complexity_features['fractal_dimension'][channel] = fractal_dimension
        
        return complexity_features
    
    def _sample_entropy(self, signal_data: np.ndarray, m: int = 2, r: float = 0.2) -> float:
        N = len(signal_data)
        std_val = np.std(signal_data)
        
        if std_val == 0:
            return 0
        
        r_val = r * std_val
        
        def _maxdist(xi, xj):
            return max([abs(ua - va) for ua, va in zip(xi, xj)])
        
        def _phi(m):
            x = [[signal_data[j] for j in range(i, i + m)] for i in range(N - m + 1)]
            C = 0
            for i in range(len(x)):
                for j in range(len(x)):
                    if i != j and _maxdist(x[i], x[j]) <= r_val:
                        C += 1
            return C / (len(x) * (len(x) - 1))
        
        if N - m + 1 <= 1:
            return 0
        
        return -np.log(_phi(m + 1) / _phi(m)) if _phi(m) > 0 else 0
    
    def _hurst_exponent(self, signal_data: np.ndarray) -> float:
        N = len(signal_data)
        max_lag = min(N // 4, 100)
        
        lags = range(2, max_lag)
        tau = [np.std([signal_data[i:i+lag] for i in range(0, N - lag, lag)]) for lag in lags]
        
        if len(tau) < 2:
            return 0.5
        
        hurst = np.polyfit(np.log(lags), np.log(tau), 1)[0]
        
        return hurst
    
    def _fractal_dimension(self, signal_data: np.ndarray) -> float:
        N = len(signal_data)
        scales = np.logspace(1, np.log10(N // 4), 20)
        
        fluctuations = []
        for scale in scales:
            scale_int = int(scale)
            if scale_int < 2:
                continue
            
            segments = N // scale_int
            if segments < 2:
                continue
            
            rms_vals = []
            for v in range(segments):
                idx_start = v * scale_int
                idx_end = (v + 1) * scale_int
                segment = signal_data[idx_start:idx_end]
                
                if len(segment) > 1:
                    y_cumsum = np.cumsum(segment - np.mean(segment))
                    rms_vals.append(np.sqrt(np.mean(y_cumsum**2)))
            
            if rms_vals:
                fluctuations.append(np.mean(rms_vals))
            else:
                fluctuations.append(0)
        
        if len(fluctuations) < 2:
            return 1.0
        
        valid_scales = scales[:len(fluctuations)]
        valid_fluctuations = np.array(fluctuations)
        
        mask = (valid_fluctuations > 0) & (valid_scales > 0)
        if np.sum(mask) < 2:
            return 1.0
        
        hurst = np.polyfit(np.log(valid_scales[mask]), np.log(valid_fluctuations[mask]), 1)[0]
        fractal_dim = 2 - hurst
        
        return fractal_dim
    
    def _compute_quality_metrics(self, eeg_data: np.ndarray) -> Dict[str, float]:
        quality_metrics = {}
        
        all_channel_std = []
        all_channel_snr = []
        
        for channel in range(eeg_data.shape[0]):
            channel_data = eeg_data[channel, :]
            
            signal_power = np.mean(channel_data**2)
            noise_estimate = np.std(signal.detrend(channel_data))
            snr = 10 * np.log10(signal_power / (noise_estimate**2 + 1e-10))
            
            all_channel_std.append(np.std(channel_data))
            all_channel_snr.append(snr)
        
        quality_metrics['average_snr'] = np.mean(all_channel_snr)
        quality_metrics['std_variability'] = np.std(all_channel_std)
        quality_metrics['bad_channels'] = sum(1 for snr in all_channel_snr if snr < 10)
        quality_metrics['signal_stability'] = 1 - (quality_metrics['std_variability'] / np.mean(all_channel_std))
        
        return quality_metrics
    
    def detect_events(self, eeg_data: np.ndarray, event_type: str = 'spike') -> Dict[str, Any]:
        events = {}
        
        if event_type == 'spike':
            events = self._detect_spikes(eeg_data)
        elif event_type == 'seizure':
            events = self._detect_seizure_activity(eeg_data)
        elif event_type == 'artifact':
            events = self._detect_artifacts(eeg_data)
        
        return events
    
    def _detect_spikes(self, eeg_data: np.ndarray) -> Dict[str, Any]:
        spikes = {'locations': [], 'amplitudes': [], 'channels': []}
        
        threshold = 3.0
        
        for channel in range(eeg_data.shape[0]):
            channel_data = eeg_data[channel, :]
            z_scores = np.abs(stats.zscore(channel_data))
            
            spike_indices = np.where(z_scores > threshold)[0]
            
            for idx in spike_indices:
                if 10 < idx < len(channel_data) - 10:
                    spike_amplitude = np.max(np.abs(channel_data[idx-5:idx+5]))
                    
                    spikes['locations'].append(idx)
                    spikes['amplitudes'].append(spike_amplitude)
                    spikes['channels'].append(channel)
        
        return spikes
    
    def _detect_seizure_activity(self, eeg_data: np.ndarray) -> Dict[str, Any]:
        seizure_metrics = {}
        
        total_power = np.zeros(eeg_data.shape[0])
        high_freq_ratio = np.zeros(eeg_data.shape[0])
        
        for channel in range(eeg_data.shape[0]):
            freqs, psd = signal.welch(eeg_data[channel, :], self.sampling_rate, nperseg=256)
            
            total_power[channel] = np.sum(psd)
            
            high_freq_mask = (freqs >= 20) & (freqs <= 40)
            low_freq_mask = (freqs >= 1) & (freqs <= 20)
            
            high_freq_power = np.sum(psd[high_freq_mask])
            low_freq_power = np.sum(psd[low_freq_mask])
            
            high_freq_ratio[channel] = high_freq_power / (low_freq_power + 1e-10)
        
        seizure_metrics['total_power'] = total_power
        seizure_metrics['high_freq_ratio'] = high_freq_ratio
        seizure_metrics['seizure_likelihood'] = np.mean(high_freq_ratio > 0.3)
        
        return seizure_metrics
    
    def _detect_artifacts(self, eeg_data: np.ndarray) -> Dict[str, Any]:
        artifacts = {'eye_blinks': [], 'muscle_artifacts': [], 'channel_noise': []}
        
        for channel in range(eeg_data.shape[0]):
            channel_data = eeg_data[channel, :]
            
            diff_signal = np.diff(channel_data)
            large_jumps = np.where(np.abs(diff_signal) > 5 * np.std(diff_signal))[0]
            
            if len(large_jumps) > 10:
                artifacts['muscle_artifacts'].append(channel)
            
            low_freq_power = self._compute_band_power(channel_data, 0.5, 4)
            total_power = np.var(channel_data)
            
            if low_freq_power / total_power > 0.5:
                artifacts['eye_blinks'].append(channel)
        
        return artifacts
    
    def _compute_band_power(self, signal_data: np.ndarray, low_freq: float, high_freq: float) -> float:
        freqs, psd = signal.welch(signal_data, self.sampling_rate, nperseg=256)
        band_mask = (freqs >= low_freq) & (freqs <= high_freq)
        return np.sum(psd[band_mask])