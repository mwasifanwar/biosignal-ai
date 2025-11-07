# models/traditional_models.py
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from typing import Dict, List, Any

class EnsembleClassifier:
    def __init__(self):
        self.models = {
            'random_forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'svm': SVC(kernel='rbf', probability=True, random_state=42),
            'gradient_boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
            'knn': KNeighborsClassifier(n_neighbors=5)
        }
        self.scaler = StandardScaler()
        self.is_fitted = False
    
    def fit(self, X: np.ndarray, y: np.ndarray):
        X_scaled = self.scaler.fit_transform(X)
        
        for name, model in self.models.items():
            model.fit(X_scaled, y)
        
        self.is_fitted = True
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Model not fitted yet")
        
        X_scaled = self.scaler.transform(X)
        
        predictions = []
        for name, model in self.models.items():
            pred = model.predict(X_scaled)
            predictions.append(pred)
        
        predictions = np.array(predictions)
        final_predictions = []
        
        for i in range(X.shape[0]):
            votes = predictions[:, i]
            final_predictions.append(np.bincount(votes).argmax())
        
        return np.array(final_predictions)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Model not fitted yet")
        
        X_scaled = self.scaler.transform(X)
        
        probabilities = []
        for name, model in self.models.items():
            if hasattr(model, 'predict_proba'):
                proba = model.predict_proba(X_scaled)
                probabilities.append(proba)
        
        if probabilities:
            avg_proba = np.mean(probabilities, axis=0)
            return avg_proba
        else:
            predictions = self.predict(X)
            proba = np.zeros((len(predictions), len(np.unique(predictions))))
            for i, pred in enumerate(predictions):
                proba[i, pred] = 1.0
            return proba

class FeatureExtractor:
    def __init__(self, feature_types: List[str] = None):
        if feature_types is None:
            feature_types = ['statistical', 'spectral', 'nonlinear']
        
        self.feature_types = feature_types
    
    def extract_features(self, signal: np.ndarray) -> np.ndarray:
        features = []
        
        if 'statistical' in self.feature_types:
            features.extend(self._extract_statistical_features(signal))
        
        if 'spectral' in self.feature_types:
            features.extend(self._extract_spectral_features(signal))
        
        if 'nonlinear' in self.feature_types:
            features.extend(self._extract_nonlinear_features(signal))
        
        return np.array(features)
    
    def _extract_statistical_features(self, signal: np.ndarray) -> List[float]:
        features = []
        
        features.append(np.mean(signal))
        features.append(np.std(signal))
        features.append(np.var(signal))
        features.append(np.median(signal))
        features.append(np.min(signal))
        features.append(np.max(signal))
        features.append(np.ptp(signal))
        
        from scipy import stats
        features.append(stats.skew(signal))
        features.append(stats.kurtosis(signal))
        
        features.append(np.mean(np.abs(signal)))
        features.append(np.sqrt(np.mean(signal**2)))
        
        return features
    
    def _extract_spectral_features(self, signal: np.ndarray) -> List[float]:
        features = []
        
        from scipy import signal as sp_signal
        freqs, psd = sp_signal.welch(signal, fs=256, nperseg=256)
        
        bands = {
            'delta': (0.5, 4),
            'theta': (4, 8),
            'alpha': (8, 13),
            'beta': (13, 30),
            'gamma': (30, 45)
        }
        
        for band_name, (low, high) in bands.items():
            band_mask = (freqs >= low) & (freqs <= high)
            band_power = np.sum(psd[band_mask])
            features.append(band_power)
        
        total_power = np.sum(psd[(freqs >= 0.5) & (freqs <= 45)])
        for band_name in bands:
            features.append(features[-5] / total_power)
        
        spectral_entropy = -np.sum(psd * np.log(psd + 1e-10))
        features.append(spectral_entropy)
        
        return features
    
    def _extract_nonlinear_features(self, signal: np.ndarray) -> List[float]:
        features = []
        
        features.append(self._sample_entropy(signal))
        features.append(self._hurst_exponent(signal))
        features.append(self._fractal_dimension(signal))
        
        return features
    
    def _sample_entropy(self, signal: np.ndarray, m: int = 2, r: float = 0.2) -> float:
        N = len(signal)
        
        if N <= m + 1:
            return 0
        
        def _maxdist(xi, xj):
            return max([abs(ua - va) for ua, va in zip(xi, xj)])
        
        def _phi(m):
            x = [[signal[j] for j in range(i, i + m)] for i in range(N - m + 1)]
            C = 0
            for i in range(len(x)):
                for j in range(len(x)):
                    if i != j and _maxdist(x[i], x[j]) <= r * np.std(signal):
                        C += 1
            return C / (len(x) * (len(x) - 1))
        
        return -np.log(_phi(m + 1) / _phi(m)) if _phi(m) > 0 else 0
    
    def _hurst_exponent(self, signal: np.ndarray) -> float:
        N = len(signal)
        max_lag = min(N // 4, 100)
        
        lags = range(2, max_lag)
        tau = [np.std([signal[i:i+lag] for i in range(0, N - lag, lag)]) for lag in lags]
        
        if len(tau) < 2:
            return 0.5
        
        hurst = np.polyfit(np.log(lags), np.log(tau), 1)[0]
        return hurst
    
    def _fractal_dimension(self, signal: np.ndarray) -> float:
        N = len(signal)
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
                segment = signal[idx_start:idx_end]
                
                if len(segment) > 1:
                    y_cumsum = np.cumsum(segment - np.mean(segment))
                    rms_vals.append(np.sqrt(np.mean(y_cumsum**2)))
            
            if rms_vals:
                fluctuations.append(np.mean(rms_vals))
        
        if len(fluctuations) < 2:
            return 1.0
        
        valid_scales = scales[:len(fluctuations)]
        valid_fluctuations = np.array(fluctuations)
        
        mask = (valid_fluctuations > 0) & (valid_scales > 0)
        if np.sum(mask) < 2:
            return 1.0
        
        hurst = np.polyfit(np.log(valid_scales[mask]), np.log(valid_fluctuations[mask]), 1)[0]
        return 2 - hurst