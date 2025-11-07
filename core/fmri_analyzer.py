# core/fmri_analyzer.py
import numpy as np
import nibabel as nib
from scipy import ndimage, stats
from typing import Dict, List, Tuple, Any
import sklearn.decomposition as decomposition
from sklearn import preprocessing
import scipy.signal as signal

class fMRIAnalyzer:
    def __init__(self):
        self.standard_atlas = None
        self.hemodynamic_response = self._create_hrf()
    
    def _create_hrf(self, tr: float = 2.0) -> np.ndarray:
        t = np.arange(0, 32, tr)
        hrf = stats.gamma.pdf(t, 6) - stats.gamma.pdf(t, 16) / 6.0
        return hrf / np.max(hrf)
    
    def load_fmri_data(self, file_path: str) -> Dict[str, Any]:
        try:
            img = nib.load(file_path)
            data = img.get_fdata()
            affine = img.affine
            header = img.header
            
            return {
                'data': data,
                'affine': affine,
                'header': header,
                'shape': data.shape,
                'voxel_size': header.get_zooms()[:3],
                'tr': header.get_zooms()[3] if len(data.shape) > 3 else 1.0
            }
        except Exception as e:
            raise ValueError(f"Failed to load fMRI data: {str(e)}")
    
    def preprocess_fmri(self, fmri_data: Dict[str, Any]) -> Dict[str, Any]:
        processed = {}
        
        data = fmri_data['data']
        
        processed['original_data'] = data.copy()
        processed['motion_corrected'] = self._motion_correction(data)
        processed['slice_time_corrected'] = self._slice_timing_correction(processed['motion_corrected'])
        processed['spatially_smoothed'] = self._spatial_smoothing(processed['slice_time_corrected'])
        processed['detrended_data'] = self._detrend_data(processed['spatially_smoothed'])
        processed['filtered_data'] = self._temporal_filtering(processed['detrended_data'])
        
        processed['quality_metrics'] = self._compute_fmri_quality(processed['filtered_data'])
        
        return processed
    
    def _motion_correction(self, data: np.ndarray) -> np.ndarray:
        if len(data.shape) != 4:
            return data
        
        corrected_data = np.zeros_like(data)
        reference_volume = data[..., 0]
        
        for t in range(data.shape[3]):
            volume = data[..., t]
            
            shift = self._calculate_motion_shift(volume, reference_volume)
            corrected_volume = ndimage.shift(volume, shift)
            corrected_data[..., t] = corrected_volume
        
        return corrected_data
    
    def _calculate_motion_shift(self, volume: np.ndarray, reference: np.ndarray) -> Tuple[float, ...]:
        try:
            correlation = signal.correlate(volume, reference, mode='same')
            max_idx = np.unravel_index(np.argmax(correlation), correlation.shape)
            center = np.array(volume.shape) // 2
            shift = center - np.array(max_idx)
            return tuple(shift)
        except:
            return (0, 0, 0)
    
    def _slice_timing_correction(self, data: np.ndarray) -> np.ndarray:
        if len(data.shape) != 4:
            return data
        
        num_slices = data.shape[2]
        corrected_data = np.zeros_like(data)
        
        for slice_idx in range(num_slices):
            slice_data = data[:, :, slice_idx, :]
            
            for t in range(1, data.shape[3]):
                alpha = (num_slices - slice_idx) / num_slices
                corrected_slice = alpha * slice_data[:, :, t] + (1 - alpha) * slice_data[:, :, t-1]
                corrected_data[:, :, slice_idx, t] = corrected_slice
            
            corrected_data[:, :, slice_idx, 0] = slice_data[:, :, 0]
        
        return corrected_data
    
    def _spatial_smoothing(self, data: np.ndarray, fwhm: float = 6.0) -> np.ndarray:
        sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
        
        if len(data.shape) == 4:
            smoothed_data = np.zeros_like(data)
            for t in range(data.shape[3]):
                volume = data[..., t]
                smoothed_volume = ndimage.gaussian_filter(volume, sigma=sigma)
                smoothed_data[..., t] = smoothed_volume
            return smoothed_data
        else:
            return ndimage.gaussian_filter(data, sigma=sigma)
    
    def _detrend_data(self, data: np.ndarray) -> np.ndarray:
        if len(data.shape) != 4:
            return data
        
        detrended_data = np.zeros_like(data)
        
        for x in range(data.shape[0]):
            for y in range(data.shape[1]):
                for z in range(data.shape[2]):
                    time_series = data[x, y, z, :]
                    if np.any(time_series != 0):
                        detrended_series = signal.detrend(time_series)
                        detrended_data[x, y, z, :] = detrended_series
        
        return detrended_data
    
    def _temporal_filtering(self, data: np.ndarray, low_freq: float = 0.01, high_freq: float = 0.1) -> np.ndarray:
        if len(data.shape) != 4:
            return data
        
        filtered_data = np.zeros_like(data)
        tr = 2.0
        
        nyquist = 1.0 / (2 * tr)
        low_normalized = low_freq / nyquist
        high_normalized = high_freq / nyquist
        
        b, a = signal.butter(2, [low_normalized, high_normalized], btype='band')
        
        for x in range(data.shape[0]):
            for y in range(data.shape[1]):
                for z in range(data.shape[2]):
                    time_series = data[x, y, z, :]
                    if np.any(time_series != 0):
                        filtered_series = signal.filtfilt(b, a, time_series)
                        filtered_data[x, y, z, :] = filtered_series
        
        return filtered_data
    
    def _compute_fmri_quality(self, data: np.ndarray) -> Dict[str, float]:
        quality_metrics = {}
        
        if len(data.shape) != 4:
            return quality_metrics
        
        mean_signal = np.mean(data, axis=(0, 1, 2))
        quality_metrics['mean_signal_intensity'] = np.mean(mean_signal)
        quality_metrics['signal_variability'] = np.std(mean_signal)
        
        temporal_snr = np.mean(data, axis=3) / (np.std(data, axis=3) + 1e-10)
        quality_metrics['average_tSNR'] = np.mean(temporal_snr)
        
        quality_metrics['data_quality'] = min(quality_metrics['average_tSNR'] / 50, 1.0)
        
        return quality_metrics
    
    def extract_brain_networks(self, fmri_data: Dict[str, Any]) -> Dict[str, Any]:
        processed_data = self.preprocess_fmri(fmri_data)
        data = processed_data['filtered_data']
        
        networks = {}
        
        networks['time_series'] = self._extract_time_series(data)
        networks['functional_connectivity'] = self._compute_functional_connectivity(networks['time_series'])
        networks['network_metrics'] = self._compute_network_metrics(networks['functional_connectivity'])
        networks['ica_components'] = self._perform_ica(data)
        
        return networks
    
    def _extract_time_series(self, data: np.ndarray) -> Dict[str, np.ndarray]:
        time_series = {}
        
        roi_coords = {
            'prefrontal': (40, 50, 30),
            'motor': (30, 20, 50),
            'visual': (25, 70, 25),
            'default_mode': (45, 60, 35)
        }
        
        for roi_name, coords in roi_coords.items():
            x, y, z = coords
            if (x < data.shape[0] and y < data.shape[1] and z < data.shape[2]):
                roi_series = data[x-5:x+5, y-5:y+5, z-5:z+5, :]
                time_series[roi_name] = np.mean(roi_series, axis=(0, 1, 2))
        
        return time_series
    
    def _compute_functional_connectivity(self, time_series: Dict[str, np.ndarray]) -> np.ndarray:
        roi_names = list(time_series.keys())
        n_rois = len(roi_names)
        
        connectivity_matrix = np.zeros((n_rois, n_rois))
        
        for i, roi1 in enumerate(roi_names):
            for j, roi2 in enumerate(roi_names):
                series1 = time_series[roi1]
                series2 = time_series[roi2]
                
                if len(series1) == len(series2):
                    correlation = np.corrcoef(series1, series2)[0, 1]
                    connectivity_matrix[i, j] = correlation if not np.isnan(correlation) else 0
        
        return connectivity_matrix
    
    def _compute_network_metrics(self, connectivity_matrix: np.ndarray) -> Dict[str, float]:
        metrics = {}
        
        metrics['global_efficiency'] = self._compute_global_efficiency(connectivity_matrix)
        metrics['modularity'] = self._compute_modularity(connectivity_matrix)
        metrics['small_worldness'] = self._compute_small_worldness(connectivity_matrix)
        
        return metrics
    
    def _compute_global_efficiency(self, matrix: np.ndarray) -> float:
        n = matrix.shape[0]
        if n <= 1:
            return 0
        
        binary_matrix = (matrix > 0.2).astype(float)
        distances = 1.0 / (binary_matrix + np.eye(n))
        
        efficiency = 0
        for i in range(n):
            for j in range(n):
                if i != j:
                    efficiency += distances[i, j]
        
        return efficiency / (n * (n - 1))
    
    def _compute_modularity(self, matrix: np.ndarray) -> float:
        threshold = np.percentile(matrix, 70)
        binary_matrix = (matrix > threshold).astype(float)
        
        n = binary_matrix.shape[0]
        if n <= 1:
            return 0
        
        total_edges = np.sum(binary_matrix)
        if total_edges == 0:
            return 0
        
        degrees = np.sum(binary_matrix, axis=1)
        
        modularity = 0
        for i in range(n):
            for j in range(n):
                expected = degrees[i] * degrees[j] / (2 * total_edges)
                modularity += (binary_matrix[i, j] - expected)
        
        return modularity / (2 * total_edges)
    
    def _compute_small_worldness(self, matrix: np.ndarray) -> float:
        threshold = np.percentile(matrix, 70)
        binary_matrix = (matrix > threshold).astype(float)
        
        n = binary_matrix.shape[0]
        if n <= 2:
            return 1.0
        
        clustering_coeff = self._compute_clustering_coefficient(binary_matrix)
        characteristic_path = self._compute_characteristic_path_length(binary_matrix)
        
        random_clustering = 0.5
        random_path = np.log(n) / np.log(np.mean(np.sum(binary_matrix, axis=1)))
        
        if random_path == 0 or random_clustering == 0:
            return 1.0
        
        small_worldness = (clustering_coeff / random_clustering) / (characteristic_path / random_path)
        
        return small_worldness
    
    def _compute_clustering_coefficient(self, matrix: np.ndarray) -> float:
        n = matrix.shape[0]
        coefficients = []
        
        for i in range(n):
            neighbors = np.where(matrix[i, :] > 0)[0]
            k = len(neighbors)
            
            if k < 2:
                coefficients.append(0)
                continue
            
            triangles = 0
            for j in neighbors:
                for k in neighbors:
                    if j != k and matrix[j, k] > 0:
                        triangles += 1
            
            max_triangles = k * (k - 1)
            coefficients.append(triangles / max_triangles if max_triangles > 0 else 0)
        
        return np.mean(coefficients)
    
    def _compute_characteristic_path_length(self, matrix: np.ndarray) -> float:
        n = matrix.shape[0]
        distances = np.zeros((n, n))
        
        distances[matrix > 0] = 1
        np.fill_diagonal(distances, 0)
        
        for k in range(n):
            for i in range(n):
                for j in range(n):
                    if distances[i, k] + distances[k, j] < distances[i, j]:
                        distances[i, j] = distances[i, k] + distances[k, j]
        
        path_lengths = []
        for i in range(n):
            for j in range(n):
                if i != j and distances[i, j] > 0:
                    path_lengths.append(distances[i, j])
        
        return np.mean(path_lengths) if path_lengths else 0
    
    def _perform_ica(self, data: np.ndarray, n_components: int = 20) -> Dict[str, Any]:
        if len(data.shape) != 4:
            return {}
        
        x, y, z, t = data.shape
        reshaped_data = data.reshape(-1, t)
        
        ica = decomposition.FastICA(n_components=n_components, random_state=42)
        components = ica.fit_transform(reshaped_data.T)
        
        spatial_maps = components.T.reshape(n_components, x, y, z)
        time_courses = ica.components_
        
        return {
            'spatial_maps': spatial_maps,
            'time_courses': time_courses,
            'mixing_matrix': ica.mixing_
        }
    
    def analyze_task_fmri(self, fmri_data: Dict[str, Any], task_paradigm: np.ndarray) -> Dict[str, Any]:
        processed_data = self.preprocess_fmri(fmri_data)
        data = processed_data['filtered_data']
        
        analysis = {}
        
        analysis['activation_maps'] = self._compute_activation_maps(data, task_paradigm)
        analysis['contrast_analysis'] = self._compute_contrasts(analysis['activation_maps'])
        analysis['statistical_maps'] = self._compute_statistical_maps(data, task_paradigm)
        
        return analysis
    
    def _compute_activation_maps(self, data: np.ndarray, task_paradigm: np.ndarray) -> Dict[str, np.ndarray]:
        activation_maps = {}
        
        convolved_paradigm = signal.convolve(task_paradigm, self.hemodynamic_response, mode='same')
        
        x, y, z, t = data.shape
        
        for condition in ['task', 'rest']:
            if condition == 'task':
                condition_mask = convolved_paradigm > 0.5
            else:
                condition_mask = convolved_paradigm <= 0.5
            
            activation_map = np.zeros((x, y, z))
            
            for i in range(x):
                for j in range(y):
                    for k in range(z):
                        voxel_series = data[i, j, k, :]
                        
                        task_activity = np.mean(voxel_series[condition_mask])
                        rest_activity = np.mean(voxel_series[~condition_mask])
                        
                        activation_map[i, j, k] = task_activity - rest_activity
            
            activation_maps[condition] = activation_map
        
        return activation_maps
    
    def _compute_contrasts(self, activation_maps: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        contrasts = {}
        
        task_map = activation_maps.get('task', np.zeros_like(next(iter(activation_maps.values()))))
        rest_map = activation_maps.get('rest', np.zeros_like(task_map))
        
        contrasts['task_vs_rest'] = task_map - rest_map
        contrasts['z_scored'] = (contrasts['task_vs_rest'] - np.mean(contrasts['task_vs_rest'])) / np.std(contrasts['task_vs_rest'])
        
        return contrasts
    
    def _compute_statistical_maps(self, data: np.ndarray, task_paradigm: np.ndarray) -> Dict[str, np.ndarray]:
        statistical_maps = {}
        
        convolved_paradigm = signal.convolve(task_paradigm, self.hemodynamic_response, mode='same')
        
        x, y, z, t = data.shape
        
        t_map = np.zeros((x, y, z))
        p_map = np.zeros((x, y, z))
        
        for i in range(x):
            for j in range(y):
                for k in range(z):
                    voxel_series = data[i, j, k, :]
                    
                    if np.any(voxel_series != 0):
                        task_mask = convolved_paradigm > 0.5
                        rest_mask = ~task_mask
                        
                        task_data = voxel_series[task_mask]
                        rest_data = voxel_series[rest_mask]
                        
                        if len(task_data) > 1 and len(rest_data) > 1:
                            t_stat, p_value = stats.ttest_ind(task_data, rest_data)
                            t_map[i, j, k] = t_stat
                            p_map[i, j, k] = p_value
        
        statistical_maps['t_map'] = t_map
        statistical_maps['p_map'] = p_map
        statistical_maps['fdr_corrected'] = self._fdr_correction(p_map)
        
        return statistical_maps
    
    def _fdr_correction(self, p_values: np.ndarray, alpha: float = 0.05) -> np.ndarray:
        flat_p = p_values.flatten()
        flat_p = flat_p[~np.isnan(flat_p)]
        
        if len(flat_p) == 0:
            return np.zeros_like(p_values)
        
        sorted_p = np.sort(flat_p)
        n = len(sorted_p)
        
        critical_values = (np.arange(1, n+1) / n) * alpha
        significant = sorted_p <= critical_values
        
        if np.any(significant):
            threshold = np.max(sorted_p[significant])
        else:
            threshold = 0
        
        corrected_map = (p_values <= threshold).astype(float)
        
        return corrected_map
    
    def predict_neurological_conditions(self, fmri_data: Dict[str, Any]) -> Dict[str, float]:
        networks = self.extract_brain_networks(fmri_data)
        network_metrics = networks['network_metrics']
        
        predictions = {}
        
        predictions['alzheimers_risk'] = self._predict_alzheimers(network_metrics)
        predictions['depression_likelihood'] = self._predict_depression(network_metrics)
        predictions['cognitive_impairment'] = self._predict_cognitive_impairment(network_metrics)
        
        return predictions
    
    def _predict_alzheimers(self, metrics: Dict[str, float]) -> float:
        risk_score = 0
        
        if metrics.get('global_efficiency', 0) < 0.3:
            risk_score += 0.4
        
        if metrics.get('modularity', 0) < 0.2:
            risk_score += 0.3
        
        if metrics.get('small_worldness', 0) < 0.8:
            risk_score += 0.3
        
        return min(risk_score, 1.0)
    
    def _predict_depression(self, metrics: Dict[str, float]) -> float:
        likelihood = 0
        
        if metrics.get('global_efficiency', 0) < 0.4:
            likelihood += 0.5
        
        if metrics.get('modularity', 0) > 0.6:
            likelihood += 0.3
        
        return min(likelihood, 1.0)
    
    def _predict_cognitive_impairment(self, metrics: Dict[str, float]) -> float:
        impairment_score = 0
        
        if metrics.get('global_efficiency', 0) < 0.35:
            impairment_score += 0.6
        
        if metrics.get('small_worldness', 0) < 0.7:
            impairment_score += 0.4
        
        return min(impairment_score, 1.0)