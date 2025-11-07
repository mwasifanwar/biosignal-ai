# tests/test_eeg_processor.py
import unittest
import sys
import os
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.core.eeg_processor import EEGProcessor

class TestEEGProcessor(unittest.TestCase):
    def setUp(self):
        self.processor = EEGProcessor(sampling_rate=256)
        self.sample_eeg = np.random.normal(0, 1, (19, 2560))
    
    def test_preprocessing_structure(self):
        processed = self.processor.preprocess_eeg(self.sample_eeg)
        
        self.assertIn('original_data', processed)
        self.assertIn('cleaned_data', processed)
        self.assertIn('filtered_data', processed)
        self.assertIn('normalized_data', processed)
        self.assertIn('features', processed)
    
    def test_feature_extraction(self):
        processed = self.processor.preprocess_eeg(self.sample_eeg)
        features = processed['features']
        
        self.assertIn('band_powers', features)
        self.assertIn('statistical_features', features)
        self.assertIn('connectivity_features', features)
    
    def test_band_power_computation(self):
        band_powers = self.processor._compute_band_powers(self.sample_eeg)
        
        expected_bands = ['delta', 'theta', 'alpha', 'beta', 'gamma']
        for band in expected_bands:
            self.assertIn(band, band_powers)
            self.assertEqual(len(band_powers[band]), self.sample_eeg.shape[0])

if __name__ == '__main__':
    unittest.main()