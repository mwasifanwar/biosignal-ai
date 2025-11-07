# tests/test_neural_decoder.py
import unittest
import sys
import os
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.core.neural_decoder import NeuralDecoder

class TestNeuralDecoder(unittest.TestCase):
    def setUp(self):
        self.eeg_decoder = NeuralDecoder(model_type="eeg")
        self.fmri_decoder = NeuralDecoder(model_type="fmri")
        
        self.sample_eeg = np.random.normal(0, 1, (19, 256))
        self.sample_fmri = np.random.normal(0, 1, (64, 64, 64))
    
    def test_intent_decoding_structure(self):
        eeg_result = self.eeg_decoder.decode_intent(self.sample_eeg)
        fmri_result = self.fmri_decoder.decode_intent(self.sample_fmri)
        
        for result in [eeg_result, fmri_result]:
            self.assertIn('predicted_intent', result)
            self.assertIn('probabilities', result)
            self.assertIn('confidence', result)
            self.assertIn('interpretation', result)
    
    def test_cognitive_analysis(self):
        eeg_cognitive = self.eeg_decoder.analyze_cognitive_state(self.sample_eeg)
        fmri_cognitive = self.fmri_decoder.analyze_cognitive_state(self.sample_fmri)
        
        self.assertIsInstance(eeg_cognitive, dict)
        self.assertIsInstance(fmri_cognitive, dict)

if __name__ == '__main__':
    unittest.main()