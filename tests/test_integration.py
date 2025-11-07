# tests/test_integration.py
import unittest
import sys
import os
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.core.eeg_processor import EEGProcessor
from src.core.neural_decoder import NeuralDecoder
from src.core.bci_controller import BCIController

class TestIntegration(unittest.TestCase):
    def setUp(self):
        self.eeg_processor = EEGProcessor()
        self.neural_decoder = NeuralDecoder(model_type="eeg")
        self.bci_controller = BCIController(interface_type="eeg")
        
        self.sample_eeg = np.random.normal(0, 1, (19, 2560))
    
    def test_end_to_end_processing(self):
        processed_eeg = self.eeg_processor.preprocess_eeg(self.sample_eeg)
        intent_prediction = self.neural_decoder.decode_intent(processed_eeg['normalized_data'])
        
        self.assertIn('predicted_intent', intent_prediction)
        self.assertIn('confidence', intent_prediction)
        
        cognitive_analysis = self.neural_decoder.analyze_cognitive_state(self.sample_eeg)
        self.assertIsInstance(cognitive_analysis, dict)

if __name__ == '__main__':
    unittest.main()