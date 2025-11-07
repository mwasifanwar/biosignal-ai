# config/settings.py
import os
from typing import Dict, Any, List

class Settings:
    def __init__(self):
        self.API_HOST = os.getenv("BIOSIGNAL_AI_HOST", "0.0.0.0")
        self.API_PORT = int(os.getenv("BIOSIGNAL_AI_PORT", "8000"))
        self.DEBUG = os.getenv("BIOSIGNAL_AI_DEBUG", "False").lower() == "true"
        
        self.DATA_DIR = os.getenv("DATA_DIR", "./data")
        self.MODEL_DIR = os.getenv("MODEL_DIR", "./models")
        self.CACHE_DIR = os.getenv("CACHE_DIR", "./cache")
        
        self.EEG_SAMPLING_RATE = int(os.getenv("EEG_SAMPLING_RATE", "256"))
        self.fMRI_TR = float(os.getenv("FMRI_TR", "2.0"))
        
        self.MAX_FILE_SIZE = int(os.getenv("MAX_FILE_SIZE", "104857600"))
        
        self.BCI_CONFIDENCE_THRESHOLD = float(os.getenv("BCI_CONFIDENCE_THRESHOLD", "0.7"))
        self.BCI_SMOOTHING_WINDOW = int(os.getenv("BCI_SMOOTHING_WINDOW", "5"))
        
        self.NEURO_PREDICTION_THRESHOLDS = {
            'high_risk': 0.7,
            'medium_risk': 0.5,
            'low_risk': 0.3
        }
        
        self.SUPPORTED_DATA_TYPES = ["eeg", "fmri", "meg", "ieeg"]
        
        self.REALTIME_PROCESSING = os.getenv("REALTIME_PROCESSING", "True").lower() == "true"
        self.ENABLE_GPU = os.getenv("ENABLE_GPU", "True").lower() == "true"
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'API_HOST': self.API_HOST,
            'API_PORT': self.API_PORT,
            'DEBUG': self.DEBUG,
            'DATA_DIR': self.DATA_DIR,
            'MODEL_DIR': self.MODEL_DIR,
            'CACHE_DIR': self.CACHE_DIR,
            'EEG_SAMPLING_RATE': self.EEG_SAMPLING_RATE,
            'FMRI_TR': self.fMRI_TR,
            'MAX_FILE_SIZE': self.MAX_FILE_SIZE,
            'BCI_CONFIDENCE_THRESHOLD': self.BCI_CONFIDENCE_THRESHOLD,
            'BCI_SMOOTHING_WINDOW': self.BCI_SMOOTHING_WINDOW,
            'NEURO_PREDICTION_THRESHOLDS': self.NEURO_PREDICTION_THRESHOLDS,
            'SUPPORTED_DATA_TYPES': self.SUPPORTED_DATA_TYPES,
            'REALTIME_PROCESSING': self.REALTIME_PROCESSING,
            'ENABLE_GPU': self.ENABLE_GPU
        }