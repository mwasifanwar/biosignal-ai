# config/model_config.py
from typing import Dict, Any, List

class ModelConfig:
    EEG_MODELS = {
        "eegnet": {
            "name": "EEGNet",
            "input_shape": (1, 19, 256),
            "num_classes": 4,
            "sampling_rate": 256
        },
        "spatiotemporal": {
            "name": "SpatiotemporalNet",
            "input_shape": (19, 256),
            "num_classes": 4
        }
    }
    
    fMRI_MODELS = {
        "fmrinet": {
            "name": "fMRINet",
            "input_shape": (64, 64, 64),
            "num_classes": 3
        }
    }
    
    HYBRID_MODELS = {
        "hybridnet": {
            "name": "HybridNeuralNet",
            "eeg_input": (19, 256),
            "fmri_input": (64, 64, 64),
            "num_classes": 4
        }
    }
    
    TRAINING_CONFIG = {
        "eeg_training": {
            "batch_size": 32,
            "learning_rate": 0.001,
            "epochs": 100,
            "optimizer": "adam",
            "scheduler": "cosine"
        },
        "fmri_training": {
            "batch_size": 16,
            "learning_rate": 0.0005,
            "epochs": 50,
            "optimizer": "adam",
            "scheduler": "plateau"
        }
    }
    
    PROCESSING_PARAMS = {
        "eeg_processing": {
            "filter_bands": [(0.5, 4), (4, 8), (8, 13), (13, 30), (30, 45)],
            "artifact_removal": "auto",
            "normalization": "standard",
            "feature_extraction": ["band_powers", "connectivity", "complexity"]
        },
        "fmri_processing": {
            "smoothing_fwhm": 6.0,
            "temporal_filter": [0.01, 0.1],
            "detrending": True,
            "motion_correction": True
        }
    }
    
    BCI_PARAMS = {
        "intent_mapping": {
            "move_left": 0,
            "move_right": 1,
            "rest": 2,
            "grasp": 3
        },
        "confidence_thresholds": {
            "high": 0.8,
            "medium": 0.6,
            "low": 0.4
        },
        "update_rate": 10
    }
    
    @classmethod
    def get_eeg_model_config(cls, model_name: str) -> Dict[str, Any]:
        return cls.EEG_MODELS.get(model_name, {})
    
    @classmethod
    def get_fmri_model_config(cls, model_name: str) -> Dict[str, Any]:
        return cls.fMRI_MODELS.get(model_name, {})
    
    @classmethod
    def get_training_config(cls, data_type: str) -> Dict[str, Any]:
        return cls.TRAINING_CONFIG.get(f"{data_type}_training", {})
    
    @classmethod
    def get_processing_params(cls, data_type: str) -> Dict[str, Any]:
        return cls.PROCESSING_PARAMS.get(f"{data_type}_processing", {})