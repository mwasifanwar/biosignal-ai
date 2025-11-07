# api/routes.py
from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from pydantic import BaseModel
from typing import Dict, List, Any, Optional
import sys
import os
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from src.core.eeg_processor import EEGProcessor
from src.core.fmri_analyzer import fMRIAnalyzer
from src.core.neural_decoder import NeuralDecoder
from src.core.bci_controller import BCIController
from src.utils.data_loader import NeuralDataLoader
from src.utils.visualization import NeuralVisualizer

api_router = APIRouter()

class EEGAnalysisRequest(BaseModel):
    sampling_rate: int = 256
    analysis_type: str = "full"

class fMRIAnalysisRequest(BaseModel):
    analysis_type: str = "networks"

class BCIControlRequest(BaseModel):
    command: str
    parameters: Optional[Dict[str, Any]] = None

eeg_processor = EEGProcessor()
fmri_analyzer = fMRIAnalyzer()
neural_decoder = NeuralDecoder()
bci_controller = BCIController()
data_loader = NeuralDataLoader()
visualizer = NeuralVisualizer()

@api_router.post("/analyze-eeg")
async def analyze_eeg(file: UploadFile = File(...), 
                     sampling_rate: int = Form(256),
                     analysis_type: str = Form("full")):
    try:
        contents = await file.read()
        
        eeg_data = np.frombuffer(contents, dtype=np.float32)
        
        num_channels = 19
        samples_per_channel = len(eeg_data) // num_channels
        eeg_data = eeg_data.reshape(num_channels, samples_per_channel)
        
        eeg_processor.sampling_rate = sampling_rate
        processed_data = eeg_processor.preprocess_eeg(eeg_data)
        
        if analysis_type == "full":
            events = eeg_processor.detect_events(processed_data['cleaned_data'])
            processed_data['events'] = events
        
        return {
            "processing_results": processed_data,
            "status": "success"
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@api_router.post("/analyze-fmri")
async def analyze_fmri(file: UploadFile = File(...), 
                      analysis_type: str = Form("networks")):
    try:
        contents = await file.read()
        
        fmri_data = np.frombuffer(contents, dtype=np.float32)
        
        dimensions = (64, 64, 64, 200)
        if fmri_data.size == np.prod(dimensions):
            fmri_data = fmri_data.reshape(dimensions)
        else:
            fmri_data = fmri_data.reshape(64, 64, 64)
        
        fmri_dict = {
            'data': fmri_data,
            'affine': np.eye(4),
            'header': {}
        }
        
        if analysis_type == "networks":
            results = fmri_analyzer.extract_brain_networks(fmri_dict)
        elif analysis_type == "task":
            task_paradigm = np.random.choice([0, 1], size=200, p=[0.7, 0.3])
            results = fmri_analyzer.analyze_task_fmri(fmri_dict, task_paradigm)
        else:
            results = fmri_analyzer.preprocess_fmri(fmri_dict)
        
        return {
            "analysis_results": results,
            "status": "success"
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@api_router.post("/decode-intent")
async def decode_intent(file: UploadFile = File(...), 
                       data_type: str = Form("eeg"),
                       model_type: str = Form("ensemble")):
    try:
        contents = await file.read()
        
        neural_data = np.frombuffer(contents, dtype=np.float32)
        
        if data_type == "eeg":
            neural_data = neural_data.reshape(19, -1)
            decoder = NeuralDecoder(model_type="eeg")
        else:
            neural_data = neural_data.reshape(64, 64, 64)
            decoder = NeuralDecoder(model_type="fmri")
        
        intent_results = decoder.decode_intent(neural_data, model_type=model_type)
        
        return {
            "intent_prediction": intent_results,
            "status": "success"
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@api_router.post("/bci-control")
async def bci_control(request: BCIControlRequest):
    try:
        if request.command == "start":
            success = bci_controller.start_interface()
            return {"status": "started" if success else "already_running"}
        
        elif request.command == "stop":
            success = bci_controller.stop_interface()
            return {"status": "stopped" if success else "not_running"}
        
        elif request.command == "calibrate":
            calibration_data = request.parameters.get('calibration_data', [])
            results = bci_controller.calibrate_system(calibration_data)
            return {"calibration_results": results}
        
        elif request.command == "status":
            status = bci_controller.get_system_status()
            return {"system_status": status}
        
        else:
            raise HTTPException(status_code=400, detail="Unknown command")
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@api_router.post("/predict-neurological")
async def predict_neurological(file: UploadFile = File(...),
                              data_type: str = Form("eeg")):
    try:
        contents = await file.read()
        
        neural_data = np.frombuffer(contents, dtype=np.float32)
        
        if data_type == "eeg":
            neural_data = neural_data.reshape(19, -1)
            predictions = bci_controller.predict_neurological_condition(neural_data)
        else:
            neural_data = neural_data.reshape(64, 64, 64)
            predictions = bci_controller.predict_neurological_condition(neural_data)
        
        return {
            "neurological_predictions": predictions,
            "status": "success"
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@api_router.post("/cognitive-analysis")
async def cognitive_analysis(file: UploadFile = File(...),
                            data_type: str = Form("eeg")):
    try:
        contents = await file.read()
        
        neural_data = np.frombuffer(contents, dtype=np.float32)
        
        if data_type == "eeg":
            neural_data = neural_data.reshape(19, -1)
            decoder = NeuralDecoder(model_type="eeg")
        else:
            neural_data = neural_data.reshape(64, 64, 64)
            decoder = NeuralDecoder(model_type="fmri")
        
        cognitive_state = decoder.analyze_cognitive_state(neural_data)
        
        return {
            "cognitive_analysis": cognitive_state,
            "status": "success"
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@api_router.get("/system-health")
async def system_health():
    return {
        "status": "healthy",
        "service": "BioSignal AI",
        "version": "1.0.0"
    }

@api_router.get("/model-info")
async def model_info():
    return {
        "supported_models": {
            "eeg": ["EEGNet", "Ensemble", "Motor Imagery"],
            "fmri": ["fMRINet", "Network Analysis", "Task Activation"],
            "hybrid": ["HybridNeuralNet"]
        },
        "capabilities": [
            "Intent Decoding",
            "Neurological Prediction", 
            "Cognitive State Analysis",
            "Real-time BCI Control"
        ]
    }