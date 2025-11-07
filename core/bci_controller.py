# core/bci_controller.py
import numpy as np
import time
import threading
from typing import Dict, List, Tuple, Any, Callable
from queue import Queue
import json

class BCIController:
    def __init__(self, interface_type: str = "eeg", sampling_rate: int = 256):
        self.interface_type = interface_type
        self.sampling_rate = sampling_rate
        self.is_running = False
        self.data_buffer = Queue()
        self.command_queue = Queue()
        self.decoder = None
        self.callbacks = {
            'intent_detected': [],
            'error_occurred': [],
            'state_changed': []
        }
        
        self.current_state = 'idle'
        self.confidence_threshold = 0.7
        self.smoothing_window = 5
        self.recent_predictions = []
        
        self.device_interface = self._initialize_device_interface()
    
    def _initialize_device_interface(self) -> Dict[str, Any]:
        if self.interface_type == "eeg":
            return {
                'type': 'eeg',
                'channels': 19,
                'supported_commands': ['move_left', 'move_right', 'rest', 'grasp'],
                'calibration_required': True
            }
        elif self.interface_type == "fmri":
            return {
                'type': 'fmri',
                'dimensions': (64, 64, 64),
                'supported_commands': ['move_left', 'move_right', 'rest'],
                'calibration_required': True
            }
        else:
            raise ValueError(f"Unsupported interface type: {self.interface_type}")
    
    def start_interface(self) -> bool:
        if self.is_running:
            return False
        
        self.is_running = True
        self.current_state = 'running'
        
        self.data_thread = threading.Thread(target=self._data_acquisition_loop)
        self.processing_thread = threading.Thread(target=self._processing_loop)
        self.control_thread = threading.Thread(target=self._control_loop)
        
        self.data_thread.daemon = True
        self.processing_thread.daemon = True
        self.control_thread.daemon = True
        
        self.data_thread.start()
        self.processing_thread.start()
        self.control_thread.start()
        
        self._trigger_callback('state_changed', {'state': 'running'})
        
        return True
    
    def stop_interface(self) -> bool:
        if not self.is_running:
            return False
        
        self.is_running = False
        self.current_state = 'idle'
        
        self._trigger_callback('state_changed', {'state': 'idle'})
        
        return True
    
    def _data_acquisition_loop(self):
        while self.is_running:
            try:
                if self.interface_type == "eeg":
                    data = self._simulate_eeg_data()
                else:
                    data = self._simulate_fmri_data()
                
                timestamp = time.time()
                self.data_buffer.put((timestamp, data))
                
                time.sleep(1.0 / self.sampling_rate)
                
            except Exception as e:
                self._trigger_callback('error_occurred', {'error': str(e), 'source': 'data_acquisition'})
                time.sleep(0.1)
    
    def _simulate_eeg_data(self) -> np.ndarray:
        num_channels = self.device_interface['channels']
        samples = 256
        
        noise = np.random.normal(0, 0.1, (num_channels, samples))
        
        if self.current_state == 'calibrating':
            signal_component = np.sin(2 * np.pi * 10 * np.arange(samples) / self.sampling_rate)
            signal_component = signal_component * 0.5
        else:
            signal_component = np.zeros(samples)
        
        simulated_data = noise + signal_component.reshape(1, -1)
        
        return simulated_data
    
    def _simulate_fmri_data(self) -> np.ndarray:
        dimensions = self.device_interface['dimensions']
        simulated_data = np.random.normal(0, 1, dimensions)
        
        if self.current_state == 'calibrating':
            activation_region = simulated_data[25:35, 25:35, 25:35]
            activation_region += np.random.normal(2, 0.5, activation_region.shape)
        
        return simulated_data
    
    def _processing_loop(self):
        while self.is_running:
            try:
                if self.data_buffer.empty():
                    time.sleep(0.01)
                    continue
                
                timestamp, raw_data = self.data_buffer.get()
                
                if self.decoder is None:
                    self.decoder = NeuralDecoder(model_type=self.interface_type)
                
                if self.interface_type == "eeg":
                    processed_data = self._process_eeg_data(raw_data)
                else:
                    processed_data = self._process_fmri_data(raw_data)
                
                prediction = self.decoder.decode_intent(processed_data, model_type="ensemble")
                
                self.recent_predictions.append(prediction)
                if len(self.recent_predictions) > self.smoothing_window:
                    self.recent_predictions.pop(0)
                
                smoothed_prediction = self._smooth_predictions()
                
                if smoothed_prediction['confidence'] >= self.confidence_threshold:
                    self.command_queue.put(smoothed_prediction)
                    self._trigger_callback('intent_detected', smoothed_prediction)
                
            except Exception as e:
                self._trigger_callback('error_occurred', {'error': str(e), 'source': 'data_processing'})
                time.sleep(0.1)
    
    def _process_eeg_data(self, raw_data: np.ndarray) -> np.ndarray:
        from .eeg_processor import EEGProcessor
        processor = EEGProcessor(sampling_rate=self.sampling_rate)
        processed = processor.preprocess_eeg(raw_data)
        return processed['normalized_data']
    
    def _process_fmri_data(self, raw_data: np.ndarray) -> np.ndarray:
        from .fmri_analyzer import fMRIAnalyzer
        analyzer = fMRIAnalyzer()
        fmri_data = {'data': raw_data, 'affine': np.eye(4), 'header': {}}
        processed = analyzer.preprocess_fmri(fmri_data)
        return processed['filtered_data']
    
    def _smooth_predictions(self) -> Dict[str, Any]:
        if not self.recent_predictions:
            return {'predicted_intent': 'rest', 'confidence': 0.0}
        
        intents = [pred['predicted_intent'] for pred in self.recent_predictions]
        most_common_intent = max(set(intents), key=intents.count)
        
        confidences = [pred['confidence_score'] for pred in self.recent_predictions 
                      if pred['predicted_intent'] == most_common_intent]
        
        avg_confidence = np.mean(confidences) if confidences else 0.0
        
        return {
            'predicted_intent': most_common_intent,
            'confidence': avg_confidence,
            'timestamp': time.time()
        }
    
    def _control_loop(self):
        while self.is_running:
            try:
                if self.command_queue.empty():
                    time.sleep(0.01)
                    continue
                
                command = self.command_queue.get()
                self._execute_command(command)
                
            except Exception as e:
                self._trigger_callback('error_occurred', {'error': str(e), 'source': 'control'})
                time.sleep(0.1)
    
    def _execute_command(self, command: Dict[str, Any]):
        intent = command['predicted_intent']
        confidence = command['confidence']
        
        action_map = {
            'move_left': self._execute_move_left,
            'move_right': self._execute_move_right,
            'grasp': self._execute_grasp,
            'rest': self._execute_rest
        }
        
        action_func = action_map.get(intent, self._execute_rest)
        action_func(confidence)
    
    def _execute_move_left(self, confidence: float):
        print(f"Executing MOVE LEFT with confidence {confidence:.3f}")
    
    def _execute_move_right(self, confidence: float):
        print(f"Executing MOVE RIGHT with confidence {confidence:.3f}")
    
    def _execute_grasp(self, confidence: float):
        print(f"Executing GRASP with confidence {confidence:.3f}")
    
    def _execute_rest(self, confidence: float):
        pass
    
    def calibrate_system(self, calibration_data: List[Tuple[np.ndarray, str]]) -> Dict[str, Any]:
        self.current_state = 'calibrating'
        self._trigger_callback('state_changed', {'state': 'calibrating'})
        
        try:
            label_map = {'move_left': 0, 'move_right': 1, 'rest': 2, 'grasp': 3}
            
            training_data = []
            for data, label in calibration_data:
                if label in label_map:
                    training_data.append((data, label_map[label]))
            
            if self.decoder is None:
                self.decoder = NeuralDecoder(model_type=self.interface_type)
            
            self.decoder.train_model(training_data, epochs=50)
            self.decoder.fit_traditional_models(training_data)
            
            calibration_results = {
                'status': 'success',
                'samples_used': len(training_data),
                'model_trained': True,
                'traditional_models_fitted': True
            }
            
            self.current_state = 'running'
            self._trigger_callback('state_changed', {'state': 'running'})
            
            return calibration_results
            
        except Exception as e:
            self.current_state = 'idle'
            self._trigger_callback('state_changed', {'state': 'idle'})
            self._trigger_callback('error_occurred', {'error': str(e), 'source': 'calibration'})
            
            return {
                'status': 'failed',
                'error': str(e)
            }
    
    def add_callback(self, event_type: str, callback: Callable):
        if event_type in self.callbacks:
            self.callbacks[event_type].append(callback)
    
    def _trigger_callback(self, event_type: str, data: Dict[str, Any]):
        if event_type in self.callbacks:
            for callback in self.callbacks[event_type]:
                try:
                    callback(data)
                except Exception as e:
                    print(f"Callback error: {e}")
    
    def get_system_status(self) -> Dict[str, Any]:
        return {
            'is_running': self.is_running,
            'current_state': self.current_state,
            'interface_type': self.interface_type,
            'data_buffer_size': self.data_buffer.qsize(),
            'command_queue_size': self.command_queue.qsize(),
            'confidence_threshold': self.confidence_threshold,
            'recent_predictions_count': len(self.recent_predictions)
        }
    
    def update_parameters(self, **kwargs):
        if 'confidence_threshold' in kwargs:
            self.confidence_threshold = max(0.1, min(kwargs['confidence_threshold'], 1.0))
        
        if 'smoothing_window' in kwargs:
            self.smoothing_window = max(1, kwargs['smoothing_window'])
    
    def predict_neurological_condition(self, neural_data: np.ndarray) -> Dict[str, Any]:
        if self.interface_type == "eeg":
            return self._predict_from_eeg(neural_data)
        else:
            return self._predict_from_fmri(neural_data)
    
    def _predict_from_eeg(self, eeg_data: np.ndarray) -> Dict[str, Any]:
        from .eeg_processor import EEGProcessor
        processor = EEGProcessor(sampling_rate=self.sampling_rate)
        processed = processor.preprocess_eeg(eeg_data)
        
        features = processed['features']
        
        conditions = {}
        
        alpha_power = np.mean(features['band_powers']['alpha'])
        theta_power = np.mean(features['band_powers']['theta'])
        delta_power = np.mean(features['band_powers']['delta'])
        
        conditions['epilepsy_risk'] = min(features['band_powers']['gamma'].mean() / 100, 1.0)
        conditions['sleep_disorder'] = min(delta_power / (alpha_power + 1e-10), 1.0)
        conditions['attention_deficit'] = min(theta_power / (beta_power + 1e-10), 1.0) if 'beta' in features['band_powers'] else 0.0
        
        return conditions
    
    def _predict_from_fmri(self, fmri_data: np.ndarray) -> Dict[str, Any]:
        from .fmri_analyzer import fMRIAnalyzer
        analyzer = fMRIAnalyzer()
        fmri_dict = {'data': fmri_data, 'affine': np.eye(4), 'header': {}}
        
        return analyzer.predict_neurological_conditions(fmri_dict)
    
    def export_session_data(self, file_path: str):
        session_data = {
            'system_parameters': {
                'interface_type': self.interface_type,
                'confidence_threshold': self.confidence_threshold,
                'smoothing_window': self.smoothing_window
            },
            'recent_predictions': self.recent_predictions,
            'timestamp': time.time()
        }
        
        with open(file_path, 'w') as f:
            json.dump(session_data, f, indent=2)
    
    def load_calibration(self, calibration_file: str) -> bool:
        try:
            with open(calibration_file, 'r') as f:
                calibration_data = json.load(f)
            
            return True
        except:
            return False