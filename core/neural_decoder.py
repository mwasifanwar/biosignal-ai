# core/neural_decoder.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Any
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler

class EEGNet(nn.Module):
    def __init__(self, num_channels: int = 19, num_classes: int = 4, sampling_rate: int = 256):
        super(EEGNet, self).__init__()
        
        self.temporal_conv = nn.Conv2d(1, 16, (1, 64), padding=(0, 32), bias=False)
        self.temporal_bn = nn.BatchNorm2d(16)
        
        self.spatial_conv = nn.Conv2d(16, 32, (num_channels, 1), bias=False)
        self.spatial_bn = nn.BatchNorm2d(32)
        self.spatial_dropout = nn.Dropout(0.5)
        
        self.separable_conv = nn.Conv2d(32, 32, (1, 16), padding=(0, 8), groups=32, bias=False)
        self.separable_bn = nn.BatchNorm2d(32)
        self.separable_activation = nn.ELU()
        self.separable_dropout = nn.Dropout(0.5)
        
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(32, num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.temporal_conv(x)
        x = self.temporal_bn(x)
        
        x = self.spatial_conv(x)
        x = self.spatial_bn(x)
        x = self.spatial_dropout(x)
        
        x = self.separable_conv(x)
        x = self.separable_bn(x)
        x = self.separable_activation(x)
        x = self.separable_dropout(x)
        
        x = self.classifier(x)
        
        return x

class fMRINet(nn.Module):
    def __init__(self, input_shape: Tuple[int, int, int], num_classes: int = 3):
        super(fMRINet, self).__init__()
        
        self.conv3d_1 = nn.Conv3d(1, 32, kernel_size=3, padding=1)
        self.bn3d_1 = nn.BatchNorm3d(32)
        self.pool3d_1 = nn.MaxPool3d(2)
        
        self.conv3d_2 = nn.Conv3d(32, 64, kernel_size=3, padding=1)
        self.bn3d_2 = nn.BatchNorm3d(64)
        self.pool3d_2 = nn.MaxPool3d(2)
        
        self.conv3d_3 = nn.Conv3d(64, 128, kernel_size=3, padding=1)
        self.bn3d_3 = nn.BatchNorm3d(128)
        self.pool3d_3 = nn.AdaptiveAvgPool3d(1)
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn3d_1(self.conv3d_1(x)))
        x = self.pool3d_1(x)
        
        x = F.relu(self.bn3d_2(self.conv3d_2(x)))
        x = self.pool3d_2(x)
        
        x = F.relu(self.bn3d_3(self.conv3d_3(x)))
        x = self.pool3d_3(x)
        
        x = self.classifier(x)
        
        return x

class NeuralDecoder:
    def __init__(self, model_type: str = "eeg", device: str = "auto"):
        self.model_type = model_type
        self.device = torch.device("cuda" if torch.cuda.is_available() and device == "auto" else "cpu")
        
        if model_type == "eeg":
            self.model = EEGNet().to(self.device)
        elif model_type == "fmri":
            self.model = fMRINet((64, 64, 64)).to(self.device)
        else:
            raise ValueError("Unsupported model type")
        
        self.scaler = StandardScaler()
        self.traditional_models = {
            'random_forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'svm': SVC(kernel='rbf', probability=True, random_state=42)
        }
        self.is_fitted = False
    
    def decode_intent(self, neural_data: np.ndarray, model_type: str = "deep") -> Dict[str, Any]:
        results = {}
        
        if model_type == "deep":
            results = self._deep_learning_decode(neural_data)
        elif model_type == "traditional":
            results = self._traditional_ml_decode(neural_data)
        elif model_type == "ensemble":
            deep_results = self._deep_learning_decode(neural_data)
            traditional_results = self._traditional_ml_decode(neural_data)
            
            results = self._ensemble_predictions(deep_results, traditional_results)
        
        results['confidence'] = self._compute_confidence(results)
        results['interpretation'] = self._interpret_results(results)
        
        return results
    
    def _deep_learning_decode(self, neural_data: np.ndarray) -> Dict[str, Any]:
        self.model.eval()
        
        with torch.no_grad():
            if self.model_type == "eeg":
                input_tensor = torch.FloatTensor(neural_data).unsqueeze(0).unsqueeze(0).to(self.device)
            else:
                input_tensor = torch.FloatTensor(neural_data).unsqueeze(0).unsqueeze(0).to(self.device)
            
            outputs = self.model(input_tensor)
            probabilities = F.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
            
            intents = ['move_left', 'move_right', 'rest', 'grasp']
            
            return {
                'predicted_intent': intents[predicted.item()],
                'probabilities': {intents[i]: prob.item() for i, prob in enumerate(probabilities[0])},
                'confidence_score': confidence.item()
            }
    
    def _traditional_ml_decode(self, neural_data: np.ndarray) -> Dict[str, Any]:
        if not self.is_fitted:
            return {'predicted_intent': 'unknown', 'probabilities': {}, 'confidence_score': 0.0}
        
        features = self._extract_traditional_features(neural_data)
        features_scaled = self.scaler.transform(features.reshape(1, -1))
        
        ensemble_predictions = []
        ensemble_probabilities = []
        
        for name, model in self.traditional_models.items():
            prediction = model.predict(features_scaled)[0]
            probabilities = model.predict_proba(features_scaled)[0]
            
            ensemble_predictions.append(prediction)
            ensemble_probabilities.append(probabilities)
        
        final_prediction = max(set(ensemble_predictions), key=ensemble_predictions.count)
        avg_probabilities = np.mean(ensemble_probabilities, axis=0)
        
        intents = ['move_left', 'move_right', 'rest', 'grasp']
        
        return {
            'predicted_intent': intents[final_prediction],
            'probabilities': {intents[i]: prob for i, prob in enumerate(avg_probabilities)},
            'confidence_score': np.max(avg_probabilities)
        }
    
    def _extract_traditional_features(self, neural_data: np.ndarray) -> np.ndarray:
        features = []
        
        if self.model_type == "eeg":
            for channel in range(neural_data.shape[0]):
                channel_data = neural_data[channel, :]
                
                features.extend([
                    np.mean(channel_data),
                    np.std(channel_data),
                    np.var(channel_data),
                    np.median(channel_data),
                    stats.skew(channel_data),
                    stats.kurtosis(channel_data),
                    np.max(channel_data),
                    np.min(channel_data)
                ])
        else:
            flattened_data = neural_data.flatten()
            features.extend([
                np.mean(flattened_data),
                np.std(flattened_data),
                np.var(flattened_data),
                np.median(flattened_data),
                stats.skew(flattened_data),
                stats.kurtosis(flattened_data)
            ])
        
        return np.array(features)
    
    def _ensemble_predictions(self, deep_results: Dict[str, Any], traditional_results: Dict[str, Any]) -> Dict[str, Any]:
        deep_probs = list(deep_results['probabilities'].values())
        trad_probs = list(traditional_results['probabilities'].values())
        
        ensemble_probs = 0.6 * np.array(deep_probs) + 0.4 * np.array(trad_probs)
        
        intents = list(deep_results['probabilities'].keys())
        predicted_idx = np.argmax(ensemble_probs)
        
        return {
            'predicted_intent': intents[predicted_idx],
            'probabilities': {intents[i]: prob for i, prob in enumerate(ensemble_probs)},
            'confidence_score': ensemble_probs[predicted_idx],
            'method': 'ensemble'
        }
    
    def _compute_confidence(self, results: Dict[str, Any]) -> float:
        probabilities = list(results['probabilities'].values())
        
        if len(probabilities) < 2:
            return results.get('confidence_score', 0.0)
        
        sorted_probs = sorted(probabilities, reverse=True)
        confidence = sorted_probs[0] - sorted_probs[1]
        
        return max(confidence, 0.0)
    
    def _interpret_results(self, results: Dict[str, Any]) -> Dict[str, Any]:
        intent = results['predicted_intent']
        confidence = results['confidence_score']
        
        interpretation = {
            'intent_description': self._get_intent_description(intent),
            'confidence_level': self._classify_confidence(confidence),
            'recommended_action': self._get_recommended_action(intent, confidence),
            'reliability_warning': confidence < 0.7
        }
        
        return interpretation
    
    def _get_intent_description(self, intent: str) -> str:
        descriptions = {
            'move_left': 'Intent to move left hand or cursor',
            'move_right': 'Intent to move right hand or cursor', 
            'rest': 'Resting state or no movement intent',
            'grasp': 'Intent to grasp or hold object'
        }
        return descriptions.get(intent, 'Unknown intent')
    
    def _classify_confidence(self, confidence: float) -> str:
        if confidence >= 0.9:
            return 'Very High'
        elif confidence >= 0.7:
            return 'High'
        elif confidence >= 0.5:
            return 'Medium'
        else:
            return 'Low'
    
    def _get_recommended_action(self, intent: str, confidence: float) -> str:
        if confidence < 0.5:
            return 'Request user confirmation or repeat trial'
        
        actions = {
            'move_left': 'Activate left movement control',
            'move_right': 'Activate right movement control',
            'rest': 'Maintain current state',
            'grasp': 'Activate grasping mechanism'
        }
        return actions.get(intent, 'No specific action')
    
    def train_model(self, training_data: List[Tuple[np.ndarray, int]], 
                   validation_data: List[Tuple[np.ndarray, int]] = None,
                   epochs: int = 100, learning_rate: float = 0.001):
        
        self.model.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        criterion = nn.CrossEntropyLoss()
        
        for epoch in range(epochs):
            total_loss = 0
            for data, label in training_data:
                optimizer.zero_grad()
                
                if self.model_type == "eeg":
                    input_tensor = torch.FloatTensor(data).unsqueeze(0).unsqueeze(0).to(self.device)
                else:
                    input_tensor = torch.FloatTensor(data).unsqueeze(0).unsqueeze(0).to(self.device)
                
                label_tensor = torch.LongTensor([label]).to(self.device)
                
                output = self.model(input_tensor)
                loss = criterion(output, label_tensor)
                
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            if validation_data and epoch % 10 == 0:
                val_accuracy = self._evaluate_model(validation_data)
                print(f"Epoch {epoch}, Loss: {total_loss/len(training_data):.4f}, Val Accuracy: {val_accuracy:.4f}")
    
    def _evaluate_model(self, validation_data: List[Tuple[np.ndarray, int]]) -> float:
        self.model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, label in validation_data:
                if self.model_type == "eeg":
                    input_tensor = torch.FloatTensor(data).unsqueeze(0).unsqueeze(0).to(self.device)
                else:
                    input_tensor = torch.FloatTensor(data).unsqueeze(0).unsqueeze(0).to(self.device)
                
                output = self.model(input_tensor)
                predicted = torch.argmax(output, 1)
                
                total += 1
                correct += (predicted.item() == label)
        
        return correct / total
    
    def fit_traditional_models(self, training_data: List[Tuple[np.ndarray, int]]):
        features = []
        labels = []
        
        for data, label in training_data:
            features.append(self._extract_traditional_features(data))
            labels.append(label)
        
        features_array = np.array(features)
        labels_array = np.array(labels)
        
        self.scaler.fit(features_array)
        features_scaled = self.scaler.transform(features_array)
        
        for name, model in self.traditional_models.items():
            model.fit(features_scaled, labels_array)
        
        self.is_fitted = True
    
    def predict_motor_imagery(self, eeg_data: np.ndarray) -> Dict[str, Any]:
        features = self._extract_motor_imagery_features(eeg_data)
        
        left_hand_power = features['band_powers']['alpha'][self._get_motor_channels('left')].mean()
        right_hand_power = features['band_powers']['alpha'][self._get_motor_channels('right')].mean()
        
        laterality_index = (right_hand_power - left_hand_power) / (right_hand_power + left_hand_power + 1e-10)
        
        if laterality_index > 0.1:
            intent = 'move_left'
            confidence = min(abs(laterality_index), 1.0)
        elif laterality_index < -0.1:
            intent = 'move_right'
            confidence = min(abs(laterality_index), 1.0)
        else:
            intent = 'rest'
            confidence = 0.5
        
        return {
            'predicted_intent': intent,
            'confidence': confidence,
            'laterality_index': laterality_index,
            'method': 'motor_imagery'
        }
    
    def _extract_motor_imagery_features(self, eeg_data: np.ndarray) -> Dict[str, Any]:
        processor = EEGProcessor()
        processed = processor.preprocess_eeg(eeg_data)
        return processed['features']
    
    def _get_motor_channels(self, hemisphere: str) -> List[int]:
        if hemisphere == 'left':
            return [7, 8]  # C3, T7 channels
        else:
            return [9, 10]  # C4, T8 channels
    
    def analyze_cognitive_state(self, neural_data: np.ndarray) -> Dict[str, float]:
        if self.model_type == "eeg":
            return self._analyze_eeg_cognitive_state(neural_data)
        else:
            return self._analyze_fmri_cognitive_state(neural_data)
    
    def _analyze_eeg_cognitive_state(self, eeg_data: np.ndarray) -> Dict[str, float]:
        processor = EEGProcessor()
        processed = processor.preprocess_eeg(eeg_data)
        features = processed['features']
        
        cognitive_metrics = {}
        
        alpha_power = np.mean(features['band_powers']['alpha'])
        beta_power = np.mean(features['band_powers']['beta'])
        theta_power = np.mean(features['band_powers']['theta'])
        
        cognitive_metrics['attention_level'] = min(beta_power / (theta_power + 1e-10), 1.0)
        cognitive_metrics['relaxation_level'] = min(alpha_power / (beta_power + 1e-10), 1.0)
        cognitive_metrics['mental_workload'] = min((beta_power + theta_power) / (alpha_power + 1e-10), 1.0)
        
        sample_entropy = np.mean(features['complexity_features']['sample_entropy'])
        cognitive_metrics['cognitive_complexity'] = min(sample_entropy / 2.0, 1.0)
        
        return cognitive_metrics
    
    def _analyze_fmri_cognitive_state(self, fmri_data: np.ndarray) -> Dict[str, float]:
        analyzer = fMRIAnalyzer()
        networks = analyzer.extract_brain_networks(fmri_data)
        metrics = networks['network_metrics']
        
        cognitive_metrics = {}
        
        cognitive_metrics['network_efficiency'] = min(metrics.get('global_efficiency', 0) * 2, 1.0)
        cognitive_metrics['brain_connectivity'] = min(metrics.get('small_worldness', 0), 1.0)
        cognitive_metrics['functional_integration'] = 1.0 - min(metrics.get('modularity', 0), 1.0)
        
        dmn_connectivity = np.mean(networks['functional_connectivity'][:2, :2])
        cognitive_metrics['default_mode_activity'] = min(dmn_connectivity * 2, 1.0)
        
        return cognitive_metrics