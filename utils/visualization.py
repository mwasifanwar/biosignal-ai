# utils/visualization.py
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, List, Any

class NeuralVisualizer:
    def __init__(self):
        self.color_palette = plt.cm.Set3
        self.eeg_channel_positions = self._get_eeg_channel_positions()
    
    def _get_eeg_channel_positions(self) -> Dict[str, Tuple[float, float]]:
        positions = {
            'Fp1': (-0.3, 0.8), 'Fp2': (0.3, 0.8),
            'F7': (-0.7, 0.5), 'F3': (-0.3, 0.5), 'Fz': (0.0, 0.5), 'F4': (0.3, 0.5), 'F8': (0.7, 0.5),
            'T7': (-0.7, 0.2), 'C3': (-0.3, 0.2), 'Cz': (0.0, 0.2), 'C4': (0.3, 0.2), 'T8': (0.7, 0.2),
            'P7': (-0.7, -0.1), 'P3': (-0.3, -0.1), 'Pz': (0.0, -0.1), 'P4': (0.3, -0.1), 'P8': (0.7, -0.1),
            'O1': (-0.3, -0.4), 'O2': (0.3, -0.4)
        }
        return positions
    
    def plot_eeg_signals(self, eeg_data: np.ndarray, channels: List[str] = None, 
                        time_axis: np.ndarray = None, title: str = "EEG Signals") -> plt.Figure:
        if channels is None:
            channels = list(self.eeg_channel_positions.keys())[:eeg_data.shape[0]]
        
        if time_axis is None:
            time_axis = np.arange(eeg_data.shape[1]) / 256
        
        fig, axes = plt.subplots(len(channels), 1, figsize=(12, 2 * len(channels)))
        if len(channels) == 1:
            axes = [axes]
        
        fig.suptitle(title, fontsize=16, fontweight='bold')
        
        for i, channel in enumerate(channels):
            axes[i].plot(time_axis, eeg_data[i], linewidth=1, color='blue', alpha=0.8)
            axes[i].set_ylabel(channel, rotation=0, ha='right')
            axes[i].grid(True, alpha=0.3)
            axes[i].set_xlim(time_axis[0], time_axis[-1])
        
        axes[-1].set_xlabel('Time (s)')
        plt.tight_layout()
        
        return fig
    
    def plot_topographic_map(self, values: np.ndarray, channels: List[str] = None,
                           title: str = "Topographic Map") -> plt.Figure:
        if channels is None:
            channels = list(self.eeg_channel_positions.keys())[:len(values)]
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        x_pos = [self.eeg_channel_positions[ch][0] for ch in channels]
        y_pos = [self.eeg_channel_positions[ch][1] for ch in channels]
        
        scatter = ax.scatter(x_pos, y_pos, c=values, s=200, cmap='viridis', 
                           edgecolors='black', linewidth=1)
        
        for i, channel in enumerate(channels):
            ax.annotate(channel, (x_pos[i], y_pos[i]), xytext=(5, 5), 
                       textcoords='offset points', fontsize=10)
        
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_aspect('equal')
        ax.axis('off')
        
        plt.colorbar(scatter, ax=ax, label='Amplitude / Power')
        ax.set_title(title, fontsize=16, fontweight='bold')
        
        return fig
    
    def plot_spectral_analysis(self, frequencies: np.ndarray, power_spectrum: np.ndarray,
                             channels: List[str] = None, title: str = "Power Spectrum") -> plt.Figure:
        if channels is None:
            channels = [f'Channel {i}' for i in range(power_spectrum.shape[0])]
        
        fig, axes = plt.subplots(len(channels), 1, figsize=(12, 3 * len(channels)))
        if len(channels) == 1:
            axes = [axes]
        
        fig.suptitle(title, fontsize=16, fontweight='bold')
        
        for i, channel in enumerate(channels):
            axes[i].semilogy(frequencies, power_spectrum[i], linewidth=2, alpha=0.8)
            axes[i].set_ylabel('Power', fontsize=10)
            axes[i].set_title(channel, fontsize=12)
            axes[i].grid(True, alpha=0.3)
            axes[i].set_xlim(frequencies[0], frequencies[-1])
        
        axes[-1].set_xlabel('Frequency (Hz)')
        plt.tight_layout()
        
        return fig
    
    def plot_connectivity_matrix(self, connectivity_matrix: np.ndarray,
                               channel_names: List[str] = None,
                               title: str = "Functional Connectivity") -> plt.Figure:
        fig, ax = plt.subplots(figsize=(10, 8))
        
        im = ax.imshow(connectivity_matrix, cmap='viridis', aspect='auto')
        
        if channel_names:
            ax.set_xticks(range(len(channel_names)))
            ax.set_yticks(range(len(channel_names)))
            ax.set_xticklabels(channel_names, rotation=45, ha='right')
            ax.set_yticklabels(channel_names)
        
        ax.set_title(title, fontsize=16, fontweight='bold')
        plt.colorbar(im, ax=ax, label='Connectivity Strength')
        
        for i in range(connectivity_matrix.shape[0]):
            for j in range(connectivity_matrix.shape[1]):
                text = ax.text(j, i, f'{connectivity_matrix[i, j]:.2f}',
                             ha="center", va="center", color="w", fontsize=8)
        
        return fig
    
    def plot_bci_performance(self, predictions: List[Dict[str, Any]], 
                           true_labels: List[int] = None,
                           title: str = "BCI Performance") -> plt.Figure:
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(title, fontsize=16, fontweight='bold')
        
        timestamps = [pred.get('timestamp', i) for i, pred in enumerate(predictions)]
        confidences = [pred.get('confidence', 0) for pred in predictions]
        intents = [pred.get('predicted_intent', 'rest') for pred in predictions]
        
        intent_map = {'move_left': 0, 'move_right': 1, 'rest': 2, 'grasp': 3}
        intent_codes = [intent_map.get(intent, 2) for intent in intents]
        
        axes[0, 0].plot(timestamps, confidences, 'b-', alpha=0.7, linewidth=2)
        axes[0, 0].axhline(y=0.7, color='r', linestyle='--', alpha=0.5, label='Confidence Threshold')
        axes[0, 0].set_ylabel('Confidence')
        axes[0, 0].set_title('Prediction Confidence Over Time')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        axes[0, 1].scatter(timestamps, intent_codes, c=confidences, cmap='viridis', 
                          s=50, alpha=0.7)
        axes[0, 1].set_yticks([0, 1, 2, 3])
        axes[0, 1].set_yticklabels(['Left', 'Right', 'Rest', 'Grasp'])
        axes[0, 1].set_ylabel('Predicted Intent')
        axes[0, 1].set_title('Intent Predictions')
        axes[0, 1].grid(True, alpha=0.3)
        
        intent_counts = {intent: intents.count(intent) for intent in set(intents)}
        axes[1, 0].bar(intent_counts.keys(), intent_counts.values(), color='skyblue', alpha=0.7)
        axes[1, 0].set_title('Intent Distribution')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        if true_labels is not None and len(true_labels) == len(predictions):
            correct = [1 if intent_map.get(intent, 2) == true_label else 0 
                      for intent, true_label in zip(intents, true_labels)]
            accuracy = np.mean(correct)
            
            axes[1, 1].text(0.5, 0.5, f'Accuracy: {accuracy:.3f}', 
                           ha='center', va='center', fontsize=20, 
                           bbox=dict(boxstyle="round", facecolor="wheat"))
            axes[1, 1].set_title('Performance Summary')
            axes[1, 1].axis('off')
        
        plt.tight_layout()
        return fig
    
    def create_interactive_brain_plot(self, activation_map: np.ndarray,
                                    title: str = "Brain Activation") -> go.Figure:
        x, y, z = np.mgrid[-1:1:32j, -1:1:32j, -1:1:32j]
        
        fig = go.Figure(data=go.Volume(
            x=x.flatten(),
            y=y.flatten(),
            z=z.flatten(),
            value=activation_map.flatten(),
            isomin=0.1,
            isomax=0.9,
            opacity=0.1,
            surface_count=20,
            colorscale='Viridis'
        ))
        
        fig.update_layout(
            title=title,
            scene=dict(
                xaxis_title='X',
                yaxis_title='Y',
                zaxis_title='Z'
            )
        )
        
        return fig
    
    def plot_neurological_predictions(self, predictions: Dict[str, float],
                                    title: str = "Neurological Condition Assessment") -> plt.Figure:
        conditions = list(predictions.keys())
        scores = list(predictions.values())
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        bars = ax.barh(conditions, scores, color='lightcoral', alpha=0.7)
        
        for i, (condition, score) in enumerate(zip(conditions, scores)):
            ax.text(score + 0.01, i, f'{score:.3f}', va='center', fontsize=10)
        
        ax.set_xlim(0, 1)
        ax.set_xlabel('Risk Score / Likelihood')
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')
        
        ax.axvline(x=0.5, color='red', linestyle='--', alpha=0.5, label='Threshold')
        ax.legend()
        
        plt.tight_layout()
        return fig
    
    def plot_time_frequency_analysis(self, time_freq_data: Dict[str, Any],
                                   channel: int = 0, title: str = "Time-Frequency Analysis") -> plt.Figure:
        channel_data = time_freq_data.get(f'channel_{channel}', {})
        
        if not channel_data:
            raise ValueError(f"No data for channel {channel}")
        
        frequencies = channel_data['frequencies']
        times = channel_data['times']
        power = channel_data['power']
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        im = ax.pcolormesh(times, frequencies, power, shading='gouraud', cmap='viridis')
        ax.set_ylabel('Frequency (Hz)')
        ax.set_xlabel('Time (s)')
        ax.set_title(f'{title} - Channel {channel}', fontsize=16, fontweight='bold')
        
        plt.colorbar(im, ax=ax, label='Power')
        
        return fig
    
    def save_plot(self, fig: plt.Figure, filename: str, dpi: int = 300):
        fig.savefig(filename, dpi=dpi, bbox_inches='tight', facecolor='white')
        plt.close(fig)