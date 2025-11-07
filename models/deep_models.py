# models/deep_models.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class EEGNet(nn.Module):
    def __init__(self, num_channels: int = 19, num_classes: int = 4, sampling_rate: int = 256):
        super(EEGNet, self).__init__()
        
        self.first_conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=(1, 64), padding=(0, 32), bias=False),
            nn.BatchNorm2d(16)
        )
        
        self.depthwise_conv = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=(num_channels, 1), groups=16, bias=False),
            nn.BatchNorm2d(32),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4)),
            nn.Dropout(0.5)
        )
        
        self.separable_conv = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=(1, 16), padding=(0, 8), bias=False),
            nn.BatchNorm2d(32),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 8)),
            nn.Dropout(0.5)
        )
        
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(32, num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.first_conv(x)
        x = self.depthwise_conv(x)
        x = self.separable_conv(x)
        x = self.classifier(x)
        return x

class fMRINet(nn.Module):
    def __init__(self, input_shape: Tuple[int, int, int], num_classes: int = 3):
        super(fMRINet, self).__init__()
        
        self.conv3d_layers = nn.Sequential(
            nn.Conv3d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(),
            nn.MaxPool3d(2),
            
            nn.Conv3d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(),
            nn.MaxPool3d(2),
            
            nn.Conv3d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool3d(1)
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv3d_layers(x)
        x = self.classifier(x)
        return x

class HybridNeuralNet(nn.Module):
    def __init__(self, eeg_channels: int = 19, fmri_shape: Tuple[int, int, int] = (64, 64, 64), 
                 num_classes: int = 4):
        super(HybridNeuralNet, self).__init__()
        
        self.eeg_net = EEGNet(num_channels=eeg_channels, num_classes=num_classes)
        self.fmri_net = fMRINet(input_shape=fmri_shape, num_classes=num_classes)
        
        self.fusion_layer = nn.Sequential(
            nn.Linear(num_classes * 2, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, num_classes)
        )
    
    def forward(self, eeg_data: torch.Tensor, fmri_data: torch.Tensor) -> torch.Tensor:
        eeg_features = self.eeg_net(eeg_data)
        fmri_features = self.fmri_net(fmri_data)
        
        combined_features = torch.cat([eeg_features, fmri_features], dim=1)
        output = self.fusion_layer(combined_features)
        
        return output

class AttentionModule(nn.Module):
    def __init__(self, feature_dim: int, num_heads: int = 8):
        super(AttentionModule, self).__init__()
        self.multihead_attn = nn.MultiheadAttention(feature_dim, num_heads)
        self.layer_norm = nn.LayerNorm(feature_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_output, _ = self.multihead_attn(x, x, x)
        output = self.layer_norm(x + attn_output)
        return output

class TemporalConvNet(nn.Module):
    def __init__(self, num_channels: int, hidden_dim: int = 64, num_layers: int = 3):
        super(TemporalConvNet, self).__init__()
        
        self.conv_layers = nn.ModuleList()
        for i in range(num_layers):
            in_channels = num_channels if i == 0 else hidden_dim
            dilation = 2 ** i
            self.conv_layers.append(
                nn.Conv1d(in_channels, hidden_dim, kernel_size=3, 
                         dilation=dilation, padding=dilation)
            )
        
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for conv in self.conv_layers:
            x = self.dropout(self.activation(conv(x)))
        return x

class SpatiotemporalNet(nn.Module):
    def __init__(self, spatial_dim: int, temporal_length: int, num_classes: int = 4):
        super(SpatiotemporalNet, self).__init__()
        
        self.spatial_conv = nn.Conv2d(1, 32, kernel_size=(spatial_dim, 1))
        self.temporal_net = TemporalConvNet(32, hidden_dim=64)
        
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.spatial_conv(x)
        x = x.squeeze(2)
        x = self.temporal_net(x)
        x = self.classifier(x)
        return x