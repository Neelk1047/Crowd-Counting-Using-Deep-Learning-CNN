# crowd_counting_project/models/csrnet.py
"""
CSRNet: Dilated Convolutional Neural Networks for Understanding 
the Highly Congested Scenes.

Reference: Li, Y., Zhang, X., & Chen, D. (2018).
CSRNet: Dilated convolutional neural networks for understanding 
the highly congested scenes.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, List

from .backend import DilatedBackend


class VGGFrontend(nn.Module):
    """
    VGG-16 frontend (up to conv3_3) for CSRNet.
    Modified to remove max-pooling strides to preserve resolution.
    """
    
    def __init__(self, pretrained: bool = True):
        super().__init__()
        
        # conv1_1, conv1_2
        self.conv1_1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.conv1_2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        
        # conv2_1, conv2_2
        self.conv2_1 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.conv2_2 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        
        # conv3_1, conv3_2, conv3_3
        self.conv3_1 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.conv3_2 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.conv3_3 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        
        self.relu = nn.ReLU(inplace=True)
        
        # Modified pooling layers - use max-pooling but with stride 1
        # This preserves spatial resolution
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        # pool3 is removed to preserve resolution for backend
        
        if pretrained:
            self._load_vgg16_weights()
    
    def _load_vgg16_weights(self):
        """Load pretrained VGG-16 weights up to conv3_3."""
        try:
            import torchvision.models as models
            vgg16 = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
            vgg_features = vgg16.features
            
            # Layer mappings from VGG16 to our frontend
            layer_mappings = [
                (self.conv1_1, vgg_features[0]),   # conv1_1
                (self.conv1_2, vgg_features[2]),   # conv1_2
                (self.conv2_1, vgg_features[5]),   # conv2_1
                (self.conv2_2, vgg_features[7]),   # conv2_2
                (self.conv3_1, vgg_features[10]),  # conv3_1
                (self.conv3_2, vgg_features[12]),  # conv3_2
                (self.conv3_3, vgg_features[14]),  # conv3_3
            ]
            
            for target_layer, source_layer in layer_mappings:
                if isinstance(source_layer, nn.Conv2d):
                    target_layer.weight.data = source_layer.weight.data.clone()
                    target_layer.bias.data = source_layer.bias.data.clone()
                    print(f"Loaded weights for {target_layer.__class__.__name__}")
            
            print("Successfully loaded VGG-16 pretrained weights")
            
        except Exception as e:
            print(f"Warning: Could not load pretrained weights: {e}")
            print("Initializing with random weights")
            self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize weights with Kaiming normal."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through VGG frontend.
        
        Args:
            x: Input tensor of shape (B, 3, H, W)
        
        Returns:
            Feature tensor of shape (B, 256, H/4, W/4)
        """
        # Block 1
        x = self.relu(self.conv1_1(x))
        x = self.relu(self.conv1_2(x))
        x = self.pool1(x)  # /2
        
        # Block 2
        x = self.relu(self.conv2_1(x))
        x = self.relu(self.conv2_2(x))
        x = self.pool2(x)  # /2
        
        # Block 3
        x = self.relu(self.conv3_1(x))
        x = self.relu(self.conv3_2(x))
        x = self.relu(self.conv3_3(x))
        # No pool3 to preserve resolution
        
        return x


class CSRNet(nn.Module):
    """
    CSRNet: VGG-16 frontend + Dilated CNN backend.
    
    Architecture:
        - VGG-16 frontend (up to conv3_3)
        - Dilated backend (multiple dilated conv layers)
        - Output: single-channel density map
    """
    
    def __init__(
        self,
        pretrained: bool = True,
        backend_dilations: List[int] = [2, 2, 2, 2],
        backend_channels: int = 512,
        output_stride: int = 8,
        use_batchnorm: bool = False,
        dropout_rate: float = 0.0,
    ):
        """
        Args:
            pretrained: Use pretrained VGG-16 weights
            backend_dilations: Dilation rates for backend layers
            backend_channels: Number of channels in backend
            output_stride: Output stride relative to input
            use_batchnorm: Use batch normalization in backend
            dropout_rate: Dropout rate in backend (0.0 = no dropout)
        """
        super().__init__()
        
        self.output_stride = output_stride
        self.pretrained = pretrained
        
        # Frontend (VGG-16)
        self.frontend = VGGFrontend(pretrained=pretrained)
        
        # Backend (Dilated CNN)
        backend_input_channels = 256  # Output channels from VGG conv3_3
        self.backend = DilatedBackend(
            input_channels=backend_input_channels,
            output_channels=backend_channels,
            dilations=backend_dilations,
            use_batchnorm=use_batchnorm,
            dropout_rate=dropout_rate
        )
        
        # Output layer: 1x1 convolution to get single-channel density map
        self.output_layer = nn.Conv2d(
            backend_channels, 1, kernel_size=1, padding=0
        )
        
        # Initialize output layer
        self._initialize_output_layer()
        
        # Freeze frontend if pretrained
        if pretrained:
            self._freeze_frontend()
    
    def _initialize_output_layer(self):
        """Initialize output layer with small weights."""
        nn.init.normal_(self.output_layer.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.output_layer.bias, 0.0)
    
    def _freeze_frontend(self):
        """Freeze frontend layers during training."""
        for param in self.frontend.parameters():
            param.requires_grad = False
        print("Frontend layers frozen")
    
    def unfreeze_frontend(self, unfreeze_conv3: bool = False):
        """
        Unfreeze frontend layers for fine-tuning.
        
        Args:
            unfreeze_conv3: Also unfreeze conv3 layers
        """
        # Always unfreeze last few layers
        layers_to_unfreeze = ['conv3_1', 'conv3_2', 'conv3_3'] if unfreeze_conv3 else []
        
        for name, param in self.frontend.named_parameters():
            if any(layer_name in name for layer_name in layers_to_unfreeze):
                param.requires_grad = True
                print(f"Unfroze {name}")
        
        print("Frontend layers partially unfrozen")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through CSRNet.
        
        Args:
            x: Input tensor of shape (B, 3, H, W)
                RGB image normalized to [0, 1]
        
        Returns:
            Density map of shape (B, 1, H/8, W/8)
                Note: Output is 8x smaller due to pooling in frontend
        """
        # Frontend
        x = self.frontend(x)  # (B, 256, H/4, W/4)
        
        # Backend
        x = self.backend(x)  # (B, backend_channels, H/4, W/4)
        
        # Output layer
        x = self.output_layer(x)  # (B, 1, H/4, W/4)
        
        # Apply ReLU to ensure non-negative density
        x = F.relu(x)
        
        return x
    
    def predict_count(self, x: torch.Tensor) -> torch.Tensor:
        """
        Predict total count from density map.
        
        Args:
            x: Input tensor of shape (B, 3, H, W)
        
        Returns:
            Count tensor of shape (B,)
        """
        density_map = self.forward(x)
        counts = density_map.sum(dim=[1, 2, 3])
        return counts
    
    def get_feature_maps(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Extract feature maps from different layers for analysis.
        
        Args:
            x: Input tensor of shape (B, 3, H, W)
        
        Returns:
            Dictionary of feature maps
        """
        features = {}
        
        # Frontend features
        # Block 1
        x1 = self.frontend.relu(self.frontend.conv1_1(x))
        x1 = self.frontend.relu(self.frontend.conv1_2(x1))
        features['conv1_2'] = x1
        x1 = self.frontend.pool1(x1)
        
        # Block 2
        x2 = self.frontend.relu(self.frontend.conv2_1(x1))
        x2 = self.frontend.relu(self.frontend.conv2_2(x2))
        features['conv2_2'] = x2
        x2 = self.frontend.pool2(x2)
        
        # Block 3
        x3 = self.frontend.relu(self.frontend.conv3_1(x2))
        x3 = self.frontend.relu(self.frontend.conv3_2(x3))
        x3 = self.frontend.relu(self.frontend.conv3_3(x3))
        features['conv3_3'] = x3
        
        # Backend output
        backend_out = self.backend(x3)
        features['backend_out'] = backend_out
        
        # Final output
        density_map = self.output_layer(backend_out)
        density_map = F.relu(density_map)
        features['density_map'] = density_map
        
        return features
    
    @torch.no_grad()
    def infer(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Inference with additional information.
        
        Args:
            x: Input tensor of shape (B, 3, H, W)
        
        Returns:
            Dictionary with density map and count
        """
        density_map = self.forward(x)
        counts = density_map.sum(dim=[1, 2, 3])
        
        return {
            'density_map': density_map,
            'count': counts,
            'density_map_shape': density_map.shape
        }


def create_csrnet(
    pretrained: bool = True,
    backend_dilations: Optional[List[int]] = None,
    backend_channels: int = 512,
    output_stride: int = 8,
    use_batchnorm: bool = False,
) -> CSRNet:
    """
    Factory function to create CSRNet model.
    
    Args:
        pretrained: Use pretrained VGG-16 weights
        backend_dilations: Dilation rates for backend layers
        backend_channels: Number of channels in backend
        output_stride: Output stride relative to input
        use_batchnorm: Use batch normalization in backend
    
    Returns:
        CSRNet model
    """
    if backend_dilations is None:
        backend_dilations = [2, 2, 2, 2]
    
    model = CSRNet(
        pretrained=pretrained,
        backend_dilations=backend_dilations,
        backend_channels=backend_channels,
        output_stride=output_stride,
        use_batchnorm=use_batchnorm,
    )
    
    return model


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """
    Count trainable and total parameters.
    
    Args:
        model: PyTorch model
    
    Returns:
        (trainable_params, total_params)
    """
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    
    return trainable_params, total_params


# Test function
def test_csrnet():
    """Test CSRNet implementation."""
    print("Testing CSRNet...")
    
    # Test with different configurations
    configs = [
        {'pretrained': False, 'backend_dilations': [2, 2, 2, 2]},
        {'pretrained': False, 'backend_dilations': [2, 4, 8, 16]},
        {'pretrained': False, 'backend_channels': 256, 'use_batchnorm': True},
    ]
    
    for i, config in enumerate(configs):
        print(f"\nConfig {i+1}: {config}")
        
        # Create model
        model = create_csrnet(**config)
        
        # Count parameters
        trainable_params, total_params = count_parameters(model)
        print(f"Trainable parameters: {trainable_params:,}")
        print(f"Total parameters: {total_params:,}")
        
        # Test forward pass
        batch_size = 2
        height, width = 512, 512
        x = torch.randn(batch_size, 3, height, width)
        
        # Forward pass
        density_map = model(x)
        counts = model.predict_count(x)
        
        print(f"Input shape: {x.shape}")
        print(f"Density map shape: {density_map.shape}")
        print(f"Counts shape: {counts.shape}")
        print(f"Sample counts: {counts.detach().cpu().numpy()}")
        
        # Verify non-negative output
        assert torch.all(density_map >= 0), "Density map should be non-negative"
        assert density_map.shape[1] == 1, "Density map should have 1 channel"
        
        # Test feature extraction
        features = model.get_feature_maps(x)
        print(f"Extracted features: {list(features.keys())}")
        
        # Test inference
        result = model.infer(x)
        print(f"Inference keys: {list(result.keys())}")
    
    print("\nAll tests passed!")


if __name__ == "__main__":
    test_csrnet()