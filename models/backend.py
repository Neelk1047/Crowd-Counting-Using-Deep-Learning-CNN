# crowd_counting_project/models/backend.py
"""
Dilated backend module for CSRNet.
Implements dilated convolutional layers for large receptive fields without pooling.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple


class DilatedBackend(nn.Module):
    """
    Dilated CNN backend for CSRNet.
    Uses dilated convolutions to increase receptive field without downsampling.
    """
    
    def __init__(
        self,
        input_channels: int = 256,
        output_channels: int = 512,
        dilations: List[int] = [2, 2, 2, 2],
        use_batchnorm: bool = False,
        dropout_rate: float = 0.0,
    ):
        """
        Args:
            input_channels: Number of input channels (from VGG frontend)
            output_channels: Number of output channels
            dilations: List of dilation rates for each layer
            use_batchnorm: Use batch normalization
            dropout_rate: Dropout rate (0.0 = no dropout)
        """
        super().__init__()
        
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.dilations = dilations
        self.use_batchnorm = use_batchnorm
        self.dropout_rate = dropout_rate
        
        # Build dilated convolutional layers
        self.layers = self._build_layers()
        
        # Initialize weights
        self._initialize_weights()
    
    def _build_layers(self) -> nn.Sequential:
        """Build the dilated convolutional layers."""
        layers = []
        in_channels = self.input_channels
        
        for i, dilation in enumerate(self.dilations):
            # Determine output channels
            out_channels = self.output_channels if i == len(self.dilations) - 1 else self.output_channels // 2
            
            # Dilated convolution
            conv = nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
                bias=not self.use_batchnorm
            )
            layers.append(conv)
            
            # Batch normalization
            if self.use_batchnorm:
                layers.append(nn.BatchNorm2d(out_channels))
            
            # ReLU activation
            layers.append(nn.ReLU(inplace=True))
            
            # Dropout (optional)
            if self.dropout_rate > 0:
                layers.append(nn.Dropout2d(self.dropout_rate))
            
            in_channels = out_channels
        
        return nn.Sequential(*layers)
    
    def _initialize_weights(self):
        """Initialize weights using Kaiming normal initialization."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through dilated backend.
        
        Args:
            x: Input feature map from VGG frontend of shape (B, C, H, W)
        
        Returns:
            Output feature map of shape (B, output_channels, H, W)
        """
        return self.layers(x)
    
    def get_receptive_field(self, input_size: Tuple[int, int]) -> Tuple[int, int]:
        """
        Calculate the effective receptive field size.
        
        Args:
            input_size: (height, width) of input
        
        Returns:
            (receptive_field_height, receptive_field_width)
        """
        # For each dilated convolution: RF increases by (kernel_size - 1) * dilation
        kernel_size = 3
        rf = 1  # Starting receptive field
        
        for dilation in self.dilations:
            rf += (kernel_size - 1) * dilation
        
        return (rf, rf)
    
    def get_feature_shapes(self, input_shape: Tuple[int, int, int]) -> List[Tuple[int, int, int]]:
        """
        Get feature map shapes at each layer.
        
        Args:
            input_shape: (channels, height, width) of input
        
        Returns:
            List of (channels, height, width) for each layer
        """
        shapes = []
        c, h, w = input_shape
        
        # Initial shape
        shapes.append((self.input_channels, h, w))
        
        # Calculate shapes through layers
        current_c = self.input_channels
        current_h = h
        current_w = w
        
        for i, dilation in enumerate(self.dilations):
            # Output channels for this layer
            if i == len(self.dilations) - 1:
                current_c = self.output_channels
            else:
                current_c = self.output_channels // 2
            
            # Height and width remain same due to padding=dilation
            shapes.append((current_c, current_h, current_w))
        
        return shapes


class MultiScaleDilatedBackend(nn.Module):
    """
    Multi-scale dilated backend with parallel dilated convolutions.
    Captures multi-scale context information.
    """
    
    def __init__(
        self,
        input_channels: int = 256,
        output_channels: int = 512,
        dilation_rates: List[int] = [1, 2, 4, 8],
        use_batchnorm: bool = False,
    ):
        """
        Args:
            input_channels: Input channels
            output_channels: Output channels
            dilation_rates: Different dilation rates for parallel branches
            use_batchnorm: Use batch normalization
        """
        super().__init__()
        
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.dilation_rates = dilation_rates
        
        # Create parallel dilated convolution branches
        self.branches = nn.ModuleList()
        for dilation in dilation_rates:
            branch_layers = []
            
            # Dilated convolution
            conv = nn.Conv2d(
                input_channels,
                output_channels // len(dilation_rates),
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
                bias=not use_batchnorm
            )
            branch_layers.append(conv)
            
            if use_batchnorm:
                branch_layers.append(nn.BatchNorm2d(output_channels // len(dilation_rates)))
            
            branch_layers.append(nn.ReLU(inplace=True))
            
            self.branches.append(nn.Sequential(*branch_layers))
        
        # Fusion layer
        fusion_in_channels = output_channels
        self.fusion = nn.Sequential(
            nn.Conv2d(fusion_in_channels, output_channels, kernel_size=1, bias=not use_batchnorm),
            nn.BatchNorm2d(output_channels) if use_batchnorm else nn.Identity(),
            nn.ReLU(inplace=True)
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through multi-scale backend."""
        branch_outputs = []
        for branch in self.branches:
            branch_outputs.append(branch(x))
        
        # Concatenate along channel dimension
        concatenated = torch.cat(branch_outputs, dim=1)
        
        # Fuse features
        fused = self.fusion(concatenated)
        
        return fused


def create_dilated_backend(
    input_channels: int = 256,
    output_channels: int = 512,
    dilations: Optional[List[int]] = None,
    use_batchnorm: bool = False,
    dropout_rate: float = 0.0,
) -> DilatedBackend:
    """
    Factory function to create dilated backend.
    
    Args:
        input_channels: Input channels
        output_channels: Output channels
        dilations: List of dilation rates
        use_batchnorm: Use batch normalization
        dropout_rate: Dropout rate
    
    Returns:
        DilatedBackend instance
    """
    if dilations is None:
        dilations = [2, 2, 2, 2]
    
    backend = DilatedBackend(
        input_channels=input_channels,
        output_channels=output_channels,
        dilations=dilations,
        use_batchnorm=use_batchnorm,
        dropout_rate=dropout_rate,
    )
    
    return backend


def test_backend():
    """Test backend implementation."""
    print("Testing Dilated Backend...")
    
    # Test configurations
    configs = [
        {'input_channels': 256, 'output_channels': 512, 'dilations': [2, 2, 2, 2]},
        {'input_channels': 256, 'output_channels': 512, 'dilations': [1, 2, 4, 8]},
        {'input_channels': 128, 'output_channels': 256, 'dilations': [2, 4, 8, 16], 'use_batchnorm': True},
    ]
    
    for i, config in enumerate(configs):
        print(f"\nConfig {i+1}: {config}")
        
        # Create backend
        backend = create_dilated_backend(**config)
        
        # Count parameters
        total_params = sum(p.numel() for p in backend.parameters())
        print(f"Total parameters: {total_params:,}")
        
        # Test forward pass
        batch_size = 2
        height, width = 64, 64
        
        x = torch.randn(batch_size, config['input_channels'], height, width)
        output = backend(x)
        
        print(f"Input shape: {x.shape}")
        print(f"Output shape: {output.shape}")
        
        # Verify spatial dimensions are preserved
        assert output.shape[2] == height
        assert output.shape[3] == width
        
        # Test receptive field calculation
        rf_h, rf_w = backend.get_receptive_field((height, width))
        print(f"Receptive field: {rf_h}x{rf_w}")
        
        # Test feature shapes
        input_shape = (config['input_channels'], height, width)
        shapes = backend.get_feature_shapes(input_shape)
        print(f"Feature shapes: {shapes}")
    
    # Test multi-scale backend
    print("\nTesting MultiScaleDilatedBackend...")
    ms_backend = MultiScaleDilatedBackend(
        input_channels=256,
        output_channels=512,
        dilation_rates=[1, 2, 4, 8],
        use_batchnorm=True
    )
    
    x = torch.randn(2, 256, 64, 64)
    output = ms_backend(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    
    print("\nAll backend tests passed!")


if __name__ == "__main__":
    test_backend()