# crowd_counting_project/models/cpp_module.py
"""
Contextual Pyramid Pooling (CPP) Module for crowd counting.

Implements multi-scale contextual feature extraction using
pyramid pooling with adaptive feature fusion.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional, Dict


class PyramidPooling(nn.Module):
    """
    Pyramid Pooling layer for multi-scale context extraction.
    
    Performs adaptive average pooling at multiple scales,
    followed by upsampling and feature concatenation.
    """
    
    def __init__(
        self,
        input_channels: int,
        pool_sizes: List[int] = [1, 2, 4],
        output_channels: int = 64,
        use_batchnorm: bool = True,
        activation: str = 'relu',
    ):
        """
        Args:
            input_channels: Number of input feature channels
            pool_sizes: List of pooling bin sizes (e.g., [1, 2, 4])
            output_channels: Number of output channels for each pyramid level
            use_batchnorm: Use batch normalization after convolution
            activation: Activation function ('relu' or 'leaky_relu')
        """
        super().__init__()
        
        self.input_channels = input_channels
        self.pool_sizes = pool_sizes
        self.output_channels = output_channels
        self.use_batchnorm = use_batchnorm
        self.activation = activation
        
        # Create convolution layers for each pyramid level
        self.pyramid_convs = nn.ModuleList()
        
        for _ in pool_sizes:
            conv_layers = []
            
            # 1x1 convolution to reduce/increase channels
            conv = nn.Conv2d(
                input_channels, 
                output_channels, 
                kernel_size=1, 
                bias=not use_batchnorm
            )
            conv_layers.append(conv)
            
            if use_batchnorm:
                conv_layers.append(nn.BatchNorm2d(output_channels))
            
            # Activation
            if activation == 'relu':
                conv_layers.append(nn.ReLU(inplace=True))
            elif activation == 'leaky_relu':
                conv_layers.append(nn.LeakyReLU(0.1, inplace=True))
            else:
                raise ValueError(f"Unsupported activation: {activation}")
            
            self.pyramid_convs.append(nn.Sequential(*conv_layers))
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize weights using Kaiming normal."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight, 
                    mode='fan_out', 
                    nonlinearity='relu' if self.activation == 'relu' else 'leaky_relu'
                )
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through pyramid pooling.
        
        Args:
            x: Input feature map of shape (B, C, H, W)
        
        Returns:
            Concatenated feature maps of shape (B, C * len(pool_sizes), H, W)
        """
        batch_size, channels, height, width = x.shape
        pyramid_features = []
        
        for i, pool_size in enumerate(self.pool_sizes):
            # Adaptive average pooling
            if pool_size == 1:
                # 1x1 pooling = global average pooling
                pooled = F.adaptive_avg_pool2d(x, (1, 1))
            else:
                # Fixed grid pooling
                pooled = F.adaptive_avg_pool2d(x, (pool_size, pool_size))
            
            # Apply convolution
            pooled = self.pyramid_convs[i](pooled)
            
            # Upsample to original spatial dimensions
            if pool_size == 1:
                # Repeat global feature across spatial dimensions
                pooled = pooled.repeat(1, 1, height, width)
            else:
                # Bilinear interpolation
                pooled = F.interpolate(
                    pooled,
                    size=(height, width),
                    mode='bilinear',
                    align_corners=False
                )
            
            pyramid_features.append(pooled)
        
        # Concatenate all pyramid features along channel dimension
        output = torch.cat(pyramid_features, dim=1)
        
        return output


class CPPModule(nn.Module):
    """
    Contextual Pyramid Pooling (CPP) Module.
    
    Implements multi-scale context aggregation with feature refinement.
    """
    
    def __init__(
        self,
        input_channels: int = 64,
        pyramid_channels: int = 64,
        output_channels: int = 1,
        pool_sizes: List[int] = [1, 2, 4],
        use_batchnorm: bool = True,
        activation: str = 'relu',
        dropout_rate: float = 0.0,
        use_skip_connection: bool = True,
    ):
        """
        Args:
            input_channels: Number of input feature channels
            pyramid_channels: Number of channels per pyramid level
            output_channels: Number of output channels (typically 1 for density map)
            pool_sizes: List of pooling bin sizes
            use_batchnorm: Use batch normalization
            activation: Activation function
            dropout_rate: Dropout rate (0.0 = no dropout)
            use_skip_connection: Add skip connection from input
        """
        super().__init__()
        
        self.input_channels = input_channels
        self.pyramid_channels = pyramid_channels
        self.output_channels = output_channels
        self.pool_sizes = pool_sizes
        self.use_skip_connection = use_skip_connection
        
        # Pyramid Pooling module
        self.pyramid_pooling = PyramidPooling(
            input_channels=input_channels,
            pool_sizes=pool_sizes,
            output_channels=pyramid_channels,
            use_batchnorm=use_batchnorm,
            activation=activation,
        )
        
        # Calculate total channels after concatenation
        total_channels = pyramid_channels * len(pool_sizes)
        if use_skip_connection:
            total_channels += input_channels
        
        # Feature refinement layers
        refinement_layers = []
        
        # First refinement convolution
        refinement_layers.append(
            nn.Conv2d(
                total_channels, 
                pyramid_channels * 2, 
                kernel_size=3, 
                padding=1,
                bias=not use_batchnorm
            )
        )
        
        if use_batchnorm:
            refinement_layers.append(nn.BatchNorm2d(pyramid_channels * 2))
        
        # Activation
        if activation == 'relu':
            refinement_layers.append(nn.ReLU(inplace=True))
        elif activation == 'leaky_relu':
            refinement_layers.append(nn.LeakyReLU(0.1, inplace=True))
        
        # Dropout
        if dropout_rate > 0:
            refinement_layers.append(nn.Dropout2d(dropout_rate))
        
        # Second refinement convolution
        refinement_layers.append(
            nn.Conv2d(
                pyramid_channels * 2, 
                pyramid_channels, 
                kernel_size=3, 
                padding=1,
                bias=not use_batchnorm
            )
        )
        
        if use_batchnorm:
            refinement_layers.append(nn.BatchNorm2d(pyramid_channels))
        
        # Final activation
        if activation == 'relu':
            refinement_layers.append(nn.ReLU(inplace=True))
        elif activation == 'leaky_relu':
            refinement_layers.append(nn.LeakyReLU(0.1, inplace=True))
        
        self.refinement = nn.Sequential(*refinement_layers)
        
        # Output convolution (1x1 to produce density map)
        self.output_conv = nn.Conv2d(
            pyramid_channels, 
            output_channels, 
            kernel_size=1
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize weights using Kaiming normal."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                if m is self.output_conv:
                    # Initialize output layer with small weights
                    nn.init.normal_(m.weight, mean=0.0, std=0.01)
                else:
                    nn.init.kaiming_normal_(
                        m.weight, 
                        mode='fan_out', 
                        nonlinearity='relu' if self.activation == 'relu' else 'leaky_relu'
                    )
                
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through CPP module.
        
        Args:
            x: Input feature map of shape (B, C, H, W)
        
        Returns:
            Output feature map of shape (B, output_channels, H, W)
        """
        # Store input for skip connection
        if self.use_skip_connection:
            identity = x
        
        # Apply pyramid pooling
        pyramid_features = self.pyramid_pooling(x)
        
        # Add skip connection if enabled
        if self.use_skip_connection:
            features = torch.cat([pyramid_features, identity], dim=1)
        else:
            features = pyramid_features
        
        # Apply refinement layers
        refined = self.refinement(features)
        
        # Generate output
        output = self.output_conv(refined)
        
        return output
    
    @torch.no_grad()
    def get_pyramid_features(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Extract intermediate features for analysis.
        
        Args:
            x: Input feature map of shape (B, C, H, W)
        
        Returns:
            Dictionary of intermediate feature maps
        """
        features = {}
        
        # Get pyramid features
        pyramid_outputs = []
        batch_size, channels, height, width = x.shape
        
        for i, pool_size in enumerate(self.pool_sizes):
            # Adaptive average pooling
            if pool_size == 1:
                pooled = F.adaptive_avg_pool2d(x, (1, 1))
            else:
                pooled = F.adaptive_avg_pool2d(x, (pool_size, pool_size))
            
            # Apply convolution
            conv_output = self.pyramid_convs[i](pooled)
            pyramid_outputs.append(conv_output)
            
            # Store original pooled feature
            features[f'pool_{pool_size}x{pool_size}'] = conv_output
        
        # Store concatenated features
        if hasattr(self, 'use_skip_connection') and self.use_skip_connection:
            identity = x
            pyramid_concat = torch.cat(pyramid_outputs, dim=1)
            features['pyramid_concat'] = torch.cat([pyramid_concat, identity], dim=1)
        else:
            features['pyramid_concat'] = torch.cat(pyramid_outputs, dim=1)
        
        # Store refinement output
        refined = self.refinement(features['pyramid_concat'])
        features['refined'] = refined
        
        # Store final output
        output = self.output_conv(refined)
        features['output'] = output
        
        return features


class CSRNETWithCPP(nn.Module):
    """
    CSRNet enhanced with Contextual Pyramid Pooling (CPP).
    
    Combines CSRNet's dilated convolutions with multi-scale
    context aggregation from CPP module.
    """
    
    def __init__(
        self,
        csrnet_channels: int = 512,
        cpp_input_channels: int = 512,
        cpp_pyramid_channels: int = 64,
        pool_sizes: List[int] = [1, 2, 4],
        use_batchnorm: bool = True,
        dropout_rate: float = 0.0,
    ):
        """
        Args:
            csrnet_channels: Number of channels from CSRNet backend
            cpp_input_channels: Input channels for CPP module
            cpp_pyramid_channels: Pyramid channels for CPP module
            pool_sizes: Pooling sizes for CPP
            use_batchnorm: Use batch normalization in CPP
            dropout_rate: Dropout rate in CPP
        """
        super().__init__()
        
        # Channel reduction if needed
        if cpp_input_channels != csrnet_channels:
            self.channel_reduction = nn.Conv2d(
                csrnet_channels, 
                cpp_input_channels, 
                kernel_size=1
            )
            nn.init.kaiming_normal_(
                self.channel_reduction.weight, 
                mode='fan_out', 
                nonlinearity='relu'
            )
        else:
            self.channel_reduction = nn.Identity()
        
        # CPP module
        self.cpp = CPPModule(
            input_channels=cpp_input_channels,
            pyramid_channels=cpp_pyramid_channels,
            output_channels=1,
            pool_sizes=pool_sizes,
            use_batchnorm=use_batchnorm,
            dropout_rate=dropout_rate,
            use_skip_connection=True,
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input feature map from CSRNet backend
        
        Returns:
            Density map
        """
        # Reduce channels if needed
        x = self.channel_reduction(x)
        
        # Apply CPP module
        density_map = self.cpp(x)
        
        # Ensure non-negative output
        density_map = F.relu(density_map)
        
        return density_map


def create_cpp_module(
    input_channels: int = 64,
    pyramid_channels: int = 64,
    output_channels: int = 1,
    pool_sizes: Optional[List[int]] = None,
    use_batchnorm: bool = True,
) -> CPPModule:
    """
    Factory function to create CPP module.
    
    Args:
        input_channels: Number of input feature channels
        pyramid_channels: Number of channels per pyramid level
        output_channels: Number of output channels
        pool_sizes: List of pooling bin sizes
        use_batchnorm: Use batch normalization
    
    Returns:
        CPPModule instance
    """
    if pool_sizes is None:
        pool_sizes = [1, 2, 4]
    
    module = CPPModule(
        input_channels=input_channels,
        pyramid_channels=pyramid_channels,
        output_channels=output_channels,
        pool_sizes=pool_sizes,
        use_batchnorm=use_batchnorm,
    )
    
    return module


def test_cpp_module():
    """Test CPP module implementation."""
    print("Testing CPP Module...")
    
    # Test configurations
    configs = [
        {'input_channels': 64, 'pyramid_channels': 64},
        {'input_channels': 128, 'pyramid_channels': 32},
        {'input_channels': 256, 'pyramid_channels': 64, 'pool_sizes': [1, 3, 6]},
    ]
    
    for i, config in enumerate(configs):
        print(f"\nConfig {i+1}: {config}")
        
        # Create CPP module
        module = create_cpp_module(**config)
        
        # Count parameters
        total_params = sum(p.numel() for p in module.parameters())
        trainable_params = sum(p.numel() for p in module.parameters() if p.requires_grad)
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        
        # Test forward pass
        batch_size = 2
        height, width = 128, 128
        
        x = torch.randn(batch_size, config['input_channels'], height, width)
        output = module(x)
        
        print(f"Input shape: {x.shape}")
        print(f"Output shape: {output.shape}")
        
        # Verify output dimensions
        assert output.shape[0] == batch_size
        assert output.shape[1] == 1  # Density map channel
        assert output.shape[2] == height
        assert output.shape[3] == width
        
        # Test feature extraction
        features = module.get_pyramid_features(x)
        print(f"Extracted features: {list(features.keys())}")
        
        for name, feature in features.items():
            print(f"  {name}: {feature.shape}")
    
    # Test CSRNet with CPP
    print("\nTesting CSRNet with CPP...")
    csrnet_cpp = CSRNETWithCPP(
        csrnet_channels=512,
        cpp_input_channels=256,
        cpp_pyramid_channels=64
    )
    
    # Test forward pass
    x = torch.randn(2, 512, 64, 64)
    output = csrnet_cpp(x)
    
    print(f"CSRNet-CPP Input shape: {x.shape}")
    print(f"CSRNet-CPP Output shape: {output.shape}")
    
    # Verify non-negative output
    assert torch.all(output >= 0), "Output should be non-negative"
    
    print("\nAll tests passed!")


if __name__ == "__main__":
    test_cpp_module()