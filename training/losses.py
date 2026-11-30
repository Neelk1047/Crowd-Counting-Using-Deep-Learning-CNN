# crowd_counting_project/training/losses.py
"""
Loss functions for crowd counting training.

Includes:
    - Euclidean (MSE) loss
    - Count loss (absolute count difference)
    - SSIM loss (optional)
    - Weighted combination of losses
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, List
import math


class EuclideanLoss(nn.Module):
    """
    Euclidean Loss (MSE) for density map regression.
    Measures pixel-wise L2 distance between predicted and ground truth density maps.
    """
    
    def __init__(self, reduction: str = 'mean'):
        """
        Args:
            reduction: 'mean', 'sum', or 'none'
        """
        super().__init__()
        self.reduction = reduction
    
    def forward(
        self, 
        pred_density: torch.Tensor, 
        gt_density: torch.Tensor,
        weight_map: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            pred_density: Predicted density map of shape (B, 1, H, W)
            gt_density: Ground truth density map of shape (B, 1, H, W)
            weight_map: Optional weight map of shape (B, 1, H, W)
        
        Returns:
            Euclidean loss
        """
        # Ensure both tensors have same shape
        assert pred_density.shape == gt_density.shape, \
            f"Shape mismatch: {pred_density.shape} vs {gt_density.shape}"
        
        # Compute squared error
        loss = (pred_density - gt_density) ** 2
        
        # Apply weight map if provided
        if weight_map is not None:
            assert weight_map.shape == pred_density.shape, \
                f"Weight map shape mismatch: {weight_map.shape} vs {pred_density.shape}"
            loss = loss * weight_map
        
        # Apply reduction
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        elif self.reduction == 'none':
            return loss
        else:
            raise ValueError(f"Unknown reduction: {self.reduction}")
    
    def __repr__(self):
        return f"EuclideanLoss(reduction={self.reduction})"


class CountLoss(nn.Module):
    """
    Count Loss measures the absolute difference between predicted and ground truth counts.
    Count is computed as sum of density map values.
    """
    
    def __init__(self, reduction: str = 'mean'):
        """
        Args:
            reduction: 'mean', 'sum', or 'none'
        """
        super().__init__()
        self.reduction = reduction
    
    def forward(
        self, 
        pred_density: torch.Tensor, 
        gt_density: torch.Tensor,
        pred_count: Optional[torch.Tensor] = None,
        gt_count: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            pred_density: Predicted density map of shape (B, 1, H, W)
            gt_density: Ground truth density map of shape (B, 1, H, W)
            pred_count: Optional pre-computed predicted counts (B,)
            gt_count: Optional pre-computed ground truth counts (B,)
        
        Returns:
            Count loss
        """
        # Compute counts if not provided
        if pred_count is None:
            pred_count = pred_density.sum(dim=[1, 2, 3])
        
        if gt_count is None:
            gt_count = gt_density.sum(dim=[1, 2, 3])
        
        # Compute absolute difference
        loss = torch.abs(pred_count - gt_count)
        
        # Apply reduction
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        elif self.reduction == 'none':
            return loss
        else:
            raise ValueError(f"Unknown reduction: {self.reduction}")
    
    def __repr__(self):
        return f"CountLoss(reduction={self.reduction})"


class SSIMLoss(nn.Module):
    """
    Structural Similarity Index Measure (SSIM) loss.
    Measures structural similarity between predicted and ground truth density maps.
    """
    
    def __init__(
        self,
        window_size: int = 11,
        sigma: float = 1.5,
        k1: float = 0.01,
        k2: float = 0.03,
        reduction: str = 'mean'
    ):
        """
        Args:
            window_size: Size of Gaussian window
            sigma: Standard deviation for Gaussian window
            k1, k2: Stability constants
            reduction: 'mean', 'sum', or 'none'
        """
        super().__init__()
        self.window_size = window_size
        self.sigma = sigma
        self.k1 = k1
        self.k2 = k2
        self.reduction = reduction
        
        # Create Gaussian window
        self.gaussian_window = self._create_gaussian_window(window_size, sigma)
    
    @staticmethod
    def _create_gaussian_window(window_size: int, sigma: float) -> torch.Tensor:
        """Create 2D Gaussian window."""
        # Create 1D Gaussian
        gauss_1d = torch.exp(
            -torch.arange(window_size).float().pow(2) / (2 * sigma ** 2)
        )
        gauss_1d = gauss_1d / gauss_1d.sum()
        
        # Create 2D Gaussian window
        gauss_2d = gauss_1d.unsqueeze(1) * gauss_1d.unsqueeze(0)
        return gauss_2d.unsqueeze(0).unsqueeze(0)  # (1, 1, window_size, window_size)
    
    def forward(
        self, 
        pred_density: torch.Tensor, 
        gt_density: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            pred_density: Predicted density map of shape (B, 1, H, W)
            gt_density: Ground truth density map of shape (B, 1, H, W)
        
        Returns:
            SSIM loss (1 - SSIM)
        """
        assert pred_density.shape == gt_density.shape, \
            f"Shape mismatch: {pred_density.shape} vs {gt_density.shape}"
        
        batch_size, channels, height, width = pred_density.shape
        
        # Move Gaussian window to device if needed
        if self.gaussian_window.device != pred_density.device:
            self.gaussian_window = self.gaussian_window.to(pred_density.device)
        
        # Compute means using convolution
        window = self.gaussian_window.repeat(channels, 1, 1, 1)
        
        mu_pred = F.conv2d(pred_density, window, padding=self.window_size//2, groups=channels)
        mu_gt = F.conv2d(gt_density, window, padding=self.window_size//2, groups=channels)
        
        mu_pred_sq = mu_pred.pow(2)
        mu_gt_sq = mu_gt.pow(2)
        mu_pred_gt = mu_pred * mu_gt
        
        # Compute variances and covariance
        sigma_pred_sq = F.conv2d(pred_density * pred_density, window, 
                                padding=self.window_size//2, groups=channels) - mu_pred_sq
        sigma_gt_sq = F.conv2d(gt_density * gt_density, window, 
                              padding=self.window_size//2, groups=channels) - mu_gt_sq
        sigma_pred_gt = F.conv2d(pred_density * gt_density, window, 
                                padding=self.window_size//2, groups=channels) - mu_pred_gt
        
        # Compute SSIM
        C1 = (self.k1 * 1.0) ** 2  # Assuming data range is 1.0 for normalized density maps
        C2 = (self.k2 * 1.0) ** 2
        
        ssim_numerator = (2 * mu_pred_gt + C1) * (2 * sigma_pred_gt + C2)
        ssim_denominator = (mu_pred_sq + mu_gt_sq + C1) * (sigma_pred_sq + sigma_gt_sq + C2)
        
        ssim_map = ssim_numerator / ssim_denominator
        
        # Compute SSIM loss (1 - SSIM)
        loss = 1.0 - ssim_map
        
        # Apply reduction
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        elif self.reduction == 'none':
            return loss
        else:
            raise ValueError(f"Unknown reduction: {self.reduction}")
    
    def __repr__(self):
        return f"SSIMLoss(window_size={self.window_size}, sigma={self.sigma}, reduction={self.reduction})"


class MultiScaleSSIMLoss(nn.Module):
    """
    Multi-Scale SSIM Loss.
    Computes SSIM at multiple scales and combines them.
    """
    
    def __init__(
        self,
        scales: int = 5,
        window_size: int = 11,
        sigma: float = 1.5,
        k1: float = 0.01,
        k2: float = 0.03,
        alpha: float = 0.0448,
        beta: float = 0.2856,
        gamma: float = 0.3001,
        reduction: str = 'mean'
    ):
        """
        Args:
            scales: Number of scales to use
            window_size: Base window size
            sigma: Standard deviation for Gaussian window
            k1, k2: Stability constants
            alpha, beta, gamma: Weights for different scales
            reduction: 'mean', 'sum', or 'none'
        """
        super().__init__()
        self.scales = scales
        self.reduction = reduction
        
        # Create SSIM losses for each scale
        self.ssim_losses = nn.ModuleList([
            SSIMLoss(window_size, sigma, k1, k2, reduction='none')
            for _ in range(scales)
        ])
        
        # Scale weights (exponential decay by default)
        self.scale_weights = torch.tensor([alpha, beta, gamma] + 
                                         [gamma / (2 ** i) for i in range(2, scales)])
        self.scale_weights = self.scale_weights[:scales]
        self.scale_weights = self.scale_weights / self.scale_weights.sum()
    
    def forward(
        self, 
        pred_density: torch.Tensor, 
        gt_density: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            pred_density: Predicted density map
            gt_density: Ground truth density map
        
        Returns:
            Multi-scale SSIM loss
        """
        assert pred_density.shape == gt_density.shape
        
        total_loss = 0.0
        
        for i, ssim_loss in enumerate(self.ssim_losses):
            # Compute SSIM at current scale
            scale_loss = ssim_loss(pred_density, gt_density)
            
            # Weight by scale importance
            weight = self.scale_weights[i].to(pred_density.device)
            total_loss = total_loss + weight * scale_loss
            
            # Downsample for next scale
            if i < self.scales - 1:
                pred_density = F.avg_pool2d(pred_density, kernel_size=2)
                gt_density = F.avg_pool2d(gt_density, kernel_size=2)
        
        # Apply reduction
        if self.reduction == 'mean':
            return total_loss.mean()
        elif self.reduction == 'sum':
            return total_loss.sum()
        elif self.reduction == 'none':
            return total_loss
        else:
            raise ValueError(f"Unknown reduction: {self.reduction}")
    
    def __repr__(self):
        return f"MultiScaleSSIMLoss(scales={self.scales}, reduction={self.reduction})"


class CombinedLoss(nn.Module):
    """
    Combined loss function with weighted combination of multiple losses.
    """
    
    def __init__(
        self,
        losses: List[nn.Module],
        weights: List[float],
        name: str = "CombinedLoss"
    ):
        """
        Args:
            losses: List of loss modules
            weights: Corresponding weights for each loss
            name: Name for the loss module
        """
        super().__init__()
        
        assert len(losses) == len(weights), \
            f"Number of losses ({len(losses)}) must match number of weights ({len(weights)})"
        
        self.losses = nn.ModuleList(losses)
        self.weights = weights
        self.name = name
        
        # Normalize weights to sum to 1
        weight_sum = sum(weights)
        self.normalized_weights = [w / weight_sum for w in weights]
    
    def forward(
        self, 
        pred_density: torch.Tensor, 
        gt_density: torch.Tensor,
        **kwargs
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Args:
            pred_density: Predicted density map
            gt_density: Ground truth density map
            **kwargs: Additional arguments for specific losses
        
        Returns:
            total_loss: Combined loss
            loss_dict: Dictionary of individual loss values
        """
        total_loss = 0.0
        loss_dict = {}
        
        for i, (loss_fn, weight) in enumerate(zip(self.losses, self.weights)):
            # Call loss function with appropriate arguments
            if isinstance(loss_fn, EuclideanLoss):
                # Check if weight_map is provided
                weight_map = kwargs.get('weight_map', None)
                loss_value = loss_fn(pred_density, gt_density, weight_map)
            elif isinstance(loss_fn, CountLoss):
                # Check if pre-computed counts are provided
                pred_count = kwargs.get('pred_count', None)
                gt_count = kwargs.get('gt_count', None)
                loss_value = loss_fn(pred_density, gt_density, pred_count, gt_count)
            elif isinstance(loss_fn, (SSIMLoss, MultiScaleSSIMLoss)):
                loss_value = loss_fn(pred_density, gt_density)
            else:
                # Generic loss function
                loss_value = loss_fn(pred_density, gt_density)
            
            # Weight the loss
            weighted_loss = weight * loss_value
            total_loss += weighted_loss
            
            # Store individual loss
            loss_name = f"loss_{i}" if hasattr(loss_fn, 'name') else loss_fn.__class__.__name__
            loss_dict[loss_name] = loss_value.detach()
            loss_dict[f"{loss_name}_weighted"] = weighted_loss.detach()
        
        loss_dict['total_loss'] = total_loss.detach()
        
        return total_loss, loss_dict
    
    def __repr__(self):
        loss_names = [loss.__class__.__name__ for loss in self.losses]
        return f"{self.name}(losses={loss_names}, weights={self.weights})"


# Factory functions

def create_euclidean_loss(
    reduction: str = 'mean',
    weight: float = 1.0
) -> EuclideanLoss:
    """Factory function for Euclidean loss."""
    return EuclideanLoss(reduction=reduction)

def create_count_loss(
    reduction: str = 'mean',
    weight: float = 1.0
) -> CountLoss:
    """Factory function for count loss."""
    return CountLoss(reduction=reduction)

def create_ssim_loss(
    window_size: int = 11,
    sigma: float = 1.5,
    reduction: str = 'mean',
    weight: float = 1.0
) -> SSIMLoss:
    """Factory function for SSIM loss."""
    return SSIMLoss(window_size=window_size, sigma=sigma, reduction=reduction)

def create_ms_ssim_loss(
    scales: int = 5,
    window_size: int = 11,
    sigma: float = 1.5,
    reduction: str = 'mean',
    weight: float = 1.0
) -> MultiScaleSSIMLoss:
    """Factory function for multi-scale SSIM loss."""
    return MultiScaleSSIMLoss(
        scales=scales,
        window_size=window_size,
        sigma=sigma,
        reduction=reduction
    )

def create_combined_loss(
    loss_configs: List[Dict],
    name: str = "CombinedLoss"
) -> CombinedLoss:
    """
    Create combined loss from configuration list.
    
    Args:
        loss_configs: List of dictionaries with keys:
            - 'type': 'euclidean', 'count', 'ssim', 'ms_ssim'
            - 'weight': weight for this loss
            - Additional kwargs for the specific loss
        name: Name for the combined loss
    
    Returns:
        CombinedLoss instance
    """
    losses = []
    weights = []
    
    for config in loss_configs:
        loss_type = config.get('type', 'euclidean')
        weight = config.get('weight', 1.0)
        
        if loss_type == 'euclidean':
            reduction = config.get('reduction', 'mean')
            loss = create_euclidean_loss(reduction=reduction, weight=weight)
        elif loss_type == 'count':
            reduction = config.get('reduction', 'mean')
            loss = create_count_loss(reduction=reduction, weight=weight)
        elif loss_type == 'ssim':
            window_size = config.get('window_size', 11)
            sigma = config.get('sigma', 1.5)
            reduction = config.get('reduction', 'mean')
            loss = create_ssim_loss(
                window_size=window_size,
                sigma=sigma,
                reduction=reduction,
                weight=weight
            )
        elif loss_type == 'ms_ssim':
            scales = config.get('scales', 5)
            window_size = config.get('window_size', 11)
            sigma = config.get('sigma', 1.5)
            reduction = config.get('reduction', 'mean')
            loss = create_ms_ssim_loss(
                scales=scales,
                window_size=window_size,
                sigma=sigma,
                reduction=reduction,
                weight=weight
            )
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")
        
        losses.append(loss)
        weights.append(weight)
    
    return CombinedLoss(losses, weights, name=name)


# Default loss configurations

DEFAULT_LOSS_CONFIG = [
    {'type': 'euclidean', 'weight': 1.0, 'reduction': 'mean'},
    {'type': 'count', 'weight': 0.1, 'reduction': 'mean'}
]

ENHANCED_LOSS_CONFIG = [
    {'type': 'euclidean', 'weight': 1.0, 'reduction': 'mean'},
    {'type': 'count', 'weight': 0.1, 'reduction': 'mean'},
    {'type': 'ssim', 'weight': 0.5, 'window_size': 11, 'sigma': 1.5}
]


# Test function

def test_losses():
    """Test loss functions."""
    print("Testing Loss Functions...")
    
    # Create test data
    batch_size = 2
    height, width = 64, 64
    
    pred_density = torch.randn(batch_size, 1, height, width)
    gt_density = torch.randn(batch_size, 1, height, width)
    
    # Ensure non-negative for realistic density maps
    pred_density = torch.relu(pred_density)
    gt_density = torch.relu(gt_density)
    
    print(f"Pred density shape: {pred_density.shape}")
    print(f"GT density shape: {gt_density.shape}")
    
    # Test individual losses
    print("\n1. Testing Euclidean Loss:")
    euclidean_loss = EuclideanLoss()
    loss_val = euclidean_loss(pred_density, gt_density)
    print(f"   Euclidean loss: {loss_val.item():.6f}")
    
    print("\n2. Testing Count Loss:")
    count_loss = CountLoss()
    loss_val = count_loss(pred_density, gt_density)
    print(f"   Count loss: {loss_val.item():.6f}")
    
    print("\n3. Testing SSIM Loss:")
    ssim_loss = SSIMLoss()
    loss_val = ssim_loss(pred_density, gt_density)
    print(f"   SSIM loss: {loss_val.item():.6f}")
    
    print("\n4. Testing Multi-Scale SSIM Loss:")
    ms_ssim_loss = MultiScaleSSIMLoss(scales=3)
    loss_val = ms_ssim_loss(pred_density, gt_density)
    print(f"   MS-SSIM loss: {loss_val.item():.6f}")
    
    print("\n5. Testing Combined Loss:")
    combined_loss = create_combined_loss(DEFAULT_LOSS_CONFIG)
    total_loss, loss_dict = combined_loss(pred_density, gt_density)
    print(f"   Total loss: {total_loss.item():.6f}")
    print(f"   Loss dict keys: {list(loss_dict.keys())}")
    
    # Test with weight map
    print("\n6. Testing Euclidean Loss with weight map:")
    weight_map = torch.ones_like(pred_density)
    # Simulate higher weight in center
    center_weight = 2.0
    h, w = height // 2, width // 2
    weight_map[:, :, h-10:h+10, w-10:w+10] = center_weight
    
    loss_val = euclidean_loss(pred_density, gt_density, weight_map)
    print(f"   Weighted Euclidean loss: {loss_val.item():.6f}")
    
    print("\nAll tests passed!")


if __name__ == "__main__":
    test_losses()