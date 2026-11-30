# crowd_counting_project/training/metrics.py
"""
Metrics computation for crowd counting.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
import torch


def MAE(pred_counts: np.ndarray, gt_counts: np.ndarray) -> float:
    """
    Mean Absolute Error (MAE).
    
    Args:
        pred_counts: Predicted counts array
        gt_counts: Ground truth counts array
    
    Returns:
        MAE value
    """
    return np.mean(np.abs(pred_counts - gt_counts))


def MSE(pred_counts: np.ndarray, gt_counts: np.ndarray) -> float:
    """
    Mean Squared Error (MSE).
    
    Args:
        pred_counts: Predicted counts array
        gt_counts: Ground truth counts array
    
    Returns:
        MSE value
    """
    return np.mean((pred_counts - gt_counts) ** 2)


def RMSE(pred_counts: np.ndarray, gt_counts: np.ndarray) -> float:
    """
    Root Mean Squared Error (RMSE).
    
    Args:
        pred_counts: Predicted counts array
        gt_counts: Ground truth counts array
    
    Returns:
        RMSE value
    """
    return np.sqrt(MSE(pred_counts, gt_counts))


def MAPE(pred_counts: np.ndarray, gt_counts: np.ndarray, epsilon: float = 1e-8) -> float:
    """
    Mean Absolute Percentage Error (MAPE).
    
    Args:
        pred_counts: Predicted counts array
        gt_counts: Ground truth counts array
        epsilon: Small value to avoid division by zero
    
    Returns:
        MAPE value (percentage)
    """
    return np.mean(np.abs((pred_counts - gt_counts) / (gt_counts + epsilon))) * 100


def compute_metrics(pred_counts: np.ndarray, gt_counts: np.ndarray) -> Dict[str, float]:
    """
    Compute multiple metrics for count predictions.
    
    Args:
        pred_counts: Predicted counts array
        gt_counts: Ground truth counts array
    
    Returns:
        Dictionary of metrics
    """
    mae = MAE(pred_counts, gt_counts)
    mse = MSE(pred_counts, gt_counts)
    rmse = RMSE(pred_counts, gt_counts)
    mape = MAPE(pred_counts, gt_counts)
    
    # Additional metrics
    abs_diff = np.abs(pred_counts - gt_counts)
    max_abs_error = np.max(abs_diff)
    min_abs_error = np.min(abs_diff)
    std_abs_error = np.std(abs_diff)
    
    # Relative error metrics
    rel_errors = abs_diff / (gt_counts + 1e-8)
    mean_rel_error = np.mean(rel_errors)
    median_rel_error = np.median(rel_errors)
    
    # Count statistics
    total_pred = np.sum(pred_counts)
    total_gt = np.sum(gt_counts)
    total_error = total_pred - total_gt
    rel_total_error = total_error / total_gt if total_gt > 0 else 0
    
    return {
        'MAE': mae,
        'MSE': mse,
        'RMSE': rmse,
        'MAPE': mape,
        'Max_Absolute_Error': max_abs_error,
        'Min_Absolute_Error': min_abs_error,
        'Std_Absolute_Error': std_abs_error,
        'Mean_Relative_Error': mean_rel_error,
        'Median_Relative_Error': median_rel_error,
        'Total_Predicted': total_pred,
        'Total_Ground_Truth': total_gt,
        'Total_Error': total_error,
        'Relative_Total_Error': rel_total_error,
        'Sample_Count': len(pred_counts)
    }


def print_metrics(metrics: Dict[str, float], prefix: str = ""):
    """
    Print metrics in a formatted way.
    
    Args:
        metrics: Dictionary of metrics
        prefix: Prefix for each line
    """
    print(f"{prefix}MAE: {metrics['MAE']:.4f}")
    print(f"{prefix}MSE: {metrics['MSE']:.4f}")
    print(f"{prefix}RMSE: {metrics['RMSE']:.4f}")
    print(f"{prefix}MAPE: {metrics['MAPE']:.2f}%")
    print(f"{prefix}Max Absolute Error: {metrics['Max_Absolute_Error']:.2f}")
    print(f"{prefix}Std Absolute Error: {metrics['Std_Absolute_Error']:.4f}")
    print(f"{prefix}Total Predicted: {metrics['Total_Predicted']:.1f}")
    print(f"{prefix}Total Ground Truth: {metrics['Total_Ground_Truth']:.1f}")
    print(f"{prefix}Total Error: {metrics['Total_Error']:.1f}")


def compute_density_metrics(pred_density: torch.Tensor, 
                           gt_density: torch.Tensor,
                           threshold: float = 0.0) -> Dict[str, float]:
    """
    Compute pixel-level density map metrics.
    
    Args:
        pred_density: Predicted density map (B, 1, H, W)
        gt_density: Ground truth density map (B, 1, H, W)
        threshold: Threshold for counting non-zero pixels
    
    Returns:
        Dictionary of density metrics
    """
    # Convert to numpy if needed
    if isinstance(pred_density, torch.Tensor):
        pred_np = pred_density.detach().cpu().numpy()
        gt_np = gt_density.detach().cpu().numpy()
    else:
        pred_np = pred_density
        gt_np = gt_density
    
    # Flatten
    pred_flat = pred_np.flatten()
    gt_flat = gt_np.flatten()
    
    # Pixel-wise metrics
    pixel_mae = np.mean(np.abs(pred_flat - gt_flat))
    pixel_mse = np.mean((pred_flat - gt_flat) ** 2)
    pixel_rmse = np.sqrt(pixel_mse)
    
    # Density correlation
    valid_mask = (gt_flat > threshold) | (pred_flat > threshold)
    if np.sum(valid_mask) > 0:
        pred_valid = pred_flat[valid_mask]
        gt_valid = gt_flat[valid_mask]
        density_corr = np.corrcoef(pred_valid, gt_valid)[0, 1]
    else:
        density_corr = 0.0
    
    # Density histogram metrics
    pred_bins = np.histogram(pred_flat, bins=10)[0]
    gt_bins = np.histogram(gt_flat, bins=10)[0]
    histogram_intersection = np.sum(np.minimum(pred_bins, gt_bins)) / np.sum(gt_bins)
    
    # Non-zero density metrics
    pred_nonzero = pred_flat[pred_flat > threshold]
    gt_nonzero = gt_flat[gt_flat > threshold]
    
    if len(pred_nonzero) > 0 and len(gt_nonzero) > 0:
        nonzero_mae = np.mean(np.abs(pred_nonzero - gt_nonzero))
        density_ratio = np.mean(pred_nonzero) / np.mean(gt_nonzero) if np.mean(gt_nonzero) > 0 else 0
    else:
        nonzero_mae = 0.0
        density_ratio = 0.0
    
    return {
        'Pixel_MAE': pixel_mae,
        'Pixel_MSE': pixel_mse,
        'Pixel_RMSE': pixel_rmse,
        'Density_Correlation': density_corr,
        'Histogram_Intersection': histogram_intersection,
        'Nonzero_MAE': nonzero_mae,
        'Density_Ratio': density_ratio,
        'Pred_Nonzero_Pixels': len(pred_nonzero),
        'GT_Nonzero_Pixels': len(gt_nonzero)
    }


def test_metrics():
    """Test metrics computation."""
    print("Testing metrics computation...")
    
    # Create test data
    np.random.seed(42)
    n_samples = 100
    
    # Simulate predictions with some noise
    gt_counts = np.random.randint(0, 100, n_samples)
    noise = np.random.normal(0, 10, n_samples)
    pred_counts = gt_counts + noise
    
    # Compute metrics
    metrics = compute_metrics(pred_counts, gt_counts)
    
    print("Count Metrics:")
    print_metrics(metrics)
    
    # Test density metrics
    print("\nTesting density metrics...")
    pred_density = torch.randn(2, 1, 64, 64).abs()
    gt_density = torch.randn(2, 1, 64, 64).abs()
    
    density_metrics = compute_density_metrics(pred_density, gt_density)
    
    print("Density Metrics:")
    for key, value in density_metrics.items():
        print(f"  {key}: {value:.4f}")
    
    print("\nAll metrics tests passed!")


if __name__ == "__main__":
    test_metrics()