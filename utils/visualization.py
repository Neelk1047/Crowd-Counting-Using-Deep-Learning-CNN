# crowd_counting_project/utils/visualization.py
"""
Visualization utilities for crowd counting.
Includes density map visualization, heatmaps, and result plotting.
"""

import numpy as np
import matplotlib.pyplot as plt
import cv2
import torch
from typing import Optional, Tuple, List, Dict, Any, Union
import matplotlib

# Use non-interactive backend for matplotlib to avoid GUI issues
matplotlib.use('Agg')


def create_heatmap(density_map: np.ndarray, 
                   cmap: str = 'jet',
                   alpha: float = 0.5,
                   normalize: bool = True) -> np.ndarray:
    """
    Create a heatmap visualization from density map.
    
    Args:
        density_map: 2D density map (H, W)
        cmap: Matplotlib colormap name
        alpha: Transparency for overlay
        normalize: Normalize density map to [0, 1]
    
    Returns:
        Heatmap as RGB image (H, W, 3) in uint8 format
    """
    if normalize:
        # Normalize to [0, 1]
        if density_map.max() > 0:
            density_norm = density_map / density_map.max()
        else:
            density_norm = density_map
    else:
        density_norm = density_map
    
    # Apply colormap
    cmap_func = plt.cm.get_cmap(cmap)
    heatmap = cmap_func(density_norm)
    
    # Convert to RGB (remove alpha channel if present)
    heatmap_rgb = (heatmap[..., :3] * 255).astype(np.uint8)
    
    return heatmap_rgb


def create_density_overlay(image: np.ndarray,
                          density_map: np.ndarray,
                          alpha: float = 0.6,
                          cmap: str = 'jet',
                          normalize_density: bool = True) -> np.ndarray:
    """
    Overlay density map on image.
    
    Args:
        image: RGB image (H, W, 3)
        density_map: 2D density map (H, W)
        alpha: Transparency for overlay
        cmap: Colormap for density visualization
        normalize_density: Normalize density map for visualization
    
    Returns:
        Overlay image (H, W, 3) in uint8 format
    """
    # Ensure image is uint8
    if image.dtype != np.uint8:
        if image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)
        else:
            image = image.astype(np.uint8)
    
    # Create heatmap
    heatmap = create_heatmap(density_map, cmap=cmap, normalize=normalize_density)
    
    # Resize heatmap to match image if needed
    if heatmap.shape[:2] != image.shape[:2]:
        heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
    
    # Blend image and heatmap
    overlay = cv2.addWeighted(image, 1 - alpha, heatmap, alpha, 0)
    
    return overlay


def plot_density_comparison(original_image: np.ndarray,
                           ground_truth_density: np.ndarray,
                           predicted_density: np.ndarray,
                           ground_truth_count: Optional[float] = None,
                           predicted_count: Optional[float] = None,
                           save_path: Optional[str] = None,
                           figsize: Tuple[int, int] = (15, 5)) -> plt.Figure:
    """
    Plot comparison between original image, ground truth density, and predicted density.
    
    Args:
        original_image: Original RGB image
        ground_truth_density: Ground truth density map
        predicted_density: Predicted density map
        ground_truth_count: Ground truth count
        predicted_count: Predicted count
        save_path: Path to save figure (optional)
        figsize: Figure size
    
    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(1, 4, figsize=figsize)
    
    # Plot original image
    axes[0].imshow(original_image)
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    # Plot ground truth density
    im1 = axes[1].imshow(ground_truth_density, cmap='jet')
    axes[1].set_title(f'Ground Truth Density\nCount: {ground_truth_count:.1f}' 
                     if ground_truth_count is not None else 'Ground Truth Density')
    axes[1].axis('off')
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    
    # Plot predicted density
    im2 = axes[2].imshow(predicted_density, cmap='jet')
    axes[2].set_title(f'Predicted Density\nCount: {predicted_count:.1f}' 
                     if predicted_count is not None else 'Predicted Density')
    axes[2].axis('off')
    plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)
    
    # Plot overlay
    overlay = create_density_overlay(original_image, predicted_density, alpha=0.6)
    axes[3].imshow(overlay)
    axes[3].set_title('Predicted Density Overlay')
    axes[3].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_point_locations(image: np.ndarray,
                        points: np.ndarray,
                        point_size: int = 3,
                        point_color: str = 'red',
                        save_path: Optional[str] = None) -> plt.Figure:
    """
    Plot point annotations on image.
    
    Args:
        image: RGB image
        points: Nx2 array of (x, y) coordinates
        point_size: Size of points
        point_color: Color of points
        save_path: Path to save figure
    
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    ax.imshow(image)
    
    if len(points) > 0:
        # Plot points
        ax.scatter(points[:, 0], points[:, 1], 
                  s=point_size, c=point_color, marker='o', 
                  edgecolors='white', linewidths=0.5)
        
        # Add count text
        ax.text(0.05, 0.95, f'Count: {len(points)}', 
               transform=ax.transAxes, fontsize=12,
               verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    ax.set_title(f'Point Annotations ({len(points)} points)')
    ax.axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_training_history(train_losses: List[float],
                         val_mae: List[float],
                         val_mse: List[float],
                         save_path: Optional[str] = None) -> plt.Figure:
    """
    Plot training history curves.
    
    Args:
        train_losses: List of training losses
        val_mae: List of validation MAE values
        val_mse: List of validation MSE values
        save_path: Path to save figure
    
    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    epochs = range(1, len(train_losses) + 1)
    
    # Plot training loss
    axes[0].plot(epochs, train_losses, 'b-', linewidth=2, label='Training Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training Loss')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    
    # Plot validation MAE
    axes[1].plot(epochs, val_mae, 'r-', linewidth=2, label='Validation MAE')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('MAE')
    axes[1].set_title('Validation MAE')
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    
    # Plot validation MSE
    axes[2].plot(epochs, val_mse, 'g-', linewidth=2, label='Validation MSE')
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('MSE')
    axes[2].set_title('Validation MSE')
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_count_scatter(ground_truth_counts: np.ndarray,
                      predicted_counts: np.ndarray,
                      save_path: Optional[str] = None) -> plt.Figure:
    """
    Create scatter plot of predicted vs ground truth counts.
    
    Args:
        ground_truth_counts: Array of ground truth counts
        predicted_counts: Array of predicted counts
        save_path: Path to save figure
    
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Scatter plot
    ax.scatter(ground_truth_counts, predicted_counts, 
              alpha=0.6, s=30, edgecolors='k', linewidths=0.5)
    
    # Perfect prediction line (y = x)
    max_count = max(ground_truth_counts.max(), predicted_counts.max())
    ax.plot([0, max_count], [0, max_count], 'r--', linewidth=2, label='Perfect Prediction')
    
    # Calculate metrics
    mae = np.mean(np.abs(predicted_counts - ground_truth_counts))
    mse = np.mean((predicted_counts - ground_truth_counts) ** 2)
    rmse = np.sqrt(mse)
    
    # Add metrics text
    metrics_text = f'MAE: {mae:.2f}\nMSE: {mse:.2f}\nRMSE: {rmse:.2f}'
    ax.text(0.05, 0.95, metrics_text, transform=ax.transAxes, fontsize=12,
           verticalalignment='top',
           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    ax.set_xlabel('Ground Truth Count')
    ax.set_ylabel('Predicted Count')
    ax.set_title('Count Prediction Scatter Plot')
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_aspect('equal', adjustable='box')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def create_count_histogram(counts: np.ndarray,
                          bins: int = 30,
                          title: str = 'Count Distribution',
                          save_path: Optional[str] = None) -> plt.Figure:
    """
    Create histogram of count distribution.
    
    Args:
        counts: Array of counts
        bins: Number of histogram bins
        title: Plot title
        save_path: Path to save figure
    
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Create histogram
    ax.hist(counts, bins=bins, alpha=0.7, color='steelblue', edgecolor='black')
    
    # Add statistics
    mean_count = np.mean(counts)
    median_count = np.median(counts)
    std_count = np.std(counts)
    
    stats_text = f'Mean: {mean_count:.1f}\nMedian: {median_count:.1f}\nStd: {std_count:.1f}'
    ax.text(0.95, 0.95, stats_text, transform=ax.transAxes, fontsize=12,
           verticalalignment='top', horizontalalignment='right',
           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    ax.set_xlabel('Count')
    ax.set_ylabel('Frequency')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def visualize_batch(images: torch.Tensor,
                   density_maps: torch.Tensor,
                   predictions: Optional[torch.Tensor] = None,
                   max_images: int = 4,
                   save_path: Optional[str] = None) -> plt.Figure:
    """
    Visualize a batch of images with ground truth and predicted density maps.
    
    Args:
        images: Batch of images (B, C, H, W)
        density_maps: Batch of ground truth density maps (B, 1, H, W)
        predictions: Batch of predicted density maps (B, 1, H, W)
        max_images: Maximum number of images to visualize
        save_path: Path to save figure
    
    Returns:
        Matplotlib figure
    """
    batch_size = min(images.shape[0], max_images)
    
    # Determine number of columns based on whether we have predictions
    ncols = 2 if predictions is None else 3
    fig, axes = plt.subplots(batch_size, ncols, figsize=(ncols * 5, batch_size * 4))
    
    if batch_size == 1:
        axes = axes.reshape(1, -1)
    
    # Convert tensors to numpy
    images_np = images.cpu().numpy().transpose(0, 2, 3, 1)  # (B, H, W, C)
    density_np = density_maps.cpu().numpy().squeeze(1)  # (B, H, W)
    
    if predictions is not None:
        pred_np = predictions.cpu().numpy().squeeze(1)  # (B, H, W)
    
    for i in range(batch_size):
        img_idx = i
        
        # Original image
        img = (images_np[img_idx] * 255).astype(np.uint8)
        axes[i, 0].imshow(img)
        axes[i, 0].set_title(f'Image {img_idx + 1}')
        axes[i, 0].axis('off')
        
        # Ground truth density
        gt_density = density_np[img_idx]
        gt_count = gt_density.sum()
        im1 = axes[i, 1].imshow(gt_density, cmap='jet')
        axes[i, 1].set_title(f'GT Density\nCount: {gt_count:.1f}')
        axes[i, 1].axis('off')
        
        if predictions is not None:
            # Predicted density
            pred_density = pred_np[img_idx]
            pred_count = pred_density.sum()
            im2 = axes[i, 2].imshow(pred_density, cmap='jet')
            axes[i, 2].set_title(f'Pred Density\nCount: {pred_count:.1f}')
            axes[i, 2].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def save_visualization_grid(results: List[Dict[str, Any]],
                           grid_size: Tuple[int, int] = (3, 3),
                           save_path: str = 'visualization_grid.png'):
    """
    Save a grid of visualizations.
    
    Args:
        results: List of dictionaries containing:
            - 'image': Original image
            - 'ground_truth_density': GT density map
            - 'predicted_density': Predicted density map
            - 'ground_truth_count': GT count
            - 'predicted_count': Predicted count
        grid_size: (rows, columns) for the grid
        save_path: Path to save the grid
    """
    n_rows, n_cols = grid_size
    n_total = n_rows * n_cols
    n_results = min(len(results), n_total)
    
    fig, axes = plt.subplots(n_rows, n_cols * 3, figsize=(n_cols * 9, n_rows * 3))
    
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    
    for idx in range(n_results):
        row = idx // n_cols
        col = idx % n_cols
        
        result = results[idx]
        img = result['image']
        gt_density = result['ground_truth_density']
        pred_density = result['predicted_density']
        gt_count = result['ground_truth_count']
        pred_count = result['predicted_count']
        
        # Image
        axes[row, col * 3].imshow(img)
        axes[row, col * 3].set_title(f'Sample {idx + 1}')
        axes[row, col * 3].axis('off')
        
        # GT Density
        axes[row, col * 3 + 1].imshow(gt_density, cmap='jet')
        axes[row, col * 3 + 1].set_title(f'GT: {gt_count:.1f}')
        axes[row, col * 3 + 1].axis('off')
        
        # Predicted Density
        axes[row, col * 3 + 2].imshow(pred_density, cmap='jet')
        axes[row, col * 3 + 2].set_title(f'Pred: {pred_count:.1f}')
        axes[row, col * 3 + 2].axis('off')
    
    # Hide empty subplots
    for idx in range(n_results, n_total):
        row = idx // n_cols
        col = idx % n_cols
        for k in range(3):
            axes[row, col * 3 + k].axis('off')
            axes[row, col * 3 + k].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def create_error_visualization(image: np.ndarray,
                              ground_truth_density: np.ndarray,
                              predicted_density: np.ndarray,
                              error_type: str = 'absolute',
                              save_path: Optional[str] = None) -> plt.Figure:
    """
    Create error visualization between ground truth and predicted density maps.
    
    Args:
        image: Original image
        ground_truth_density: Ground truth density map
        predicted_density: Predicted density map
        error_type: 'absolute' or 'relative' error
        save_path: Path to save figure
    
    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Calculate error
    if error_type == 'absolute':
        error = np.abs(predicted_density - ground_truth_density)
        error_title = 'Absolute Error'
    else:  # relative
        with np.errstate(divide='ignore', invalid='ignore'):
            error = np.abs(predicted_density - ground_truth_density) / (ground_truth_density + 1e-8)
        error_title = 'Relative Error'
    
    gt_count = ground_truth_density.sum()
    pred_count = predicted_density.sum()
    
    # Original image
    axes[0, 0].imshow(image)
    axes[0, 0].set_title('Original Image')
    axes[0, 0].axis('off')
    
    # Ground truth density
    im1 = axes[0, 1].imshow(ground_truth_density, cmap='jet')
    axes[0, 1].set_title(f'Ground Truth\nCount: {gt_count:.1f}')
    axes[0, 1].axis('off')
    plt.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)
    
    # Predicted density
    im2 = axes[0, 2].imshow(predicted_density, cmap='jet')
    axes[0, 2].set_title(f'Predicted\nCount: {pred_count:.1f}')
    axes[0, 2].axis('off')
    plt.colorbar(im2, ax=axes[0, 2], fraction=0.046, pad=0.04)
    
    # Error map
    im3 = axes[1, 0].imshow(error, cmap='hot')
    axes[1, 0].set_title(f'{error_title}\nTotal: {error.sum():.2f}')
    axes[1, 0].axis('off')
    plt.colorbar(im3, ax=axes[1, 0], fraction=0.046, pad=0.04)
    
    # Count difference visualization
    count_diff = predicted_density - ground_truth_density
    im4 = axes[1, 1].imshow(count_diff, cmap='coolwarm', vmin=-1, vmax=1)
    axes[1, 1].set_title(f'Count Difference\nTotal: {pred_count - gt_count:.1f}')
    axes[1, 1].axis('off')
    plt.colorbar(im4, ax=axes[1, 1], fraction=0.046, pad=0.04)
    
    # Overlay with error highlighting
    overlay = image.copy()
    # Highlight areas with high error
    error_mask = error > error.mean() + error.std()
    overlay[error_mask] = [255, 0, 0]  # Red highlight
    
    axes[1, 2].imshow(overlay)
    axes[1, 2].set_title('Error Highlight (Red)')
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


# Test function
def test_visualization():
    """Test visualization functions."""
    print("Testing visualization functions...")
    
    # Create dummy data
    img = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    density = np.random.rand(256, 256)
    points = np.random.randint(0, 256, (50, 2))
    
    # Test heatmap
    heatmap = create_heatmap(density)
    print(f"Heatmap shape: {heatmap.shape}, dtype: {heatmap.dtype}")
    
    # Test overlay
    overlay = create_density_overlay(img, density)
    print(f"Overlay shape: {overlay.shape}, dtype: {overlay.dtype}")
    
    # Test plot functions (create but don't display)
    fig = plot_point_locations(img, points)
    plt.close(fig)
    
    # Test with torch tensors
    images_torch = torch.randn(2, 3, 256, 256)
    density_torch = torch.randn(2, 1, 256, 256)
    
    fig = visualize_batch(images_torch, density_torch)
    plt.close(fig)
    
    print("All visualization tests passed!")


if __name__ == "__main__":
    test_visualization()