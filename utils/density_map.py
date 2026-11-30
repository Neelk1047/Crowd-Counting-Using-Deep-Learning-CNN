# crowd_counting_project/utils/density_map.py
"""
Density map generation for crowd counting.
Geometry-adaptive Gaussian kernel with k-nearest neighbors.
"""

import numpy as np
from scipy.spatial import KDTree
from scipy.ndimage import gaussian_filter
import warnings
from typing import Tuple, Optional

# Constants
MIN_SIGMA = 2.0
MAX_SIGMA = 50.0
DEFAULT_SIGMA = 15.0
K_NEIGHBORS = 3
BETA = 0.3  # Sigma scaling factor


def generate_density_map(
    image_shape: Tuple[int, int],
    points: np.ndarray,
    min_sigma: float = MIN_SIGMA,
    max_sigma: float = MAX_SIGMA,
    k_neighbors: int = K_NEIGHBORS,
    beta: float = BETA,
    default_sigma: float = DEFAULT_SIGMA,
    use_geometry_adaptive: bool = True,
) -> np.ndarray:
    """
    Generate density map using geometry-adaptive Gaussian kernels.
    
    Args:
        image_shape: (height, width) of the output density map
        points: Nx2 array of (x, y) coordinates (0-indexed)
        min_sigma: Minimum sigma value
        max_sigma: Maximum sigma value
        k_neighbors: Number of nearest neighbors for sigma calculation
        beta: Scaling factor for sigma (sigma = beta * mean_distance)
        default_sigma: Sigma for single person case
        use_geometry_adaptive: Use geometry-adaptive sigma if True
    
    Returns:
        density_map: 2D numpy array with shape (height, width)
    """
    density_map = np.zeros(image_shape, dtype=np.float32)
    h, w = image_shape
    
    if len(points) == 0:
        return density_map
    
    # Create binary head map
    head_map = np.zeros((h, w), dtype=np.float32)
    
    # Ensure points are within image boundaries
    points = np.clip(points, 0, [w - 1, h - 1])
    
    # Round to nearest integer for binary map
    int_points = np.round(points).astype(int)
    
    # Mark head positions
    for x, y in int_points:
        if 0 <= x < w and 0 <= y < h:
            head_map[y, x] = 1.0
    
    if len(points) == 1:
        # Single person case
        sigma = default_sigma
        density_map = gaussian_filter(head_map, sigma, mode='constant')
        # Normalize to ensure integral equals 1
        density_map = density_map / np.sum(density_map)
        return density_map
    
    if not use_geometry_adaptive:
        # Fixed sigma approach
        sigma = default_sigma
        density_map = gaussian_filter(head_map, sigma, mode='constant')
        # Normalize to ensure integral equals number of points
        current_sum = np.sum(density_map)
        if current_sum > 0:
            density_map = density_map * len(points) / current_sum
        return density_map
    
    # Geometry-adaptive sigma calculation using k-nearest neighbors
    sigmas = _calculate_adaptive_sigmas(
        points, k_neighbors, beta, min_sigma, max_sigma
    )
    
    # Generate density map with adaptive Gaussian kernels
    for (x, y), sigma in zip(points, sigmas):
        density_map += _create_gaussian_kernel_at_point(
            x, y, sigma, h, w
        )
    
    # Verify integral equals number of points
    total = np.sum(density_map)
    if total > 0:
        # Small numerical errors can occur, renormalize
        density_map = density_map * len(points) / total
    
    return density_map


def _calculate_adaptive_sigmas(
    points: np.ndarray,
    k_neighbors: int,
    beta: float,
    min_sigma: float,
    max_sigma: float,
) -> np.ndarray:
    """
    Calculate adaptive sigma for each point based on k-nearest neighbors.
    
    Args:
        points: Nx2 array of (x, y) coordinates
        k_neighbors: Number of nearest neighbors
        beta: Scaling factor
        min_sigma: Minimum sigma value
        max_sigma: Maximum sigma value
    
    Returns:
        sigmas: Array of sigma values for each point
    """
    n_points = len(points)
    
    if n_points <= 1:
        return np.array([DEFAULT_SIGMA])
    
    # Use min(k_neighbors, n_points-1) to avoid requesting more neighbors than available
    effective_k = min(k_neighbors, n_points - 1)
    
    # Build KD-tree for efficient nearest neighbor search
    kdtree = KDTree(points)
    
    # Query for nearest neighbors (excluding self)
    distances, _ = kdtree.query(points, k=effective_k + 1)
    
    # Remove self-distance (first column)
    neighbor_distances = distances[:, 1:]
    
    # Calculate mean distance to k nearest neighbors
    mean_distances = np.mean(neighbor_distances, axis=1)
    
    # Sigma = beta * mean distance
    sigmas = beta * mean_distances
    
    # Handle very sparse cases (large distances) by clamping
    sigmas = np.clip(sigmas, min_sigma, max_sigma)
    
    return sigmas


def _create_gaussian_kernel_at_point(
    x: float,
    y: float,
    sigma: float,
    height: int,
    width: int,
    truncate: float = 4.0,
) -> np.ndarray:
    """
    Create a Gaussian kernel centered at (x, y).
    
    Args:
        x, y: Center coordinates (0-indexed)
        sigma: Standard deviation of Gaussian
        height, width: Output dimensions
        truncate: Truncate the Gaussian at this many standard deviations
    
    Returns:
        kernel: 2D Gaussian kernel
    """
    # Calculate kernel size based on sigma
    radius = int(np.ceil(sigma * truncate))
    
    # Create meshgrid for kernel
    x_range = np.arange(-radius, radius + 1)
    y_range = np.arange(-radius, radius + 1)
    xx, yy = np.meshgrid(x_range, y_range)
    
    # Calculate Gaussian
    kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    kernel = kernel / (2 * np.pi * sigma**2)
    
    # Calculate where to place the kernel in the full image
    x_center = int(round(x))
    y_center = int(round(y))
    
    # Calculate slices
    x_start = max(0, x_center - radius)
    x_end = min(width, x_center + radius + 1)
    y_start = max(0, y_center - radius)
    y_end = min(height, y_center + radius + 1)
    
    # Calculate corresponding kernel slices
    kx_start = max(0, radius - x_center)
    kx_end = min(2 * radius + 1, radius + width - x_center)
    ky_start = max(0, radius - y_center)
    ky_end = min(2 * radius + 1, radius + height - y_center)
    
    # Create output and place kernel
    output = np.zeros((height, width), dtype=np.float32)
    
    # Only place kernel if slices are valid
    if (kx_end > kx_start) and (ky_end > ky_start):
        output[y_start:y_end, x_start:x_end] = kernel[
            ky_start:ky_end, kx_start:kx_end
        ]
    
    return output


def test_density_map_integral() -> None:
    """Test function to verify density map integral equals point count."""
    import matplotlib.pyplot as plt
    
    # Test case 1: Single point
    print("Test 1: Single point")
    points = np.array([[100, 100]])
    density = generate_density_map((200, 300), points)
    integral = np.sum(density)
    print(f"  Points: 1, Integral: {integral:.6f}, Match: {abs(integral - 1) < 0.01}")
    
    # Test case 2: Multiple points
    print("\nTest 2: Multiple points")
    points = np.array([[50, 50], [150, 100], [80, 180]])
    density = generate_density_map((200, 300), points)
    integral = np.sum(density)
    print(f"  Points: {len(points)}, Integral: {integral:.6f}, "
          f"Match: {abs(integral - len(points)) < 0.01}")
    
    # Test case 3: Dense cluster
    print("\nTest 3: Dense cluster")
    points = np.random.randint(0, 200, (20, 2))
    density = generate_density_map((200, 300), points)
    integral = np.sum(density)
    print(f"  Points: {len(points)}, Integral: {integral:.6f}, "
          f"Match: {abs(integral - len(points)) < 0.01}")
    
    # Test case 4: Empty image
    print("\nTest 4: Empty image")
    points = np.zeros((0, 2))
    density = generate_density_map((200, 300), points)
    integral = np.sum(density)
    print(f"  Points: 0, Integral: {integral:.6f}, Match: {integral == 0}")
    
    print("\nAll tests completed.")


if __name__ == "__main__":
    # Run tests when executed directly
    test_density_map_integral()