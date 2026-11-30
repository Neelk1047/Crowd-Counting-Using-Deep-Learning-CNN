# crowd_counting_project/utils/seed.py
"""
Utilities for setting random seeds for reproducibility.
"""

import random
import numpy as np
import torch
import os


def set_seed(seed: int = 42, deterministic: bool = True):
    """
    Set random seed for reproducibility.
    
    Args:
        seed: Random seed value
        deterministic: Whether to use deterministic algorithms in PyTorch
    """
    # Python random
    random.seed(seed)
    
    # Numpy
    np.random.seed(seed)
    
    # PyTorch
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # For multi-GPU
    
    # Set deterministic algorithms if requested
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    # Environment variables for additional reproducibility
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    
    print(f"Random seed set to {seed}")
    if deterministic:
        print("Deterministic algorithms enabled")


def seed_worker(worker_id: int):
    """
    Worker initialization function for DataLoader with seeded RNG.
    
    Args:
        worker_id: Worker ID
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_dataloader_seed_generator(seed: int = 42):
    """
    Get a seed generator for DataLoader workers.
    
    Args:
        seed: Base seed
    
    Returns:
        Generator for worker seeds
    """
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def test_seed():
    """Test seed setting functionality."""
    print("Testing seed setting...")
    
    # Set seed
    set_seed(42)
    
    # Generate some random numbers
    python_random = random.random()
    numpy_random = np.random.rand()
    torch_random = torch.rand(1).item()
    
    print(f"Python random: {python_random:.6f}")
    print(f"Numpy random: {numpy_random:.6f}")
    print(f"PyTorch random: {torch_random:.6f}")
    
    # Set seed again and generate same numbers
    set_seed(42)
    
    python_random2 = random.random()
    numpy_random2 = np.random.rand()
    torch_random2 = torch.rand(1).item()
    
    print(f"Python random after reset: {python_random2:.6f}")
    print(f"Numpy random after reset: {numpy_random2:.6f}")
    print(f"PyTorch random after reset: {torch_random2:.6f}")
    
    # Check reproducibility
    assert abs(python_random - python_random2) < 1e-10, "Python random not reproducible!"
    assert abs(numpy_random - numpy_random2) < 1e-10, "Numpy random not reproducible!"
    assert abs(torch_random - torch_random2) < 1e-10, "PyTorch random not reproducible!"
    
    print("\nAll seed tests passed! Random numbers are reproducible.")


if __name__ == "__main__":
    test_seed()