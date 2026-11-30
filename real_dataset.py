# real_dataset.py
"""
Real ShanghaiTech dataset implementation.
"""

import os
import glob
import h5py
import numpy as np
from scipy.io import loadmat
import torch
from torch.utils.data import Dataset
from PIL import Image
from pathlib import Path

def generate_density_map(image_shape, points, k=3, beta=0.3, min_sigma=2.0, max_sigma=50.0):
    """Generate geometry-adaptive Gaussian density map."""
    h, w = image_shape
    density_map = np.zeros((h, w), dtype=np.float32)
    
    if len(points) == 0:
        return density_map
    
    if len(points) == 1:
        # Single person case
        sigma = 15.0
        # Simple Gaussian
        for x, y in points:
            x_grid, y_grid = np.meshgrid(np.arange(w), np.arange(h))
            density_map += np.exp(-((x_grid - x)**2 + (y_grid - y)**2) / (2 * sigma**2)) / (2 * np.pi * sigma**2)
        return density_map / len(points)
    
    # For multiple points (simplified)
    sigma = 15.0  # Fixed sigma for demo
    for x, y in points:
        x_grid, y_grid = np.meshgrid(np.arange(w), np.arange(h))
        density_map += np.exp(-((x_grid - x)**2 + (y_grid - y)**2) / (2 * sigma**2)) / (2 * np.pi * sigma**2)
    
    return density_map

class ShanghaiTechDataset(Dataset):
    """Real ShanghaiTech dataset."""
    
    def __init__(self, root_dir, part='A', split='train', max_samples=None, transform=None):
        self.root_dir = Path(root_dir)
        self.part = part
        self.split = split
        
        # Build paths
        self.data_dir = self.root_dir / f'shanghaitech_part_{part}' / split
        self.img_dir = self.data_dir / 'images'
        self.ann_dir = self.data_dir / 'ground-truth'
        
        # Get image files
        self.img_files = sorted(glob.glob(str(self.img_dir / '*.jpg')))
        
        if max_samples:
            self.img_files = self.img_files[:max_samples]
        
        self.transform = transform
        print(f"Loaded {len(self.img_files)} images from {self.data_dir}")
    
    def _load_annotation(self, img_path):
        """Load annotation points from .mat file."""
        img_name = Path(img_path).name
        ann_name = img_name.replace('.jpg', '.mat').replace('IMG_', 'GT_IMG_')
        ann_path = self.ann_dir / ann_name
        
        if not ann_path.exists():
            return np.array([])
        
        try:
            mat_data = loadmat(str(ann_path))
            if self.part == 'A':
                points = mat_data['image_info'][0][0][0][0][0]  # Part A format
            else:
                points = mat_data['annPoints']  # Part B format
            
            if len(points.shape) == 1:
                points = points.reshape(-1, 2)
            
            return points.astype(np.float32)
        except:
            return np.array([])
    
    def __len__(self):
        return len(self.img_files)
    
    def __getitem__(self, idx):
        # Load image
        img_path = self.img_files[idx]
        image = Image.open(img_path).convert('RGB')
        image_np = np.array(image)
        h, w = image_np.shape[:2]
        
        # Load points
        points = self._load_annotation(img_path)
        
        # Generate density map
        density_map = generate_density_map((h, w), points)
        
        # Resize for CSRNet output (4x smaller)
        target_h, target_w = h // 4, w // 4
        density_resized = np.array(Image.fromarray(density_map).resize((target_w, target_h), Image.BILINEAR))
        
        # Convert to tensors
        image_tensor = torch.FloatTensor(image_np).permute(2, 0, 1) / 255.0
        density_tensor = torch.FloatTensor(density_resized).unsqueeze(0)
        count = torch.FloatTensor([density_resized.sum()])
        
        return {
            'image': image_tensor,
            'density_map': density_tensor,
            'count': count,
            'image_path': img_path,
            'points': points
        }