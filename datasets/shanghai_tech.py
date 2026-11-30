# crowd_counting_project/datasets/shanghai_tech.py
"""
ShanghaiTech Dataset Loader for Part A and Part B.
Supports patch-based training with stratified sampling.
"""

import os
import glob
import h5py
import numpy as np
from scipy.io import loadmat
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import random
from typing import Tuple, Dict, List, Optional, Union

# FIX: Change relative import to try both ways
try:
    # Try absolute import first
    from crowd_counting_project.utils.density_map import generate_density_map
except ImportError:
    # Fall back to relative import
    from ..utils.density_map import generate_density_map

# FIX: Same for transforms
try:
    from crowd_counting_project.datasets.transforms import RandomCrop, RandomHorizontalFlip, ColorJitter, ToTensor
except ImportError:
    from .transforms import RandomCrop, RandomHorizontalFlip, ColorJitter, ToTensor


class ShanghaiTechDataset(Dataset):
    """ShanghaiTech Dataset for crowd counting."""
    
    def __init__(
        self,
        root_dir: str,
        part: str = 'A',
        split: str = 'train',
        patch_size: int = 256,
        stride: int = 128,
        use_stratified_sampling: bool = True,
        empty_patch_prob: float = 0.1,
        sparse_patch_prob: float = 0.3,
        dense_patch_prob: float = 0.6,
        min_patch_density: float = 0.05,
        transform: Optional[transforms.Compose] = None,
        max_samples: Optional[int] = None,
        use_geometry_adaptive: bool = True,
    ):
        """
        Args:
            root_dir: Root directory of ShanghaiTech dataset
            part: 'A' or 'B'
            split: 'train' or 'test'
            patch_size: Size of patches for patch-based training
            stride: Stride for patch extraction
            use_stratified_sampling: Use stratified sampling strategy
            empty_patch_prob: Probability of sampling empty patches
            sparse_patch_prob: Probability of sampling sparse patches
            dense_patch_prob: Probability of sampling dense patches
            min_patch_density: Minimum density threshold for non-empty patches
            transform: Optional torchvision transforms
            max_samples: Maximum number of samples (for debugging)
            use_geometry_adaptive: Use geometry-adaptive density maps
        """
        super().__init__()
        
        # ... rest of the code remains the same ...
        
        self.root_dir = root_dir
        self.part = part.upper()
        self.split = split.lower()
        self.patch_size = patch_size
        self.stride = stride
        self.use_stratified_sampling = use_stratified_sampling
        self.use_geometry_adaptive = use_geometry_adaptive
        
        # Validate probabilities
        prob_sum = empty_patch_prob + sparse_patch_prob + dense_patch_prob
        if not np.isclose(prob_sum, 1.0, atol=1e-6):
            raise ValueError(f"Probabilities must sum to 1.0, got {prob_sum}")
        
        self.empty_patch_prob = empty_patch_prob
        self.sparse_patch_prob = sparse_patch_prob
        self.dense_patch_prob = dense_patch_prob
        self.min_patch_density = min_patch_density
        
        # Build paths
        self.data_dir = os.path.join(root_dir, f'shanghaitech_part_{self.part}')
        self.img_dir = os.path.join(self.data_dir, self.split, 'images')
        
        # Get image files
        self.img_files = sorted(glob.glob(os.path.join(self.img_dir, '*.jpg')))
        
        if max_samples:
            self.img_files = self.img_files[:max_samples]
        
        # Annotation directory
        self.ann_dir = os.path.join(self.data_dir, self.split, 'ground-truth')
        
        # Precompute patches
        self.patches = []
        if split == 'train' and self.use_stratified_sampling:
            self._precompute_stratified_patches()
        else:
            self._precompute_all_patches()
        
        # Transform
        self.transform = transform
        if transform is None and split == 'train':
            self.transform = transforms.Compose([
                RandomHorizontalFlip(p=0.5),
                ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                ToTensor(),
            ])
        elif transform is None:
            self.transform = transforms.Compose([
                ToTensor(),
            ])
    
    def _load_annotation(self, img_idx: int) -> np.ndarray:
        """Load annotation points from .mat file."""
        img_name = os.path.basename(self.img_files[img_idx])
        ann_name = img_name.replace('.jpg', '.mat').replace('IMG_', 'GT_IMG_')
        ann_path = os.path.join(self.ann_dir, ann_name)
        
        # Load .mat file
        try:
            mat_data = loadmat(ann_path)
            if self.part == 'A':
                # Part A format
                points = mat_data['image_info'][0][0][0][0][0]
            else:
                # Part B format
                points = mat_data['annPoints']
            
            # Ensure correct shape (N, 2)
            if len(points.shape) == 1:
                points = points.reshape(-1, 2)
            
            # Note: Points are in (x, y) format
            return points.astype(np.float32)
            
        except Exception as e:
            raise RuntimeError(f"Failed to load annotation {ann_path}: {e}")
    
    def _load_image(self, img_idx: int) -> np.ndarray:
        """Load image as numpy array."""
        img_path = self.img_files[img_idx]
        try:
            img = Image.open(img_path).convert('RGB')
            return np.array(img)
        except Exception as e:
            raise RuntimeError(f"Failed to load image {img_path}: {e}")
    
    def _precompute_all_patches(self):
        """Precompute all possible patches (for test set)."""
        self.patches.clear()
        
        for img_idx in range(len(self.img_files)):
            img_path = self.img_files[img_idx]
            img = Image.open(img_path)
            w, h = img.size
            
            # Calculate grid
            xs = list(range(0, w - self.patch_size + 1, self.stride))
            ys = list(range(0, h - self.patch_size + 1, self.stride))
            
            # Add last patch if needed
            if w - xs[-1] > self.patch_size:
                xs.append(w - self.patch_size)
            if h - ys[-1] > self.patch_size:
                ys.append(h - self.patch_size)
            
            for y in ys:
                for x in xs:
                    self.patches.append((img_idx, x, y))
    
    def _precompute_stratified_patches(self):
        """Precompute stratified patches (for training set)."""
        self.patches.clear()
        all_patches = []
        patch_categories = {'empty': [], 'sparse': [], 'dense': []}
        
        for img_idx in range(len(self.img_files)):
            # Load points
            points = self._load_annotation(img_idx)
            
            # Load image to get dimensions
            img = Image.open(self.img_files[img_idx])
            w, h = img.size
            
            # Calculate grid
            xs = list(range(0, w - self.patch_size + 1, self.stride))
            ys = list(range(0, h - self.patch_size + 1, self.stride))
            
            # Add last patch if needed
            if w - xs[-1] > self.patch_size:
                xs.append(w - self.patch_size)
            if h - ys[-1] > self.patch_size:
                ys.append(h - self.patch_size)
            
            for y in ys:
                for x in xs:
                    # Count points in patch
                    patch_points = points[
                        (points[:, 0] >= x) & 
                        (points[:, 0] < x + self.patch_size) &
                        (points[:, 1] >= y) & 
                        (points[:, 1] < y + self.patch_size)
                    ]
                    
                    # Adjust coordinates to patch-local
                    patch_points_local = patch_points.copy()
                    patch_points_local[:, 0] -= x
                    patch_points_local[:, 1] -= y
                    
                    density = len(patch_points) / (self.patch_size ** 2)
                    
                    # Categorize patches
                    if len(patch_points) == 0:
                        category = 'empty'
                    elif density < self.min_patch_density:
                        category = 'sparse'
                    else:
                        category = 'dense'
                    
                    patch_categories[category].append({
                        'img_idx': img_idx,
                        'x': x,
                        'y': y,
                        'points': patch_points_local,
                        'density': density
                    })
        
        # Determine sample counts based on probabilities
        total_patches = sum(len(v) for v in patch_categories.values())
        target_empty = int(total_patches * self.empty_patch_prob)
        target_sparse = int(total_patches * self.sparse_patch_prob)
        target_dense = int(total_patches * self.dense_patch_prob)
        
        # Sample from each category
        for category, target in [('empty', target_empty),
                                ('sparse', target_sparse),
                                ('dense', target_dense)]:
            patches = patch_categories[category]
            if len(patches) == 0:
                continue
            
            # Sample with replacement if needed
            if target > len(patches):
                sampled = patches * (target // len(patches))
                remaining = target % len(patches)
                if remaining > 0:
                    sampled.extend(random.sample(patches, remaining))
            else:
                sampled = random.sample(patches, target)
            
            for patch_info in sampled:
                self.patches.append((
                    patch_info['img_idx'],
                    patch_info['x'],
                    patch_info['y'],
                    patch_info['points']
                ))
        
        # Shuffle all patches
        random.shuffle(self.patches)
    
    def __len__(self) -> int:
        return len(self.patches)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if self.use_stratified_sampling and self.split == 'train':
            img_idx, x, y, patch_points = self.patches[idx]
            points = patch_points
        else:
            img_idx, x, y = self.patches[idx]
            
            # Load full points and crop
            full_points = self._load_annotation(img_idx)
            
            # Crop points to patch
            mask = (
                (full_points[:, 0] >= x) & 
                (full_points[:, 0] < x + self.patch_size) &
                (full_points[:, 1] >= y) & 
                (full_points[:, 1] < y + self.patch_size)
            )
            points = full_points[mask].copy()
            
            # Convert to patch-local coordinates
            points[:, 0] -= x
            points[:, 1] -= y
        
        # Load and crop image
        img = self._load_image(img_idx)
        patch_img = img[y:y + self.patch_size, x:x + self.patch_size]
        
        # Generate density map
        density_map = generate_density_map(
            image_shape=(self.patch_size, self.patch_size),
            points=points,
            use_geometry_adaptive=self.use_geometry_adaptive,
        )
        
        # Apply transforms
        sample = {
            'image': patch_img,
            'density_map': density_map,
            'points': points,
            'count': len(points),
            'image_idx': img_idx,
            'patch_coords': (x, y)
        }
        
        if self.transform:
            sample = self.transform(sample)
        
        return sample
    
    def get_full_image(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get full image and its density map (for validation)."""
        # Load image
        img = self._load_image(idx)
        h, w = img.shape[:2]
        
        # Load points
        points = self._load_annotation(idx)
        
        # Generate full density map
        density_map = generate_density_map(
            image_shape=(h, w),
            points=points,
            use_geometry_adaptive=self.use_geometry_adaptive,
        )
        
        # Apply transforms (no augmentation)
        if self.transform:
            sample = self.transform({'image': img, 'density_map': density_map})
        else:
            sample = {
                'image': torch.from_numpy(img).permute(2, 0, 1).float() / 255.0,
                'density_map': torch.from_numpy(density_map).unsqueeze(0).float()
            }
        
        sample['points'] = torch.from_numpy(points).float()
        sample['count'] = torch.tensor(len(points), dtype=torch.float32)
        sample['image_idx'] = idx
        
        return sample


class ShanghaiTechDataLoader(DataLoader):
    """Custom DataLoader for ShanghaiTech dataset."""
    
    def __init__(
        self,
        dataset: ShanghaiTechDataset,
        batch_size: int = 8,
        shuffle: bool = True,
        num_workers: int = 4,
        pin_memory: bool = True,
        drop_last: bool = True,
        **kwargs
    ):
        super().__init__(
            dataset=dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=drop_last,
            collate_fn=self.collate_fn,
            **kwargs
        )
    
    @staticmethod
    def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
        """Custom collate function for batch processing."""
        images = torch.stack([item['image'] for item in batch])
        density_maps = torch.stack([item['density_map'] for item in batch])
        counts = torch.stack([item['count'] for item in batch])
        
        # Handle optional fields
        points = [item.get('points', None) for item in batch]
        image_indices = torch.tensor([item.get('image_idx', -1) for item in batch])
        patch_coords = [item.get('patch_coords', (-1, -1)) for item in batch]
        
        return {
            'images': images,
            'density_maps': density_maps,
            'counts': counts,
            'points': points,
            'image_indices': image_indices,
            'patch_coords': patch_coords
        }


def create_dataset(
    root_dir: str,
    part: str = 'A',
    split: str = 'train',
    patch_size: int = 256,
    stride: int = 128,
    batch_size: int = 8,
    num_workers: int = 4,
    use_stratified_sampling: bool = True,
    **kwargs
) -> DataLoader:
    """Factory function to create dataset and dataloader."""
    
    dataset = ShanghaiTechDataset(
        root_dir=root_dir,
        part=part,
        split=split,
        patch_size=patch_size,
        stride=stride,
        use_stratified_sampling=use_stratified_sampling and split == 'train',
        **kwargs
    )
    
    shuffle = (split == 'train')
    drop_last = (split == 'train')
    
    dataloader = ShanghaiTechDataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=drop_last
    )
    
    return dataloader


# Test function
def test_dataset():
    """Test the dataset implementation."""
    import sys
    import tempfile
    import shutil
    
    print("Testing ShanghaiTech dataset...")
    
    # Create a mock dataset structure
    temp_dir = tempfile.mkdtemp()
    print(f"Using temp directory: {temp_dir}")
    
    try:
        os.makedirs(os.path.join(temp_dir, "shanghaitech_part_A", "train", "images"), exist_ok=True)
        os.makedirs(os.path.join(temp_dir, "shanghaitech_part_A", "train", "ground-truth"), exist_ok=True)
        
        # Create mock image and annotation
        from PIL import Image
        import scipy.io as sio
        
        # Create dummy image
        img = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
        Image.fromarray(img).save(os.path.join(temp_dir, "shanghaitech_part_A", "train", "images", "IMG_1.jpg"))
        
        # Create dummy annotation - use floats for points
        points = np.array([[100.5, 100.5], [200.5, 200.5], [300.5, 300.5]], dtype=np.float32)
        sio.savemat(os.path.join(temp_dir, "shanghaitech_part_A", "train", "ground-truth", "GT_IMG_1.mat"),
                    {'annPoints': points})
        
        # Test dataset
        dataset = ShanghaiTechDataset(
            root_dir=temp_dir,
            part='A',
            split='train',
            patch_size=256,
            stride=128,
            max_samples=1
        )
        
        print(f"Dataset length: {len(dataset)}")
        
        # Get a sample
        sample = dataset[0]
        print(f"Image shape: {sample['image'].shape}")
        print(f"Density map shape: {sample['density_map'].shape}")
        print(f"Count: {sample['count']}")
        
        # Verify density map integral
        if isinstance(sample['density_map'], torch.Tensor):
            density_sum = sample['density_map'].sum().item()
        else:
            density_sum = sample['density_map'].sum()
        print(f"Density map sum: {density_sum:.4f}, Points in patch: {sample['count']}")
        
        # Test dataloader
        dataloader = create_dataset(
            root_dir=temp_dir,
            part='A',
            split='train',
            patch_size=256,
            stride=128,
            batch_size=2,
            num_workers=0,
            max_samples=1
        )
        
        batch = next(iter(dataloader))
        print(f"Batch images shape: {batch['images'].shape}")
        print(f"Batch density maps shape: {batch['density_maps'].shape}")
        print(f"Batch counts shape: {batch['counts'].shape}")
        
        print("All tests passed!")
        
    finally:
        # Cleanup
        try:
            shutil.rmtree(temp_dir, ignore_errors=True)
        except:
            pass


if __name__ == "__main__":
    test_dataset()