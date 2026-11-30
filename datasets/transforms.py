# crowd_counting_project/datasets/transforms.py
"""
Custom transforms for crowd counting dataset.
"""

import random
import numpy as np
import torch
from torchvision import transforms as T
from typing import Dict, Tuple, Optional, Any
import cv2


class RandomCrop:
    """Random crop augmentation."""
    
    def __init__(self, size: Tuple[int, int]):
        """
        Args:
            size: (height, width) of crop
        """
        self.size = size
    
    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        image = sample['image']
        density_map = sample['density_map']
        points = sample.get('points', None)
        
        h, w = image.shape[:2]
        crop_h, crop_w = self.size
        
        # Random crop coordinates
        top = random.randint(0, h - crop_h)
        left = random.randint(0, w - crop_w)
        
        # Crop image and density map
        image_crop = image[top:top + crop_h, left:left + crop_w]
        density_crop = density_map[top:top + crop_h, left:left + crop_w]
        
        # Update points if present
        if points is not None and len(points) > 0:
            # Filter points within crop
            mask = (
                (points[:, 0] >= left) & 
                (points[:, 0] < left + crop_w) &
                (points[:, 1] >= top) & 
                (points[:, 1] < top + crop_h)
            )
            points_crop = points[mask].copy()
            
            # Adjust coordinates
            points_crop[:, 0] -= left
            points_crop[:, 1] -= top
            
            sample['points'] = points_crop
            sample['count'] = len(points_crop)
        
        sample['image'] = image_crop
        sample['density_map'] = density_crop
        
        return sample


class RandomHorizontalFlip:
    """Random horizontal flip augmentation."""
    
    def __init__(self, p: float = 0.5):
        """
        Args:
            p: Probability of flip
        """
        self.p = p
    
    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        if random.random() < self.p:
            image = sample['image']
            density_map = sample['density_map']
            points = sample.get('points', None)
            
            # Flip image
            image_flipped = np.fliplr(image).copy()
            
            # Flip density map
            density_flipped = np.fliplr(density_map).copy()
            
            # Flip points if present
            if points is not None and len(points) > 0:
                width = image.shape[1]
                points_flipped = points.copy()
                points_flipped[:, 0] = width - points_flipped[:, 0] - 1
                sample['points'] = points_flipped
            
            sample['image'] = image_flipped
            sample['density_map'] = density_flipped
        
        return sample


class RandomVerticalFlip:
    """Random vertical flip augmentation."""
    
    def __init__(self, p: float = 0.5):
        """
        Args:
            p: Probability of flip
        """
        self.p = p
    
    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        if random.random() < self.p:
            image = sample['image']
            density_map = sample['density_map']
            points = sample.get('points', None)
            
            # Flip image
            image_flipped = np.flipud(image).copy()
            
            # Flip density map
            density_flipped = np.flipud(density_map).copy()
            
            # Flip points if present
            if points is not None and len(points) > 0:
                height = image.shape[0]
                points_flipped = points.copy()
                points_flipped[:, 1] = height - points_flipped[:, 1] - 1
                sample['points'] = points_flipped
            
            sample['image'] = image_flipped
            sample['density_map'] = density_flipped
        
        return sample


class ColorJitter:
    """Color jitter augmentation."""
    
    def __init__(self, 
                 brightness: float = 0.2,
                 contrast: float = 0.2,
                 saturation: float = 0.2,
                 hue: float = 0.1):
        """
        Args:
            brightness: Brightness adjustment factor
            contrast: Contrast adjustment factor
            saturation: Saturation adjustment factor
            hue: Hue adjustment factor
        """
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation
        self.hue = hue
    
    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        image = sample['image']
        
        # Convert to PIL Image for torchvision transforms
        pil_image = T.ToPILImage()(image.transpose(2, 0, 1))
        
        # Apply color jitter
        jitter = T.ColorJitter(
            brightness=self.brightness,
            contrast=self.contrast,
            saturation=self.saturation,
            hue=self.hue
        )
        jittered = jitter(pil_image)
        
        # Convert back to numpy
        image_jittered = np.array(jittered).transpose(2, 0, 1)
        
        sample['image'] = image_jittered
        return sample


class RandomScale:
    """Random scale augmentation."""
    
    def __init__(self, scale_range: Tuple[float, float] = (0.8, 1.2)):
        """
        Args:
            scale_range: (min_scale, max_scale)
        """
        self.scale_range = scale_range
    
    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        image = sample['image']
        density_map = sample['density_map']
        points = sample.get('points', None)
        
        # Random scale factor
        scale = random.uniform(*self.scale_range)
        
        # Calculate new dimensions
        h, w = image.shape[:2]
        new_h, new_w = int(h * scale), int(w * scale)
        
        # Resize image
        image_scaled = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        # Resize density map
        density_scaled = cv2.resize(density_map, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        # Scale density values to preserve count
        density_scaled = density_scaled * (scale ** 2)
        
        # Scale points if present
        if points is not None and len(points) > 0:
            points_scaled = points.copy() * scale
            sample['points'] = points_scaled
        
        # If scaling down, crop to original size
        # If scaling up, pad to original size
        if new_h < h or new_w < w:
            # Crop center
            top = (h - new_h) // 2
            left = (w - new_w) // 2
            image_final = np.zeros((h, w, 3), dtype=image.dtype)
            density_final = np.zeros((h, w), dtype=density_map.dtype)
            
            image_final[top:top + new_h, left:left + new_w] = image_scaled
            density_final[top:top + new_h, left:left + new_w] = density_scaled
            
            # Adjust points
            if points is not None:
                points[:, 0] += left
                points[:, 1] += top
        else:
            # Crop random region
            top = random.randint(0, new_h - h)
            left = random.randint(0, new_w - w)
            
            image_final = image_scaled[top:top + h, left:left + w]
            density_final = density_scaled[top:top + h, left:left + w]
            
            # Adjust points
            if points is not None:
                points[:, 0] -= left
                points[:, 1] -= top
        
        sample['image'] = image_final
        sample['density_map'] = density_final
        
        return sample


class RandomRotate:
    """Random rotation augmentation."""
    
    def __init__(self, angle_range: Tuple[float, float] = (-15, 15)):
        """
        Args:
            angle_range: (min_angle, max_angle) in degrees
        """
        self.angle_range = angle_range
    
    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        image = sample['image']
        density_map = sample['density_map']
        points = sample.get('points', None)
        
        # Random rotation angle
        angle = random.uniform(*self.angle_range)
        
        # Get image center
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        
        # Rotation matrix
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        
        # Rotate image
        image_rotated = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR)
        
        # Rotate density map (use nearest neighbor to preserve density values)
        density_rotated = cv2.warpAffine(density_map, M, (w, h), flags=cv2.INTER_NEAREST)
        
        # Rotate points if present
        if points is not None and len(points) > 0:
            # Convert points to homogeneous coordinates
            points_homo = np.column_stack([points, np.ones(len(points))])
            
            # Apply rotation
            points_rotated = np.dot(points_homo, M.T)
            
            # Filter points that are still within image bounds
            mask = (
                (points_rotated[:, 0] >= 0) & 
                (points_rotated[:, 0] < w) &
                (points_rotated[:, 1] >= 0) & 
                (points_rotated[:, 1] < h)
            )
            
            points_final = points_rotated[mask]
            sample['points'] = points_final
            sample['count'] = len(points_final)
        
        sample['image'] = image_rotated
        sample['density_map'] = density_rotated
        
        return sample


class Normalize:
    """Normalize image to [0, 1] range."""
    
    def __init__(self, mean: Optional[Tuple[float, float, float]] = None,
                 std: Optional[Tuple[float, float, float]] = None):
        """
        Args:
            mean: Mean for each channel
            std: Standard deviation for each channel
        """
        self.mean = mean if mean is not None else [0.485, 0.456, 0.406]
        self.std = std if std is not None else [0.229, 0.224, 0.225]
    
    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        image = sample['image']
        
        # Normalize to [0, 1]
        if image.dtype != np.float32:
            image = image.astype(np.float32) / 255.0
        
        # Apply normalization
        if self.mean is not None and self.std is not None:
            image = (image - np.array(self.mean)) / np.array(self.std)
        
        sample['image'] = image
        return sample


class ToTensor:
    """Convert numpy arrays to PyTorch tensors."""
    
    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        # Convert image
        image = sample['image']
        if len(image.shape) == 3:
            # HWC to CHW
            image_tensor = torch.from_numpy(image.transpose(2, 0, 1)).float()
        else:
            image_tensor = torch.from_numpy(image).float().unsqueeze(0)
        
        # Convert density map
        density_map = sample['density_map']
        density_tensor = torch.from_numpy(density_map).float().unsqueeze(0)
        
        # Convert count
        count_tensor = torch.tensor(sample.get('count', 0), dtype=torch.float32)
        
        # Create new sample dict
        new_sample = {
            'image': image_tensor,
            'density_map': density_tensor,
            'count': count_tensor,
        }
        
        # Convert points if present
        if 'points' in sample and sample['points'] is not None:
            points_tensor = torch.from_numpy(sample['points']).float()
            new_sample['points'] = points_tensor
        
        # Add other keys
        for key in sample:
            if key not in ['image', 'density_map', 'count', 'points']:
                new_sample[key] = sample[key]
        
        return new_sample


class Compose:
    """Compose multiple transforms."""
    
    def __init__(self, transforms: list):
        """
        Args:
            transforms: List of transform functions
        """
        self.transforms = transforms
    
    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        for transform in self.transforms:
            sample = transform(sample)
        return sample
    
    def __repr__(self):
        format_string = self.__class__.__name__ + '('
        for t in self.transforms:
            format_string += '\n'
            format_string += '    {0}'.format(t)
        format_string += '\n)'
        return format_string


def create_train_transforms(
    crop_size: Tuple[int, int] = (256, 256),
    use_hflip: bool = True,
    use_vflip: bool = False,
    use_color_jitter: bool = True,
    use_scale: bool = True,
    use_rotate: bool = True,
) -> Compose:
    """
    Create training transforms.
    
    Args:
        crop_size: Size for random crop
        use_hflip: Use horizontal flip
        use_vflip: Use vertical flip
        use_color_jitter: Use color jitter
        use_scale: Use random scaling
        use_rotate: Use random rotation
    
    Returns:
        Composed transforms
    """
    transforms_list = []
    
    # Random crop
    transforms_list.append(RandomCrop(crop_size))
    
    # Random horizontal flip
    if use_hflip:
        transforms_list.append(RandomHorizontalFlip(p=0.5))
    
    # Random vertical flip
    if use_vflip:
        transforms_list.append(RandomVerticalFlip(p=0.3))
    
    # Color jitter
    if use_color_jitter:
        transforms_list.append(ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
            hue=0.1
        ))
    
    # Random scale
    if use_scale:
        transforms_list.append(RandomScale(scale_range=(0.8, 1.2)))
    
    # Random rotate
    if use_rotate:
        transforms_list.append(RandomRotate(angle_range=(-10, 10)))
    
    # Normalize and convert to tensor
    transforms_list.append(Normalize())
    transforms_list.append(ToTensor())
    
    return Compose(transforms_list)


def create_val_transforms() -> Compose:
    """
    Create validation transforms (minimal augmentation).
    
    Returns:
        Composed transforms
    """
    transforms_list = [
        Normalize(),
        ToTensor()
    ]
    
    return Compose(transforms_list)


def test_transforms():
    """Test transform functions."""
    print("Testing transforms...")
    
    # Create sample data - FIX: use float for points, not np.float32 in randint
    sample = {
        'image': np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8),
        'density_map': np.random.rand(512, 512).astype(np.float32),
        'points': np.random.rand(50, 2) * 512,  # FIX: Use rand instead of randint for floats
        'count': 50
    }
    
    # Test individual transforms
    print("1. Testing RandomCrop...")
    crop_transform = RandomCrop((256, 256))
    cropped = crop_transform(sample.copy())
    print(f"   Original shape: {sample['image'].shape}")
    print(f"   Cropped shape: {cropped['image'].shape}")
    
    print("\n2. Testing RandomHorizontalFlip...")
    flip_transform = RandomHorizontalFlip(p=1.0)  # Always flip
    flipped = flip_transform(sample.copy())
    print(f"   Flipped successfully")
    
    print("\n3. Testing ColorJitter...")
    jitter_transform = ColorJitter()
    jittered = jitter_transform(sample.copy())
    print(f"   Jittered successfully")
    
    print("\n4. Testing RandomScale...")
    scale_transform = RandomScale()
    scaled = scale_transform(sample.copy())
    print(f"   Scaled successfully")
    
    print("\n5. Testing Normalize...")
    norm_transform = Normalize()
    normalized = norm_transform(sample.copy())
    print(f"   Normalized image range: [{normalized['image'].min():.3f}, {normalized['image'].max():.3f}]")
    
    print("\n6. Testing ToTensor...")
    tensor_transform = ToTensor()
    tensor_sample = tensor_transform(sample.copy())
    print(f"   Image tensor shape: {tensor_sample['image'].shape}")
    print(f"   Density tensor shape: {tensor_sample['density_map'].shape}")
    print(f"   Count tensor: {tensor_sample['count']}")
    
    print("\n7. Testing Compose...")
    train_transforms = create_train_transforms(crop_size=(256, 256))
    transformed = train_transforms(sample.copy())
    print(f"   Transformed image shape: {transformed['image'].shape}")
    print(f"   All keys: {list(transformed.keys())}")
    
    print("\nAll transform tests passed!")


if __name__ == "__main__":
    test_transforms()