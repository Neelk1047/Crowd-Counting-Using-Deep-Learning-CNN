# crowd_counting_project/inference/image_infer.py
"""
Single image inference for crowd counting.
"""

import cv2
import torch
import numpy as np
from pathlib import Path
from typing import Optional, Dict, List, Tuple, Any
import matplotlib.pyplot as plt
import glob

from ..models.csrnet import create_csrnet
from ..utils.density_map import generate_density_map
from ..utils.visualization import create_density_overlay, plot_density_comparison


class ImageInference:
    """Inference pipeline for single images."""
    
    def __init__(
        self,
        model_path: str,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        confidence_threshold: float = 0.01,
    ):
        """
        Args:
            model_path: Path to trained model checkpoint
            device: 'cuda' or 'cpu'
            confidence_threshold: Minimum density value to count
        """
        self.device = torch.device(device)
        self.confidence_threshold = confidence_threshold
        
        # Load model
        self.model = self._load_model(model_path)
        
        # Preprocessing parameters
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(self.device)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(self.device)
        
        print(f"Model loaded from: {model_path}")
        print(f"Device: {self.device}")
    
    def _load_model(self, model_path: str) -> torch.nn.Module:
        """Load trained model."""
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Get model config from checkpoint
        if 'config' in checkpoint:
            config = checkpoint['config']
            model_config = config.get('model', {})
        else:
            model_config = {
                'pretrained': True,
                'backend_dilations': [2, 2, 2, 2],
                'backend_channels': 512,
                'use_batchnorm': False,
            }
        
        model = create_csrnet(**model_config)
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(self.device)
        model.eval()
        
        return model
    
    def preprocess_image(self, image: np.ndarray, target_size: Optional[Tuple[int, int]] = None) -> torch.Tensor:
        """
        Preprocess image for model input.
        
        Args:
            image: Input image (H, W, C) in BGR or RGB
            target_size: Optional target size (height, width)
        
        Returns:
            Preprocessed tensor
        """
        # Convert BGR to RGB if needed
        if len(image.shape) == 3 and image.shape[2] == 3:
            # Check if it's BGR (OpenCV default)
            if image[0, 0, 0] == image[0, 0, 2]:  # Simple check
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Resize if needed
        if target_size is not None:
            height, width = target_size
            image = cv2.resize(image, (width, height))
        
        # Normalize and convert to tensor
        image_tensor = torch.from_numpy(image).float() / 255.0
        image_tensor = image_tensor.permute(2, 0, 1).unsqueeze(0)  # (1, 3, H, W)
        image_tensor = image_tensor.to(self.device)
        
        # Normalize with ImageNet stats
        image_tensor = (image_tensor - self.mean) / self.std
        
        return image_tensor
    
    def postprocess_density(self, density_map: torch.Tensor, original_size: Tuple[int, int]) -> np.ndarray:
        """
        Postprocess density map.
        
        Args:
            density_map: Model output (1, 1, H, W)
            original_size: Original image size (height, width)
        
        Returns:
            Postprocessed density map
        """
        density_np = density_map.squeeze().cpu().numpy()
        
        # Apply confidence threshold
        density_np[density_np < self.confidence_threshold] = 0
        
        # Resize to original size
        density_resized = cv2.resize(density_np, (original_size[1], original_size[0]))
        
        return density_resized
    
    def predict(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Predict density map and count from image.
        
        Args:
            image: Input image (H, W, C)
        
        Returns:
            Dictionary with predictions
        """
        original_size = image.shape[:2]
        
        # Preprocess
        input_tensor = self.preprocess_image(image)
        
        # Inference
        with torch.no_grad():
            density_pred = self.model(input_tensor)
        
        # Postprocess
        density_map = self.postprocess_density(density_pred, original_size)
        
        # Compute count
        count = np.sum(density_map)
        
        return {
            'density_map': density_map,
            'count': count,
            'original_size': original_size,
            'model_input_size': (input_tensor.shape[2], input_tensor.shape[3])
        }
    
    def visualize_result(self, 
                        image: np.ndarray, 
                        result: Dict[str, Any],
                        show_original: bool = True,
                        show_density: bool = True,
                        show_overlay: bool = True,
                        save_path: Optional[str] = None) -> np.ndarray:
        """
        Visualize inference results.
        
        Args:
            image: Original image
            result: Prediction result from predict()
            show_original: Show original image
            show_density: Show density map
            show_overlay: Show overlay
            save_path: Path to save visualization
        
        Returns:
            Visualization image
        """
        if show_original and show_density and show_overlay:
            # Create 3-panel visualization
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            
            # Original image
            axes[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if len(image.shape) == 3 else image)
            axes[0].set_title('Original Image')
            axes[0].axis('off')
            
            # Density map
            density = axes[1].imshow(result['density_map'], cmap='jet')
            axes[1].set_title(f'Density Map\nCount: {result["count"]:.1f}')
            axes[1].axis('off')
            plt.colorbar(density, ax=axes[1], fraction=0.046, pad=0.04)
            
            # Overlay
            overlay = create_density_overlay(
                cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if len(image.shape) == 3 else image,
                result['density_map'],
                alpha=0.6
            )
            axes[2].imshow(overlay)
            axes[2].set_title('Density Overlay')
            axes[2].axis('off')
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=150, bbox_inches='tight')
                print(f"Visualization saved to {save_path}")
            
            plt.show()
            return None
        
        elif show_overlay:
            # Just show overlay
            overlay = create_density_overlay(
                cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if len(image.shape) == 3 else image,
                result['density_map'],
                alpha=0.6
            )
            
            if save_path:
                cv2.imwrite(save_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
                print(f"Overlay saved to {save_path}")
            
            return overlay
        
        else:
            # Return density map
            return result['density_map']
    
    def process_image_file(self, 
                          image_path: str,
                          output_dir: Optional[str] = None,
                          visualize: bool = True) -> Dict[str, Any]:
        """
        Process a single image file.
        
        Args:
            image_path: Path to image file
            output_dir: Directory to save results
            visualize: Whether to show visualization
        
        Returns:
            Prediction results
        """
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        print(f"Processing image: {image_path}")
        print(f"Image shape: {image.shape}")
        
        # Predict
        result = self.predict(image)
        
        print(f"Predicted count: {result['count']:.1f}")
        
        # Save results
        if output_dir:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            # Save density map
            density_path = output_path / f"{Path(image_path).stem}_density.npy"
            np.save(density_path, result['density_map'])
            
            # Save visualization
            if visualize:
                viz_path = output_path / f"{Path(image_path).stem}_result.png"
                self.visualize_result(image, result, save_path=str(viz_path))
        
        return result
    
    def process_directory(self, 
                         input_dir: str,
                         output_dir: str,
                         image_extensions: List[str] = ['.jpg', '.jpeg', '.png', '.bmp'],
                         max_images: Optional[int] = None):
        """
        Process all images in a directory.
        
        Args:
            input_dir: Input directory path
            output_dir: Output directory path
            image_extensions: List of image extensions to process
            max_images: Maximum number of images to process
        """
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Find all image files
        image_files = []
        for ext in image_extensions:
            image_files.extend(input_path.glob(f'*{ext}'))
            image_files.extend(input_path.glob(f'*{ext.upper()}'))
        
        image_files = list(set(image_files))  # Remove duplicates
        image_files.sort()
        
        if max_images:
            image_files = image_files[:max_images]
        
        print(f"Found {len(image_files)} images in {input_dir}")
        
        results = []
        for i, img_path in enumerate(image_files):
            print(f"\nProcessing image {i+1}/{len(image_files)}: {img_path.name}")
            
            try:
                result = self.process_image_file(
                    str(img_path),
                    output_dir=str(output_path / img_path.stem),
                    visualize=True
                )
                results.append({
                    'image_path': str(img_path),
                    'count': result['count']
                })
                
            except Exception as e:
                print(f"Error processing {img_path}: {e}")
        
        # Save summary
        if results:
            summary_path = output_path / 'summary.txt'
            with open(summary_path, 'w') as f:
                f.write("Image Inference Summary\n")
                f.write("=" * 50 + "\n\n")
                
                total_count = 0
                for res in results:
                    f.write(f"{Path(res['image_path']).name}: {res['count']:.1f}\n")
                    total_count += res['count']
                
                f.write(f"\nTotal count across all images: {total_count:.1f}\n")
                f.write(f"Average count per image: {total_count/len(results):.1f}\n")
            
            print(f"\nSummary saved to {summary_path}")


def main():
    """Main function for image inference."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Image inference for crowd counting')
    parser.add_argument('--model', type=str, required=True,
                       help='Path to trained model checkpoint')
    parser.add_argument('--input', type=str, required=True,
                       help='Input image or directory')
    parser.add_argument('--output', type=str, default='./results',
                       help='Output directory (default: ./results)')
    parser.add_argument('--device', type=str, default='auto',
                       choices=['auto', 'cuda', 'cpu'],
                       help='Device to run inference on (default: auto)')
    parser.add_argument('--threshold', type=float, default=0.01,
                       help='Confidence threshold (default: 0.01)')
    parser.add_argument('--max-images', type=int, default=None,
                       help='Maximum number of images to process')
    parser.add_argument('--no-visualize', action='store_true',
                       help='Disable visualization')
    
    args = parser.parse_args()
    
    # Determine device
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    
    # Create inference engine
    inference = ImageInference(
        model_path=args.model,
        device=device,
        confidence_threshold=args.threshold,
    )
    
    # Check if input is file or directory
    input_path = Path(args.input)
    
    if input_path.is_file():
        # Single image
        inference.process_image_file(
            args.input,
            output_dir=args.output,
            visualize=not args.no_visualize
        )
    elif input_path.is_dir():
        # Directory of images
        inference.process_directory(
            input_dir=args.input,
            output_dir=args.output,
            max_images=args.max_images
        )
    else:
        print(f"Input path does not exist: {args.input}")


if __name__ == "__main__":
    main()