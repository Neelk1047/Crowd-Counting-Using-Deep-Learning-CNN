# crowd_counting_project/training/validate.py
"""
Validation module for crowd counting.
"""

import torch
import numpy as np
from tqdm import tqdm
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt

from ..models.csrnet import CSRNet
from ..utils.visualization import plot_density_comparison, plot_count_scatter
from .metrics import compute_metrics, compute_density_metrics


class Validator:
    """Validation class for model evaluation."""
    
    def __init__(self, model: CSRNet, device: torch.device):
        """
        Args:
            model: CSRNet model
            device: Device to run validation on
        """
        self.model = model
        self.device = device
        self.model.eval()
    
    def validate_epoch(
        self,
        val_loader,
        save_samples: bool = False,
        sample_dir: Optional[str] = None,
        max_samples: int = 5
    ) -> Dict[str, float]:
        """
        Validate model for one epoch.
        
        Args:
            val_loader: Validation data loader
            save_samples: Save sample visualizations
            sample_dir: Directory to save samples
            max_samples: Maximum samples to save
        
        Returns:
            Dictionary of metrics
        """
        self.model.eval()
        
        all_pred_counts = []
        all_gt_counts = []
        all_pred_densities = []
        all_gt_densities = []
        
        sample_count = 0
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(tqdm(val_loader, desc="Validation")):
                # Move data to device
                images = batch['images'].to(self.device)
                density_maps = batch['density_maps'].to(self.device)
                counts = batch['counts'].to(self.device)
                
                # Forward pass
                pred_density = self.model(images)
                
                # Compute counts
                pred_counts = pred_density.sum(dim=[1, 2, 3])
                gt_counts = density_maps.sum(dim=[1, 2, 3])
                
                # Store for metrics
                all_pred_counts.extend(pred_counts.cpu().numpy())
                all_gt_counts.extend(gt_counts.cpu().numpy())
                all_pred_densities.append(pred_density.cpu())
                all_gt_densities.append(density_maps.cpu())
                
                # Save sample visualizations
                if save_samples and sample_count < max_samples and batch_idx % 5 == 0:
                    self._save_sample_visualization(
                        images[0].cpu(),
                        density_maps[0].cpu(),
                        pred_density[0].cpu(),
                        sample_dir,
                        sample_count,
                        pred_counts[0].item(),
                        gt_counts[0].item()
                    )
                    sample_count += 1
        
        # Convert to numpy arrays
        all_pred_counts = np.array(all_pred_counts)
        all_gt_counts = np.array(all_gt_counts)
        
        # Compute count metrics
        count_metrics = compute_metrics(all_pred_counts, all_gt_counts)
        
        # Compute density metrics if we have density maps
        if all_pred_densities:
            pred_density_cat = torch.cat(all_pred_densities, dim=0)
            gt_density_cat = torch.cat(all_gt_densities, dim=0)
            density_metrics = compute_density_metrics(pred_density_cat, gt_density_cat)
            count_metrics.update(density_metrics)
        
        return count_metrics
    
    def _save_sample_visualization(
        self,
        image: torch.Tensor,
        gt_density: torch.Tensor,
        pred_density: torch.Tensor,
        sample_dir: str,
        sample_idx: int,
        pred_count: float,
        gt_count: float
    ):
        """Save sample visualization."""
        import os
        from pathlib import Path
        
        if sample_dir is None:
            return
        
        sample_dir = Path(sample_dir)
        sample_dir.mkdir(parents=True, exist_ok=True)
        
        # Convert tensors to numpy
        image_np = image.permute(1, 2, 0).numpy()
        if image_np.max() <= 1.0:
            image_np = (image_np * 255).astype(np.uint8)
        
        gt_density_np = gt_density.squeeze().numpy()
        pred_density_np = pred_density.squeeze().numpy()
        
        # Create visualization
        fig = plot_density_comparison(
            image_np,
            gt_density_np,
            pred_density_np,
            gt_count,
            pred_count
        )
        
        # Save figure
        fig_path = sample_dir / f"sample_{sample_idx:03d}.png"
        fig.savefig(fig_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
    
    def create_validation_report(
        self,
        val_loader,
        report_dir: str,
        num_samples: int = 10
    ) -> Dict[str, float]:
        """
        Create comprehensive validation report.
        
        Args:
            val_loader: Validation data loader
            report_dir: Directory to save report
            num_samples: Number of samples to visualize
        
        Returns:
            Dictionary of metrics
        """
        from pathlib import Path
        import json
        
        report_dir = Path(report_dir)
        report_dir.mkdir(parents=True, exist_ok=True)
        
        print("Creating validation report...")
        
        # Run validation
        metrics = self.validate_epoch(
            val_loader,
            save_samples=True,
            sample_dir=str(report_dir / "samples"),
            max_samples=num_samples
        )
        
        # Save metrics
        metrics_path = report_dir / "metrics.json"
        with open(metrics_path, 'w') as f:
            json.dump({k: float(v) if isinstance(v, (np.float32, np.float64)) else v 
                     for k, v in metrics.items()}, f, indent=2)
        
        # Create count scatter plot
        fig = plot_count_scatter(
            np.array(all_pred_counts),
            np.array(all_gt_counts)
        )
        scatter_path = report_dir / "count_scatter.png"
        fig.savefig(scatter_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        
        # Print summary
        print("\n" + "=" * 60)
        print("VALIDATION REPORT SUMMARY")
        print("=" * 60)
        print(f"MAE: {metrics['MAE']:.4f}")
        print(f"MSE: {metrics['MSE']:.4f}")
        print(f"RMSE: {metrics['RMSE']:.4f}")
        print(f"MAPE: {metrics['MAPE']:.2f}%")
        print(f"Total Predicted: {metrics['Total_Predicted']:.1f}")
        print(f"Total Ground Truth: {metrics['Total_Ground_Truth']:.1f}")
        print(f"Total Error: {metrics['Total_Error']:.1f}")
        print(f"Samples: {metrics['Sample_Count']}")
        
        if 'Density_Correlation' in metrics:
            print(f"Density Correlation: {metrics['Density_Correlation']:.4f}")
        
        print(f"\nReport saved to: {report_dir}")
        
        return metrics


def validate_model(
    model: CSRNet,
    val_loader,
    device: torch.device,
    save_dir: Optional[str] = None
) -> Dict[str, float]:
    """
    Convenience function for model validation.
    
    Args:
        model: CSRNet model
        val_loader: Validation data loader
        device: Device to run on
        save_dir: Directory to save results
    
    Returns:
        Dictionary of metrics
    """
    validator = Validator(model, device)
    
    if save_dir:
        metrics = validator.create_validation_report(val_loader, save_dir)
    else:
        metrics = validator.validate_epoch(val_loader)
    
    return metrics


def test_validation():
    """Test validation functions."""
    print("Testing validation module...")
    
    # Create dummy model and data
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    
    # Create dummy model
    from ..models.csrnet import create_csrnet
    model = create_csrnet(pretrained=False)
    
    # Create dummy data
    batch_size = 4
    n_samples = 16
    images = torch.randn(n_samples, 3, 256, 256)
    densities = torch.randn(n_samples, 1, 256, 256).abs()
    counts = densities.sum(dim=[1, 2, 3])
    
    dataset = TensorDataset(images, densities, counts)
    loader = DataLoader(dataset, batch_size=batch_size)
    
    # Test validation
    device = torch.device('cpu')
    validator = Validator(model, device)
    
    metrics = validator.validate_epoch(loader)
    
    print("Validation metrics:")
    for key, value in metrics.items():
        if isinstance(value, (int, float)):
            print(f"  {key}: {value:.4f}")
    
    print("\nValidation test passed!")


if __name__ == "__main__":
    test_validation()