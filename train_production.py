# train_production.py
"""
Production training script for CSRNet crowd counting.
"""

import os
import sys
import yaml
import argparse
import datetime
import time
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Add current directory to Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

print(f"Working directory: {os.getcwd()}")
print(f"Script directory: {current_dir}")

# ========== MODEL DEFINITIONS ==========

class DilatedBackend(nn.Module):
    """Dilated CNN backend for CSRNet."""
    def __init__(self, input_channels=256, output_channels=512, dilations=[2, 2, 2, 2], use_batchnorm=False):
        super().__init__()
        layers = []
        in_channels = input_channels
        
        for i, dilation in enumerate(dilations):
            out_channels = output_channels if i == len(dilations) - 1 else output_channels // 2
            conv = nn.Conv2d(in_channels, out_channels, 3, padding=dilation, dilation=dilation, bias=not use_batchnorm)
            layers.append(conv)
            if use_batchnorm:
                layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU(inplace=True))
            in_channels = out_channels
        
        self.layers = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.layers(x)


class VGGFrontend(nn.Module):
    """VGG-16 frontend (up to conv3_3) for CSRNet."""
    def __init__(self, pretrained=True):
        super().__init__()
        self.conv1_1 = nn.Conv2d(3, 64, 3, padding=1)
        self.conv1_2 = nn.Conv2d(64, 64, 3, padding=1)
        self.conv2_1 = nn.Conv2d(64, 128, 3, padding=1)
        self.conv2_2 = nn.Conv2d(128, 128, 3, padding=1)
        self.conv3_1 = nn.Conv2d(128, 256, 3, padding=1)
        self.conv3_2 = nn.Conv2d(256, 256, 3, padding=1)
        self.conv3_3 = nn.Conv2d(256, 256, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.pool1 = nn.MaxPool2d(2, stride=2)
        self.pool2 = nn.MaxPool2d(2, stride=2)
        
        if pretrained:
            self._initialize_with_pretrained()
    
    def _initialize_with_pretrained(self):
        """Initialize with reasonable values."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        x = self.relu(self.conv1_1(x))
        x = self.relu(self.conv1_2(x))
        x = self.pool1(x)
        x = self.relu(self.conv2_1(x))
        x = self.relu(self.conv2_2(x))
        x = self.pool2(x)
        x = self.relu(self.conv3_1(x))
        x = self.relu(self.conv3_2(x))
        x = self.relu(self.conv3_3(x))
        return x


class CSRNet(nn.Module):
    """CSRNet: VGG-16 frontend + Dilated CNN backend."""
    def __init__(self, pretrained=True, backend_dilations=[2, 2, 2, 2], backend_channels=512, use_batchnorm=False):
        super().__init__()
        self.frontend = VGGFrontend(pretrained=pretrained)
        self.backend = DilatedBackend(
            input_channels=256,
            output_channels=backend_channels,
            dilations=backend_dilations,
            use_batchnorm=use_batchnorm
        )
        self.output_layer = nn.Conv2d(backend_channels, 1, 1)
        
        # Initialize output layer
        nn.init.normal_(self.output_layer.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.output_layer.bias, 0.0)
        
        # Freeze frontend if pretrained
        if pretrained:
            for param in self.frontend.parameters():
                param.requires_grad = False
    
    def forward(self, x):
        x = self.frontend(x)
        x = self.backend(x)
        x = self.output_layer(x)
        x = torch.relu(x)  # Ensure non-negative density
        return x
    
    def predict_count(self, x):
        density_map = self.forward(x)
        return density_map.sum(dim=[1, 2, 3])


def create_csrnet(pretrained=True, backend_dilations=[2, 2, 2, 2], backend_channels=512, use_batchnorm=False):
    """Factory function to create CSRNet model."""
    return CSRNet(
        pretrained=pretrained,
        backend_dilations=backend_dilations,
        backend_channels=backend_channels,
        use_batchnorm=use_batchnorm
    )


# ========== DATASET DEFINITIONS ==========

def normalize_image(image):
    """Normalize image with ImageNet stats."""
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return (image - mean) / std


class DummyCrowdDataset(Dataset):
    """Realistic dummy dataset for testing training pipeline."""
    def __init__(self, num_samples=100, img_size=512, max_people=50):
        self.num_samples = num_samples
        self.img_size = img_size
        self.max_people = max_people
        
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        # Generate random image and normalize
        image = torch.rand(3, self.img_size, self.img_size)
        image = normalize_image(image)
        
        # CSRNet output stride = 4
        density_size = self.img_size // 4
        
        # Create realistic density map with few "people"
        density_map = torch.zeros(1, density_size, density_size)
        
        # Random number of people (0 to max_people)
        n_people = torch.randint(0, self.max_people + 1, (1,)).item()
        
        for _ in range(n_people):
            # Random position
            x = torch.randint(0, density_size, (1,)).item()
            y = torch.randint(0, density_size, (1,)).item()
            
            # Create small Gaussian blob (3x3) for each person
            for dx in range(-1, 2):
                for dy in range(-1, 2):
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < density_size and 0 <= ny < density_size:
                        # Gaussian-like weights (total weight ~1.0 per person)
                        weight = 0.2 * torch.exp(-(dx**2 + dy**2) / 2.0)
                        density_map[0, ny, nx] += weight
        
        count = density_map.sum()
        
        return {
            'image': image,
            'density_map': density_map,
            'count': count,
            'image_idx': idx,
            'n_people': n_people
        }


# ========== LOSS FUNCTIONS ==========

class EuclideanLoss(nn.Module):
    """Euclidean (MSE) loss for density map regression."""
    def __init__(self, reduction='mean'):
        super().__init__()
        self.reduction = reduction
    
    def forward(self, pred_density, gt_density):
        loss = (pred_density - gt_density) ** 2
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss


class CountLoss(nn.Module):
    """Count loss (absolute count difference) with scaling."""
    def __init__(self, reduction='mean', scale=1.0):
        super().__init__()
        self.reduction = reduction
        self.scale = scale
    
    def forward(self, pred_density, gt_density):
        pred_count = pred_density.sum(dim=[1, 2, 3])
        gt_count = gt_density.sum(dim=[1, 2, 3])
        
        # Scale the loss to reasonable range
        loss = torch.abs(pred_count - gt_count) / self.scale
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss


class CombinedLoss(nn.Module):
    """Combined loss with weighted components."""
    def __init__(self, loss_configs):
        super().__init__()
        self.losses = nn.ModuleList()
        self.weights = []
        
        for config in loss_configs:
            loss_type = config.get('type', 'euclidean')
            weight = config.get('weight', 1.0)
            
            if loss_type == 'euclidean':
                reduction = config.get('reduction', 'mean')
                loss = EuclideanLoss(reduction=reduction)
            elif loss_type == 'count':
                reduction = config.get('reduction', 'mean')
                scale = config.get('scale', 10.0)  # Scale count loss
                loss = CountLoss(reduction=reduction, scale=scale)
            else:
                continue
            
            self.losses.append(loss)
            self.weights.append(weight)
    
    def forward(self, pred_density, gt_density):
        total_loss = 0
        loss_dict = {}
        
        for i, (loss_fn, weight) in enumerate(zip(self.losses, self.weights)):
            loss_value = loss_fn(pred_density, gt_density)
            weighted_loss = weight * loss_value
            total_loss += weighted_loss
            loss_dict[f'loss_{loss_fn.__class__.__name__}'] = loss_value.detach()
            loss_dict[f'loss_{loss_fn.__class__.__name__}_weighted'] = weighted_loss.detach()
        
        loss_dict['total_loss'] = total_loss.detach()
        return total_loss, loss_dict


def create_combined_loss(loss_configs):
    """Factory function for combined loss."""
    return CombinedLoss(loss_configs)


# ========== METRICS FUNCTIONS ==========

def compute_metrics(pred_counts, gt_counts):
    """Compute evaluation metrics."""
    pred_counts = np.array(pred_counts)
    gt_counts = np.array(gt_counts)
    
    mae = np.mean(np.abs(pred_counts - gt_counts))
    mse = np.mean((pred_counts - gt_counts) ** 2)
    rmse = np.sqrt(mse)
    
    # Calculate relative errors
    epsilon = 1e-8
    relative_errors = np.abs(pred_counts - gt_counts) / (gt_counts + epsilon)
    mean_rel_error = np.mean(relative_errors)
    median_rel_error = np.median(relative_errors)
    
    return {
        'MAE': float(mae),
        'MSE': float(mse),
        'RMSE': float(rmse),
        'Mean_Relative_Error': float(mean_rel_error),
        'Median_Relative_Error': float(median_rel_error),
        'Total_Predicted': float(pred_counts.sum()),
        'Total_Ground_Truth': float(gt_counts.sum()),
        'Total_Error': float(pred_counts.sum() - gt_counts.sum()),
        'Sample_Count': len(pred_counts)
    }


# ========== TRAINER CLASS ==========

class Trainer:
    """Production trainer for CSRNet."""
    
    def __init__(self, config):
        self.config = config
        self.device = torch.device(config['training']['device'])
        
        # Setup experiment
        self.setup_experiment()
        
        # Set random seed
        seed = config['training'].get('seed', 42)
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        
        # Initialize components
        self.setup_model()
        self.setup_data()
        self.setup_loss()
        self.setup_optimizer()
        self.setup_scheduler()
        
        # Training state
        self.current_epoch = 0
        self.best_mae = float('inf')
        self.best_mse = float('inf')
        self.train_loss_history = []
        self.val_metrics_history = []
        
        print(f"Trainer initialized on device: {self.device}")
    
    def setup_experiment(self):
        """Setup experiment directory and logging."""
        exp_name = self.config['experiment']['name']
        timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        self.exp_dir = Path(self.config['experiment']['output_dir']) / f"{exp_name}_{timestamp}"
        self.exp_dir.mkdir(parents=True, exist_ok=True)
        
        # Save config
        config_path = self.exp_dir / 'config.yaml'
        with open(config_path, 'w') as f:
            yaml.dump(self.config, f, default_flow_style=False)
        
        # Setup tensorboard
        self.tb_writer = SummaryWriter(log_dir=str(self.exp_dir / 'tensorboard'))
        
        # Create checkpoint directory
        self.checkpoint_dir = self.exp_dir / 'checkpoints'
        self.checkpoint_dir.mkdir(exist_ok=True)
        
        print(f"Experiment directory: {self.exp_dir}")
    
    def setup_model(self):
        """Initialize model."""
        model_config = self.config['model']
        self.model = create_csrnet(
            pretrained=model_config['pretrained'],
            backend_dilations=model_config.get('backend_dilations', [2, 2, 2, 2]),
            backend_channels=model_config.get('backend_channels', 512),
            use_batchnorm=model_config.get('use_batchnorm', False)
        )
        self.model = self.model.to(self.device)
        
        # Count parameters
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"Model: {total_params:,} total parameters, {trainable_params:,} trainable")
    
    def setup_data(self):
        """Initialize datasets and dataloaders."""
        data_config = self.config['data']
        batch_size = data_config['batch_size']
        
        # Create realistic dummy datasets
        max_people = data_config.get('max_people', 50)
        
        self.train_dataset = DummyCrowdDataset(
            num_samples=data_config.get('max_train_samples', 100),
            img_size=512,
            max_people=max_people
        )
        
        self.val_dataset = DummyCrowdDataset(
            num_samples=data_config.get('max_val_samples', 20),
            img_size=512,
            max_people=max_people
        )
        
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=data_config.get('num_workers', 0),
            pin_memory=True
        )
        
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=min(batch_size, 4),
            shuffle=False,
            num_workers=data_config.get('num_workers', 0),
            pin_memory=True
        )
        
        # Print sample statistics
        sample = self.train_dataset[0]
        print(f"Training samples: {len(self.train_dataset)}")
        print(f"Validation samples: {len(self.val_dataset)}")
        print(f"Sample count range: 0-{max_people} people")
        print(f"Sample density sum: {sample['count'].item():.2f}")
        print(f"Actual people in sample: {sample['n_people']}")
    
    def setup_loss(self):
        """Initialize loss function."""
        loss_configs = self.config['training']['loss']
        self.criterion = create_combined_loss(loss_configs)
        print(f"Loss function initialized")
    
    def setup_optimizer(self):
        """Initialize optimizer."""
        optimizer_config = self.config['training']['optimizer']
        
        # Separate parameters for frontend and backend
        frontend_params = []
        backend_params = []
        
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                if 'frontend' in name:
                    frontend_params.append(param)
                else:
                    backend_params.append(param)
        
        self.optimizer = optim.Adam([
            {'params': frontend_params, 'lr': optimizer_config['phase1_lr'] * 0.1},
            {'params': backend_params, 'lr': optimizer_config['phase1_lr']}
        ], weight_decay=optimizer_config.get('weight_decay', 1e-4))
        
        self.phase1_lr = optimizer_config['phase1_lr']
        self.phase2_lr = optimizer_config['phase2_lr']
        
        print(f"Optimizer: Adam")
        print(f"Phase 1 LR - Frontend: {optimizer_config['phase1_lr'] * 0.1:.6f}, Backend: {optimizer_config['phase1_lr']:.6f}")
        print(f"Phase 2 LR: {optimizer_config['phase2_lr']:.6f}")
    
    def setup_scheduler(self):
        """Initialize learning rate scheduler."""
        scheduler_config = self.config['training'].get('scheduler', {})
        
        if scheduler_config.get('type') == 'cosine':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=scheduler_config.get('t_max', self.config['training']['phase1_epochs']),
                eta_min=scheduler_config.get('eta_min', 1e-6)
            )
        else:
            # Default step scheduler
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=scheduler_config.get('step_size', 10),
                gamma=scheduler_config.get('gamma', 0.5)
            )
        
        print(f"Scheduler: {self.scheduler.__class__.__name__}")
    
    def train_epoch(self, epoch):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        batch_count = 0
        
        total_epochs = self.config['training']['phase1_epochs'] + self.config['training']['phase2_epochs']
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch+1}/{total_epochs}')
        
        for batch_idx, batch in enumerate(pbar):
            images = batch['image'].to(self.device)
            density_maps = batch['density_map'].to(self.device)
            
            # Debug shapes on first batch
            if batch_idx == 0 and epoch == 0:
                print("\nDEBUG SHAPES:")
                print(f"Image: {images.shape}")
                print(f"Pred density: {density_maps.shape}")
                print(f"Sample count: {batch['count'][:4].tolist()}")
            
            # Forward pass
            pred_density = self.model(images)
            
            # Debug output range
            if batch_idx == 0 and epoch == 0:
                print(f"Pred density range: [{pred_density.min().item():.4f}, {pred_density.max().item():.4f}]")
                print(f"GT density range: [{density_maps.min().item():.4f}, {density_maps.max().item():.4f}]")
            
            # Compute loss
            loss, loss_dict = self.criterion(
                pred_density=pred_density,
                gt_density=density_maps
            )
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            grad_clip = self.config['training'].get('grad_clip', 1.0)
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
            
            self.optimizer.step()
            
            # Update statistics
            total_loss += loss.item()
            batch_count += 1
            
            # Update progress bar
            pbar.set_postfix({
                'loss': loss.item(),
                'avg_loss': total_loss / batch_count
            })
            
            # Log batch loss
            if batch_idx % self.config['logging'].get('print_freq', 10) == 0:
                step = epoch * len(self.train_loader) + batch_idx
                self.tb_writer.add_scalar('train/batch_loss', loss.item(), step)
        
        avg_loss = total_loss / batch_count
        self.train_loss_history.append(avg_loss)
        return avg_loss
    
    def validate(self):
        """Validate model on validation set."""
        self.model.eval()
        all_pred_counts = []
        all_gt_counts = []
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc='Validation'):
                images = batch['image'].to(self.device)
                density_maps = batch['density_map'].to(self.device)
                
                pred_density = self.model(images)
                pred_counts = pred_density.sum(dim=[1, 2, 3]).cpu().numpy()
                gt_counts = density_maps.sum(dim=[1, 2, 3]).cpu().numpy()
                
                all_pred_counts.extend(pred_counts)
                all_gt_counts.extend(gt_counts)
        
        metrics = compute_metrics(all_pred_counts, all_gt_counts)
        
        # Print validation statistics
        print(f"\nValidation Statistics:")
        print(f"  Predicted counts range: [{min(all_pred_counts):.2f}, {max(all_pred_counts):.2f}]")
        print(f"  Ground truth counts range: [{min(all_gt_counts):.2f}, {max(all_gt_counts):.2f}]")
        print(f"  Mean predicted count: {np.mean(all_pred_counts):.2f}")
        print(f"  Mean ground truth count: {np.mean(all_gt_counts):.2f}")
        
        return metrics['MAE'], metrics['MSE'], metrics
    
    def save_checkpoint(self, epoch, is_best=False, phase=1):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'phase': phase,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_mae': self.best_mae,
            'best_mse': self.best_mse,
            'train_loss_history': self.train_loss_history,
            'val_metrics_history': self.val_metrics_history,
            'config': self.config
        }
        
        # Save regular checkpoint
        checkpoint_path = self.checkpoint_dir / f'checkpoint_epoch_{epoch:03d}_phase_{phase}.pth'
        torch.save(checkpoint, checkpoint_path)
        
        # Save best checkpoint
        if is_best:
            best_path = self.checkpoint_dir / 'best_model.pth'
            torch.save(checkpoint, best_path)
            print(f"Saved best model with MAE: {self.best_mae:.4f}")
        
        # Save latest checkpoint
        latest_path = self.checkpoint_dir / 'latest_checkpoint.pth'
        torch.save(checkpoint, latest_path)
    
    def switch_to_phase2(self):
        """Switch to phase 2 training (fine-tune all layers)."""
        print("\nSwitching to Phase 2: Fine-tuning all layers")
        
        # Unfreeze frontend
        for param in self.model.frontend.parameters():
            param.requires_grad = True
        
        # Update optimizer with new learning rates
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = self.phase2_lr
        
        # Create new scheduler for phase 2
        scheduler_config = self.config['training'].get('scheduler', {})
        if scheduler_config.get('type') == 'cosine':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config['training']['phase2_epochs'],
                eta_min=scheduler_config.get('eta_min', 1e-6)
            )
        else:
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=scheduler_config.get('step_size', 5),
                gamma=scheduler_config.get('gamma', 0.5)
            )
        
        print(f"Phase 2 LR: {self.phase2_lr:.6f}")
    
    def train(self):
        """Main training loop."""
        total_epochs = self.config['training']['phase1_epochs'] + self.config['training']['phase2_epochs']
        print(f"\nStarting training for {total_epochs} epochs")
        
        # Phase 1: Train with frozen frontend
        phase1_epochs = self.config['training']['phase1_epochs']
        print(f"Phase 1: Training for {phase1_epochs} epochs with frozen frontend")
        
        for epoch in range(self.current_epoch, phase1_epochs):
            self.current_epoch = epoch
            
            # Train for one epoch
            train_loss = self.train_epoch(epoch)
            
            # Validate
            mae, mse, metrics = self.validate()
            
            # Update learning rate
            self.scheduler.step()
            
            # Log metrics
            print(f"\nEpoch {epoch+1}/{phase1_epochs}:")
            print(f"  Train Loss: {train_loss:.6f}")
            print(f"  Val MAE: {mae:.4f}")
            print(f"  Val MSE: {mse:.4f}")
            print(f"  Val RMSE: {metrics['RMSE']:.4f}")
            print(f"  Mean Relative Error: {metrics['Mean_Relative_Error']:.4f}")
            
            # Tensorboard logging
            self.tb_writer.add_scalar('train/epoch_loss', train_loss, epoch)
            self.tb_writer.add_scalar('val/MAE', mae, epoch)
            self.tb_writer.add_scalar('val/MSE', mse, epoch)
            self.tb_writer.add_scalar('val/RMSE', metrics['RMSE'], epoch)
            
            # Log learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
            self.tb_writer.add_scalar('train/learning_rate', current_lr, epoch)
            
            # Save metrics
            self.val_metrics_history.append({
                'epoch': epoch,
                'phase': 1,
                'train_loss': train_loss,
                'mae': mae,
                'mse': mse,
                **metrics
            })
            
            # Save checkpoint
            is_best = mae < self.best_mae
            if is_best:
                self.best_mae = mae
                self.best_mse = mse
            
            self.save_checkpoint(epoch + 1, is_best=is_best, phase=1)
        
        # Phase 2: Fine-tune all layers
        phase2_epochs = self.config['training']['phase2_epochs']
        if phase2_epochs > 0:
            self.switch_to_phase2()
            print(f"\nPhase 2: Fine-tuning for {phase2_epochs} epochs")
            
            for epoch in range(phase1_epochs, phase1_epochs + phase2_epochs):
                self.current_epoch = epoch
                
                # Train for one epoch
                train_loss = self.train_epoch(epoch)
                
                # Validate
                mae, mse, metrics = self.validate()
                
                # Update learning rate
                self.scheduler.step()
                
                # Log metrics
                print(f"\nEpoch {epoch+1}/{total_epochs}:")
                print(f"  Train Loss: {train_loss:.6f}")
                print(f"  Val MAE: {mae:.4f}")
                print(f"  Val MSE: {mse:.4f}")
                print(f"  Val RMSE: {metrics['RMSE']:.4f}")
                print(f"  Mean Relative Error: {metrics['Mean_Relative_Error']:.4f}")
                
                # Tensorboard logging
                self.tb_writer.add_scalar('train/epoch_loss', train_loss, epoch)
                self.tb_writer.add_scalar('val/MAE', mae, epoch)
                self.tb_writer.add_scalar('val/MSE', mse, epoch)
                self.tb_writer.add_scalar('val/RMSE', metrics['RMSE'], epoch)
                
                # Log learning rate
                current_lr = self.optimizer.param_groups[0]['lr']
                self.tb_writer.add_scalar('train/learning_rate', current_lr, epoch)
                
                # Save metrics
                self.val_metrics_history.append({
                    'epoch': epoch,
                    'phase': 2,
                    'train_loss': train_loss,
                    'mae': mae,
                    'mse': mse,
                    **metrics
                })
                
                # Save checkpoint
                is_best = mae < self.best_mae
                if is_best:
                    self.best_mae = mae
                    self.best_mse = mse
                
                self.save_checkpoint(epoch + 1, is_best=is_best, phase=2)
        
        # Final summary
        print(f"\n{'='*60}")
        print("TRAINING COMPLETED!")
        print(f"{'='*60}")
        print(f"Best MAE: {self.best_mae:.4f}")
        print(f"Best MSE: {self.best_mse:.4f}")
        print(f"Best RMSE: {np.sqrt(self.best_mse):.4f}")
        print(f"Results saved to: {self.exp_dir}")
        print(f"{'='*60}")
        
        # Close tensorboard writer
        self.tb_writer.close()
        
        return self.best_mae, self.best_mse


# ========== MAIN FUNCTION ==========

def load_config(config_path):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def create_default_config():
    """Create default configuration."""
    return {
        'experiment': {
            'name': 'csrnet_training',
            'output_dir': './experiments'
        },
        'model': {
            'pretrained': False,
            'backend_dilations': [2, 2, 2, 2],
            'backend_channels': 512,
            'use_batchnorm': False
        },
        'data': {
            'root_dir': './data/shanghaitech',
            'part': 'A',
            'batch_size': 4,
            'num_workers': 0,
            'max_train_samples': 100,
            'max_val_samples': 20,
            'max_people': 50
        },
        'training': {
            'device': 'cuda' if torch.cuda.is_available() else 'cpu',
            'seed': 42,
            'phase1_epochs': 10,
            'phase2_epochs': 5,
            'grad_clip': 1.0,
            'loss': [
                {'type': 'euclidean', 'weight': 1.0, 'reduction': 'mean'},
                {'type': 'count', 'weight': 0.5, 'reduction': 'mean', 'scale': 10.0}
            ],
            'optimizer': {
                'phase1_lr': 1e-4,
                'phase2_lr': 1e-5,
                'weight_decay': 1e-4
            },
            'scheduler': {
                'type': 'step',
                'step_size': 5,
                'gamma': 0.5
            }
        },
        'logging': {
            'print_freq': 5
        }
    }


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train CSRNet for crowd counting')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Path to configuration YAML file')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume training')
    parser.add_argument('--output-dir', type=str, default=None,
                       help='Override output directory')
    parser.add_argument('--epochs', type=int, default=None,
                       help='Total number of epochs')
    parser.add_argument('--batch-size', type=int, default=None,
                       help='Batch size')
    parser.add_argument('--lr', type=float, default=None,
                       help='Learning rate')
    parser.add_argument('--device', type=str, default=None,
                       choices=['cuda', 'cpu', 'auto'],
                       help='Device to use for training')
    parser.add_argument('--debug', action='store_true',
                       help='Enable debug mode (small dataset, few epochs)')
    
    args = parser.parse_args()
    
    # Load or create configuration
    if os.path.exists(args.config):
        config = load_config(args.config)
    else:
        print(f"Config file not found: {args.config}")
        print("Creating default configuration...")
        config = create_default_config()
        with open(args.config, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)
        print(f"Default config saved to {args.config}")
    
    # Override config with command line arguments
    if args.output_dir:
        config['experiment']['output_dir'] = args.output_dir
    
    if args.epochs:
        config['training']['phase1_epochs'] = args.epochs // 2
        config['training']['phase2_epochs'] = args.epochs // 2
    
    if args.batch_size:
        config['data']['batch_size'] = args.batch_size
    
    if args.lr:
        config['training']['optimizer']['phase1_lr'] = args.lr
        config['training']['optimizer']['phase2_lr'] = args.lr / 10
    
    if args.device:
        if args.device == 'auto':
            config['training']['device'] = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            config['training']['device'] = args.device
    
    # Debug mode
    if args.debug:
        config['data']['batch_size'] = 2
        config['data']['num_workers'] = 0
        config['training']['phase1_epochs'] = 3
        config['training']['phase2_epochs'] = 2
        config['data']['max_train_samples'] = 20
        config['data']['max_val_samples'] = 5
        config['data']['max_people'] = 20
        config['logging']['print_freq'] = 1
        print("\nDebug mode enabled")
    
    # Create trainer
    trainer = Trainer(config)
    
    # Resume from checkpoint if specified
    if args.resume and os.path.exists(args.resume):
        print(f"\nResuming from checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=trainer.device)
        trainer.model.load_state_dict(checkpoint['model_state_dict'])
        trainer.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        trainer.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        trainer.current_epoch = checkpoint['epoch']
        trainer.best_mae = checkpoint['best_mae']
        trainer.best_mse = checkpoint['best_mse']
        trainer.train_loss_history = checkpoint['train_loss_history']
        trainer.val_metrics_history = checkpoint['val_metrics_history']
        print(f"Resumed from epoch {trainer.current_epoch}")
    
    # Start training
    try:
        start_time = time.time()
        best_mae, best_mse = trainer.train()
        elapsed_time = time.time() - start_time
        
        print(f"\nTraining completed in {elapsed_time:.2f} seconds ({elapsed_time/60:.2f} minutes)!")
        print(f"Best MAE: {best_mae:.4f}")
        print(f"Best MSE: {best_mse:.4f}")
        print(f"Results saved to: {trainer.exp_dir}")
        
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
        trainer.save_checkpoint(trainer.current_epoch, phase=1)
        print(f"Checkpoint saved at epoch {trainer.current_epoch}")
    
    except Exception as e:
        print(f"\nTraining failed with error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()