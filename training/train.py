# crowd_counting_project/training/train.py
"""
Training script for CSRNet crowd counting model.
Includes progressive training with frozen frontend and fine-tuning phases.
"""

import os
import yaml
import argparse
import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from tqdm import tqdm

from ..models.csrnet import create_csrnet
from ..datasets.shanghai_tech import create_dataset
from .losses import create_combined_loss
from .metrics import MAE, MSE, RMSE, compute_metrics
from ..utils.logger import setup_logger
from ..utils.seed import set_seed


class Trainer:
    """CSRNet trainer with progressive training support."""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Args:
            config: Training configuration dictionary
        """
        self.config = config
        self.device = torch.device(config['training']['device'])
        
        # Setup logging
        self.logger = setup_logger('trainer')
        self.setup_experiment()
        
        # Set random seed
        set_seed(config['training'].get('seed', 42))
        
        # Initialize model, dataset, loss, optimizer, scheduler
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
        
    def setup_experiment(self):
        """Setup experiment directory and logging."""
        # Create experiment directory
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
        
        self.logger.info(f"Experiment directory: {self.exp_dir}")
        
    def setup_model(self):
        """Initialize model and move to device."""
        model_config = self.config['model']
        self.model = create_csrnet(
            pretrained=model_config['pretrained'],
            backend_dilations=model_config.get('backend_dilations', [2, 2, 2, 2]),
            backend_channels=model_config.get('backend_channels', 512),
            use_batchnorm=model_config.get('use_batchnorm', False),
        )
        
        # Move model to device
        self.model = self.model.to(self.device)
        
        # Log model info
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.logger.info(f"Model initialized:")
        self.logger.info(f"  Total parameters: {total_params:,}")
        self.logger.info(f"  Trainable parameters: {trainable_params:,}")
        
    def setup_data(self):
        """Initialize datasets and dataloaders."""
        data_config = self.config['data']
        
        # Training dataset
        self.train_loader = create_dataset(
            root_dir=data_config['root_dir'],
            part=data_config['part'],
            split='train',
            patch_size=data_config['patch_size'],
            stride=data_config['stride'],
            batch_size=data_config['batch_size'],
            num_workers=data_config['num_workers'],
            use_stratified_sampling=data_config.get('use_stratified_sampling', True),
            max_samples=data_config.get('max_train_samples', None),
            use_geometry_adaptive=data_config.get('use_geometry_adaptive', True),
        )
        
        # Validation dataset
        self.val_loader = create_dataset(
            root_dir=data_config['root_dir'],
            part=data_config['part'],
            split='test',
            patch_size=data_config['patch_size'],
            stride=data_config['stride'],
            batch_size=data_config['batch_size'],
            num_workers=data_config['num_workers'],
            use_stratified_sampling=False,  # No stratification for validation
            max_samples=data_config.get('max_val_samples', None),
            use_geometry_adaptive=data_config.get('use_geometry_adaptive', True),
        )
        
        self.logger.info(f"Training samples: {len(self.train_loader.dataset)}")
        self.logger.info(f"Validation samples: {len(self.val_loader.dataset)}")
        
    def setup_loss(self):
        """Initialize loss function."""
        loss_configs = self.config['training']['loss']
        self.criterion = create_combined_loss(loss_configs)
        self.logger.info(f"Loss function: {self.criterion}")
        
    def setup_optimizer(self):
        """Initialize optimizer."""
        optimizer_config = self.config['training']['optimizer']
        
        # Phase-specific learning rates
        self.phase1_lr = optimizer_config['phase1_lr']
        self.phase2_lr = optimizer_config['phase2_lr']
        
        # Separate parameters for frontend and backend
        frontend_params = []
        backend_params = []
        
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                if 'frontend' in name:
                    frontend_params.append(param)
                else:
                    backend_params.append(param)
        
        # Create optimizer with different learning rates
        self.optimizer = optim.Adam([
            {'params': frontend_params, 'lr': self.phase1_lr * 0.1},  # Lower LR for frontend
            {'params': backend_params, 'lr': self.phase1_lr}
        ], weight_decay=optimizer_config.get('weight_decay', 1e-4))
        
        self.logger.info(f"Optimizer: Adam")
        self.logger.info(f"Phase 1 LR - Frontend: {self.phase1_lr * 0.1:.6f}, Backend: {self.phase1_lr:.6f}")
        self.logger.info(f"Phase 2 LR: {self.phase2_lr:.6f}")
        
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
            # Default: step scheduler
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=scheduler_config.get('step_size', 30),
                gamma=scheduler_config.get('gamma', 0.1)
            )
        
        self.logger.info(f"Scheduler: {self.scheduler.__class__.__name__}")
        
    def train_epoch(self, epoch: int) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        batch_count = 0
        
        # Progress bar
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch+1}/{self.config["training"]["phase1_epochs"] + self.config["training"]["phase2_epochs"]}')
        
        for batch_idx, batch in enumerate(pbar):
            # Move data to device
            images = batch['images'].to(self.device)
            density_maps = batch['density_maps'].to(self.device)
            counts = batch['counts'].to(self.device)
            
            # Forward pass
            pred_density = self.model(images)
            
            # Compute loss
            loss, loss_dict = self.criterion(
                pred_density=pred_density,
                gt_density=density_maps,
                pred_count=pred_density.sum(dim=[1, 2, 3]),
                gt_count=counts
            )
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            if self.config['training'].get('grad_clip', 0.0) > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config['training']['grad_clip']
                )
            
            self.optimizer.step()
            
            # Update statistics
            total_loss += loss.item()
            batch_count += 1
            
            # Update progress bar
            pbar.set_postfix({
                'loss': loss.item(),
                'avg_loss': total_loss / batch_count
            })
            
            # Log batch loss to tensorboard
            if batch_idx % self.config['logging']['log_interval'] == 0:
                step = epoch * len(self.train_loader) + batch_idx
                self.tb_writer.add_scalar('train/batch_loss', loss.item(), step)
                
                for loss_name, loss_value in loss_dict.items():
                    self.tb_writer.add_scalar(f'train/{loss_name}', loss_value.item(), step)
        
        avg_loss = total_loss / batch_count
        self.train_loss_history.append(avg_loss)
        
        return avg_loss
    
    def validate(self) -> Tuple[float, float, Dict[str, float]]:
        """Validate model on validation set."""
        self.model.eval()
        
        all_pred_counts = []
        all_gt_counts = []
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc='Validation'):
                images = batch['images'].to(self.device)
                density_maps = batch['density_maps'].to(self.device)
                
                # Forward pass
                pred_density = self.model(images)
                
                # Compute counts
                pred_counts = pred_density.sum(dim=[1, 2, 3])
                gt_counts = density_maps.sum(dim=[1, 2, 3])
                
                all_pred_counts.extend(pred_counts.cpu().numpy())
                all_gt_counts.extend(gt_counts.cpu().numpy())
        
        # Convert to numpy arrays
        all_pred_counts = np.array(all_pred_counts)
        all_gt_counts = np.array(all_gt_counts)
        
        # Compute metrics
        metrics = compute_metrics(all_pred_counts, all_gt_counts)
        
        return metrics['MAE'], metrics['MSE'], metrics
    
    def save_checkpoint(self, epoch: int, is_best: bool = False, phase: int = 1):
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
            self.logger.info(f"Saved best model with MAE: {self.best_mae:.4f}, MSE: {self.best_mse:.4f}")
        
        # Save latest checkpoint
        latest_path = self.checkpoint_dir / 'latest_checkpoint.pth'
        torch.save(checkpoint, latest_path)
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.current_epoch = checkpoint['epoch']
        self.best_mae = checkpoint['best_mae']
        self.best_mse = checkpoint['best_mse']
        self.train_loss_history = checkpoint['train_loss_history']
        self.val_metrics_history = checkpoint['val_metrics_history']
        
        self.logger.info(f"Loaded checkpoint from epoch {self.current_epoch}")
        self.logger.info(f"Best MAE: {self.best_mae:.4f}, Best MSE: {self.best_mse:.4f}")
    
    def switch_to_phase2(self):
        """Switch to phase 2 training (fine-tune all layers)."""
        self.logger.info("Switching to Phase 2: Fine-tuning all layers")
        
        # Unfreeze frontend
        self.model.unfreeze_frontend(unfreeze_conv3=True)
        
        # Update optimizer with new learning rates
        frontend_params = []
        backend_params = []
        
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                if 'frontend' in name:
                    frontend_params.append(param)
                else:
                    backend_params.append(param)
        
        # Update optimizer with phase 2 learning rates
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = self.phase2_lr
        
        # Optionally create new scheduler for phase 2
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
                step_size=scheduler_config.get('step_size', 30),
                gamma=scheduler_config.get('gamma', 0.1)
            )
        
        self.logger.info(f"Phase 2 LR: {self.phase2_lr:.6f}")
    
    def train(self):
        """Main training loop."""
        total_epochs = self.config['training']['phase1_epochs'] + self.config['training']['phase2_epochs']
        self.logger.info(f"Starting training for {total_epochs} epochs")
        
        # Phase 1: Train with frozen frontend
        phase1_epochs = self.config['training']['phase1_epochs']
        self.logger.info(f"Phase 1: Training for {phase1_epochs} epochs with frozen frontend")
        
        for epoch in range(self.current_epoch, phase1_epochs):
            self.current_epoch = epoch
            
            # Train for one epoch
            train_loss = self.train_epoch(epoch)
            
            # Validate
            mae, mse, metrics = self.validate()
            
            # Update learning rate
            self.scheduler.step()
            
            # Log metrics
            self.logger.info(f"Epoch {epoch+1}/{phase1_epochs}: "
                           f"Train Loss: {train_loss:.6f}, "
                           f"Val MAE: {mae:.4f}, Val MSE: {mse:.4f}")
            
            # Tensorboard logging
            self.tb_writer.add_scalar('train/epoch_loss', train_loss, epoch)
            self.tb_writer.add_scalar('val/MAE', mae, epoch)
            self.tb_writer.add_scalar('val/MSE', mse, epoch)
            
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
            self.logger.info(f"Phase 2: Fine-tuning for {phase2_epochs} epochs")
            
            for epoch in range(phase1_epochs, phase1_epochs + phase2_epochs):
                self.current_epoch = epoch
                
                # Train for one epoch
                train_loss = self.train_epoch(epoch)
                
                # Validate
                mae, mse, metrics = self.validate()
                
                # Update learning rate
                self.scheduler.step()
                
                # Log metrics
                self.logger.info(f"Epoch {epoch+1}/{total_epochs}: "
                               f"Train Loss: {train_loss:.6f}, "
                               f"Val MAE: {mae:.4f}, Val MSE: {mse:.4f}")
                
                # Tensorboard logging
                self.tb_writer.add_scalar('train/epoch_loss', train_loss, epoch)
                self.tb_writer.add_scalar('val/MAE', mae, epoch)
                self.tb_writer.add_scalar('val/MSE', mse, epoch)
                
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
        self.logger.info(f"Training completed!")
        self.logger.info(f"Best MAE: {self.best_mae:.4f}")
        self.logger.info(f"Best MSE: {self.best_mse:.4f}")
        
        # Close tensorboard writer
        self.tb_writer.close()
        
        return self.best_mae, self.best_mse


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def create_default_config() -> Dict[str, Any]:
    """Create default configuration."""
    return {
        'experiment': {
            'name': 'csrnet_shanghaitech',
            'output_dir': './experiments'
        },
        'model': {
            'pretrained': True,
            'backend_dilations': [2, 2, 2, 2],
            'backend_channels': 512,
            'use_batchnorm': False
        },
        'data': {
            'root_dir': './data/shanghaitech',
            'part': 'A',
            'patch_size': 256,
            'stride': 128,
            'batch_size': 8,
            'num_workers': 4,
            'use_stratified_sampling': True,
            'use_geometry_adaptive': True,
            'max_train_samples': None,
            'max_val_samples': None
        },
        'training': {
            'device': 'cuda' if torch.cuda.is_available() else 'cpu',
            'seed': 42,
            'phase1_epochs': 50,
            'phase2_epochs': 50,
            'grad_clip': 0.0,
            'loss': [
                {'type': 'euclidean', 'weight': 1.0, 'reduction': 'mean'},
                {'type': 'count', 'weight': 0.1, 'reduction': 'mean'}
            ],
            'optimizer': {
                'phase1_lr': 1e-4,
                'phase2_lr': 1e-5,
                'weight_decay': 1e-4
            },
            'scheduler': {
                'type': 'cosine',
                't_max': 50,
                'eta_min': 1e-6
            }
        },
        'logging': {
            'log_interval': 10
        }
    }


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train CSRNet for crowd counting')
    parser.add_argument('--config', type=str, default=None,
                       help='Path to configuration YAML file')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume training')
    parser.add_argument('--output_dir', type=str, default=None,
                       help='Override output directory')
    parser.add_argument('--part', type=str, choices=['A', 'B'], default=None,
                       help='ShanghaiTech part (A or B)')
    parser.add_argument('--epochs', type=int, default=None,
                       help='Total number of epochs')
    
    args = parser.parse_args()
    
    # Load configuration
    if args.config:
        config = load_config(args.config)
    else:
        config = create_default_config()
    
    # Override config with command line arguments
    if args.output_dir:
        config['experiment']['output_dir'] = args.output_dir
    
    if args.part:
        config['data']['part'] = args.part
    
    if args.epochs:
        total_epochs = args.epochs
        # Split equally between phases
        config['training']['phase1_epochs'] = total_epochs // 2
        config['training']['phase2_epochs'] = total_epochs // 2
    
    # Create trainer
    trainer = Trainer(config)
    
    # Resume from checkpoint if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    # Start training
    try:
        best_mae, best_mse = trainer.train()
        print(f"\nTraining completed successfully!")
        print(f"Best MAE: {best_mae:.4f}")
        print(f"Best MSE: {best_mse:.4f}")
        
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