# train_simple.py
"""
Simple training script without complex imports.
"""

import os
import sys
import yaml
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from tqdm import tqdm
from pathlib import Path

# Add current directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

print(f"Current directory: {current_dir}")
print(f"Python path: {sys.path}")

# Try to import our modules with error handling
def try_import(module_name, class_name=None):
    """Try to import a module or class."""
    try:
        module = __import__(module_name, fromlist=[class_name] if class_name else [])
        if class_name:
            return getattr(module, class_name)
        return module
    except ImportError as e:
        print(f"Warning: Could not import {module_name}.{class_name if class_name else ''}: {e}")
        return None

# Try imports
CSRNet = try_import('models.csrnet', 'create_csrnet')
if CSRNet:
    create_csrnet = CSRNet
else:
    # Create dummy CSRNet
    def create_csrnet(**kwargs):
        class DummyCSRNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = nn.Conv2d(3, 64, 3, padding=1)
                self.conv2 = nn.Conv2d(64, 1, 3, padding=1)
            def forward(self, x):
                x = torch.relu(self.conv1(x))
                return torch.relu(self.conv2(x))
        return DummyCSRNet()

# Create a simple dataset for testing
class DummyDataset(Dataset):
    def __init__(self, num_samples=100, image_size=256):
        self.num_samples = num_samples
        self.image_size = image_size
        
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        # Create random image and density map
        image = torch.randn(3, self.image_size, self.image_size)
        density = torch.randn(1, self.image_size // 8, self.image_size // 8).abs()
        count = density.sum()
        
        return {
            'image': image,
            'density_map': density,
            'count': count
        }

def create_dummy_dataloader(batch_size=4):
    """Create dummy dataloader for testing."""
    dataset = DummyDataset(num_samples=50)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)

def load_config(config_path):
    """Load config from YAML file."""
    if not os.path.exists(config_path):
        print(f"Config file not found: {config_path}")
        # Create default config
        default_config = {
            'experiment': {'name': 'test', 'output_dir': './experiments'},
            'model': {'pretrained': False},
            'data': {'batch_size': 4, 'part': 'A'},
            'training': {
                'device': 'cpu',
                'seed': 42,
                'phase1_epochs': 2,
                'phase2_epochs': 1,
                'loss': [{'type': 'euclidean', 'weight': 1.0}],
                'optimizer': {'phase1_lr': 1e-4, 'phase2_lr': 1e-5},
                'scheduler': {'type': 'step', 'step_size': 1, 'gamma': 0.1}
            },
            'logging': {'print_freq': 1}
        }
        with open(config_path, 'w') as f:
            yaml.dump(default_config, f)
        print(f"Created default config: {config_path}")
        return default_config
    
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--debug', action='store_true')
    args = parser.parse_args()
    
    print("=" * 60)
    print("SIMPLE TRAINING TEST")
    print("=" * 60)
    
    # Load config
    config = load_config(args.config)
    
    # Set device
    device = torch.device(config['training'].get('device', 'cpu'))
    print(f"Using device: {device}")
    
    # Set seed
    torch.manual_seed(config['training'].get('seed', 42))
    
    # Create model
    model = create_csrnet(pretrained=config['model'].get('pretrained', False))
    model = model.to(device)
    print(f"Model created: {model.__class__.__name__}")
    
    # Create dummy dataloaders
    train_loader = create_dummy_dataloader(config['data'].get('batch_size', 4))
    val_loader = create_dummy_dataloader(2)
    
    # Loss and optimizer
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=config['training']['optimizer']['phase1_lr'])
    
    # Simple training loop
    num_epochs = config['training'].get('phase1_epochs', 2)
    
    print(f"\nStarting training for {num_epochs} epochs...")
    
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}')
        for batch in pbar:
            images = batch['image'].to(device)
            densities = batch['density_map'].to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, densities)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
        
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1}: Average Loss = {avg_loss:.4f}")
        
        # Simple validation
        model.eval()
        with torch.no_grad():
            val_loss = 0
            for batch in val_loader:
                images = batch['image'].to(device)
                densities = batch['density_map'].to(device)
                outputs = model(images)
                val_loss += criterion(outputs, densities).item()
            
            avg_val_loss = val_loss / len(val_loader)
            print(f"Epoch {epoch+1}: Validation Loss = {avg_val_loss:.4f}")
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE!")
    print("=" * 60)
    
    # Save model
    save_dir = Path(config['experiment']['output_dir']) / config['experiment']['name']
    save_dir.mkdir(parents=True, exist_ok=True)
    
    model_path = save_dir / 'model.pth'
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': config
    }, model_path)
    
    print(f"Model saved to: {model_path}")

if __name__ == "__main__":
    main()