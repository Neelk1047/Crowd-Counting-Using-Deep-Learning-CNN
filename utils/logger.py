# crowd_counting_project/utils/logger.py
"""
Logging utilities for training and inference.
"""

import logging
import sys
import os
from pathlib import Path
from typing import Optional, Dict, Any
import datetime


def setup_logger(
    name: str,
    level: int = logging.INFO,
    log_file: Optional[str] = None,
    format_string: Optional[str] = None,
    propagate: bool = False,
) -> logging.Logger:
    """
    Setup logger with console and file handlers.
    
    Args:
        name: Logger name
        level: Logging level
        log_file: Path to log file (optional)
        format_string: Custom format string
        propagate: Whether to propagate to parent logger
    
    Returns:
        Configured logger
    """
    if format_string is None:
        format_string = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = propagate
    
    # Clear existing handlers
    logger.handlers.clear()
    
    # Create formatter
    formatter = logging.Formatter(format_string)
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler (if log_file is provided)
    if log_file:
        # Create directory if it doesn't exist
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def get_timestamp() -> str:
    """Get current timestamp string."""
    return datetime.datetime.now().strftime('%Y%m%d_%H%M%S')


class TrainingLogger:
    """Logger for training process with metrics tracking."""
    
    def __init__(
        self,
        experiment_name: str,
        output_dir: str = './logs',
        log_to_file: bool = True,
        log_to_console: bool = True,
    ):
        """
        Args:
            experiment_name: Name of experiment
            output_dir: Directory for log files
            log_to_file: Whether to log to file
            log_to_console: Whether to log to console
        """
        self.experiment_name = experiment_name
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = get_timestamp()
        self.log_dir = self.output_dir / f"{experiment_name}_{timestamp}"
        self.log_dir.mkdir(exist_ok=True)
        
        # Setup logger
        self.logger = logging.getLogger(f'training_{experiment_name}')
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        
        # Clear existing handlers
        self.logger.handlers.clear()
        
        # Create formatter
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        
        # Console handler
        if log_to_console:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(logging.INFO)
            console_handler.setFormatter(formatter)
            self.logger.addHandler(console_handler)
        
        # File handler
        if log_to_file:
            log_file = self.log_dir / 'training.log'
            file_handler = logging.FileHandler(log_file)
            file_handler.setLevel(logging.INFO)
            file_handler.setFormatter(formatter)
            self.logger.addHandler(file_handler)
        
        # Metrics storage
        self.metrics_history = {
            'train_loss': [],
            'val_mae': [],
            'val_mse': [],
            'val_rmse': [],
            'learning_rate': [],
            'epoch_times': [],
        }
        
        self.current_epoch = 0
        
        self.logger.info(f"Training logger initialized for experiment: {experiment_name}")
        self.logger.info(f"Log directory: {self.log_dir}")
    
    def log_epoch_start(self, epoch: int, total_epochs: int):
        """Log start of an epoch."""
        self.current_epoch = epoch
        self.logger.info(f"Starting epoch {epoch + 1}/{total_epochs}")
    
    def log_epoch_end(self, 
                     train_loss: float,
                     val_mae: float,
                     val_mse: float,
                     val_rmse: float,
                     learning_rate: float,
                     epoch_time: float):
        """Log end of an epoch with metrics."""
        # Store metrics
        self.metrics_history['train_loss'].append(train_loss)
        self.metrics_history['val_mae'].append(val_mae)
        self.metrics_history['val_mse'].append(val_mse)
        self.metrics_history['val_rmse'].append(val_rmse)
        self.metrics_history['learning_rate'].append(learning_rate)
        self.metrics_history['epoch_times'].append(epoch_time)
        
        # Log to console/file
        self.logger.info(f"Epoch {self.current_epoch + 1} completed:")
        self.logger.info(f"  Train Loss: {train_loss:.6f}")
        self.logger.info(f"  Val MAE: {val_mae:.4f}")
        self.logger.info(f"  Val MSE: {val_mse:.4f}")
        self.logger.info(f"  Val RMSE: {val_rmse:.4f}")
        self.logger.info(f"  Learning Rate: {learning_rate:.6f}")
        self.logger.info(f"  Epoch Time: {epoch_time:.2f}s")
        
        # Save metrics to file
        self._save_metrics()
    
    def log_batch(self, batch_idx: int, total_batches: int, loss: float):
        """Log batch progress."""
        if batch_idx % 10 == 0:  # Log every 10 batches
            progress = (batch_idx + 1) / total_batches * 100
            self.logger.info(f"  Batch {batch_idx + 1}/{total_batches} ({progress:.1f}%) - Loss: {loss:.6f}")
    
    def log_phase_change(self, phase: str, message: str):
        """Log phase change in training."""
        self.logger.info(f"=== PHASE CHANGE: {phase} ===")
        self.logger.info(message)
    
    def log_checkpoint_saved(self, checkpoint_path: str, is_best: bool = False):
        """Log checkpoint save."""
        if is_best:
            self.logger.info(f"Best model saved: {checkpoint_path}")
        else:
            self.logger.info(f"Checkpoint saved: {checkpoint_path}")
    
    def log_config(self, config: Dict[str, Any]):
        """Log configuration."""
        self.logger.info("Configuration:")
        for key, value in config.items():
            if isinstance(value, dict):
                self.logger.info(f"  {key}:")
                for subkey, subvalue in value.items():
                    self.logger.info(f"    {subkey}: {subvalue}")
            else:
                self.logger.info(f"  {key}: {value}")
    
    def log_model_info(self, model_name: str, total_params: int, trainable_params: int):
        """Log model information."""
        self.logger.info(f"Model: {model_name}")
        self.logger.info(f"  Total parameters: {total_params:,}")
        self.logger.info(f"  Trainable parameters: {trainable_params:,}")
    
    def log_dataset_info(self, train_samples: int, val_samples: int):
        """Log dataset information."""
        self.logger.info(f"Dataset Info:")
        self.logger.info(f"  Training samples: {train_samples:,}")
        self.logger.info(f"  Validation samples: {val_samples:,}")
    
    def log_training_complete(self, best_mae: float, best_mse: float):
        """Log training completion."""
        self.logger.info("=" * 50)
        self.logger.info("Training completed!")
        self.logger.info(f"Best MAE: {best_mae:.4f}")
        self.logger.info(f"Best MSE: {best_mse:.4f}")
        self.logger.info("=" * 50)
        
        # Save final metrics
        self._save_final_report(best_mae, best_mse)
    
    def log_warning(self, message: str):
        """Log warning message."""
        self.logger.warning(message)
    
    def log_error(self, message: str, exception: Optional[Exception] = None):
        """Log error message."""
        if exception:
            self.logger.error(f"{message}: {exception}")
        else:
            self.logger.error(message)
    
    def _save_metrics(self):
        """Save metrics to CSV file."""
        import pandas as pd
        
        # Create DataFrame from metrics history
        df = pd.DataFrame({
            'epoch': list(range(1, len(self.metrics_history['train_loss']) + 1)),
            'train_loss': self.metrics_history['train_loss'],
            'val_mae': self.metrics_history['val_mae'],
            'val_mse': self.metrics_history['val_mse'],
            'val_rmse': self.metrics_history['val_rmse'],
            'learning_rate': self.metrics_history['learning_rate'],
            'epoch_time': self.metrics_history['epoch_times'],
        })
        
        # Save to CSV
        csv_path = self.log_dir / 'metrics.csv'
        df.to_csv(csv_path, index=False)
    
    def _save_final_report(self, best_mae: float, best_mse: float):
        """Save final training report."""
        report_path = self.log_dir / 'final_report.txt'
        
        with open(report_path, 'w') as f:
            f.write("=" * 50 + "\n")
            f.write("TRAINING REPORT\n")
            f.write("=" * 50 + "\n\n")
            
            f.write(f"Experiment: {self.experiment_name}\n")
            f.write(f"Timestamp: {get_timestamp()}\n\n")
            
            f.write("FINAL METRICS:\n")
            f.write(f"  Best MAE: {best_mae:.4f}\n")
            f.write(f"  Best MSE: {best_mse:.4f}\n")
            f.write(f"  Best RMSE: {best_mse**0.5:.4f}\n\n")
            
            if self.metrics_history['train_loss']:
                f.write("TRAINING HISTORY:\n")
                f.write(f"  Total epochs: {len(self.metrics_history['train_loss'])}\n")
                f.write(f"  Final train loss: {self.metrics_history['train_loss'][-1]:.6f}\n")
                f.write(f"  Final validation MAE: {self.metrics_history['val_mae'][-1]:.4f}\n")
                f.write(f"  Average epoch time: {np.mean(self.metrics_history['epoch_times']):.2f}s\n")
    
    def get_metrics(self) -> Dict[str, list]:
        """Get metrics history."""
        return self.metrics_history.copy()


def test_logger():
    """Test logger functionality."""
    print("Testing logger...")
    
    # Test basic logger
    logger = setup_logger('test_logger', level=logging.DEBUG)
    logger.debug("Debug message")
    logger.info("Info message")
    logger.warning("Warning message")
    logger.error("Error message")
    
    print("\nTesting TrainingLogger...")
    
    # Test training logger
    train_logger = TrainingLogger(
        experiment_name='test_experiment',
        output_dir='./test_logs',
        log_to_file=True,
        log_to_console=True
    )
    
    # Log various events
    train_logger.log_config({'batch_size': 8, 'learning_rate': 0.001})
    train_logger.log_model_info('CSRNet', 1000000, 500000)
    train_logger.log_dataset_info(1000, 200)
    
    train_logger.log_epoch_start(0, 10)
    train_logger.log_batch(0, 100, 1.234)
    train_logger.log_epoch_end(0.123, 5.67, 8.91, 9.87, 0.001, 120.5)
    
    train_logger.log_phase_change('Phase 2', 'Unfreezing frontend layers')
    train_logger.log_checkpoint_saved('./checkpoints/model.pth', is_best=True)
    train_logger.log_training_complete(4.56, 7.89)
    
    # Cleanup test directory
    import shutil
    if os.path.exists('./test_logs'):
        shutil.rmtree('./test_logs')
    
    print("\nLogger tests completed!")


if __name__ == "__main__":
    import numpy as np  # For _save_final_report
    test_logger()