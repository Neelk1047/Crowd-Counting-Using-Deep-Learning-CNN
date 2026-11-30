# Crowd Counting with CSRNet

A production-ready implementation of CSRNet for crowd counting, trained on the ShanghaiTech dataset.

## Features

- **CSRNet Architecture**: VGG-16 frontend + dilated CNN backend
- **Geometry-adaptive density maps**: Adaptive Gaussian kernels based on k-nearest neighbors
- **Stratified patch sampling**: Balanced training with empty, sparse, and dense patches
- **Multi-phase training**: Freeze frontend, then fine-tune all layers
- **Production features**:
  - Mixed precision training (AMP)
  - Gradient accumulation
  - Early stopping
  - Comprehensive logging (TensorBoard, W&B)
  - Checkpoint management
- **Inference modules**:
  - Single image inference
  - Video inference  
  - Live camera counting

## Installation

```bash
# Clone repository
git clone <repository-url>
cd crowd_counting_project

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt