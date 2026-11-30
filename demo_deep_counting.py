# demo_crowd_counting.py
"""
Crowd Counting Demo - Shows project capabilities without training.
"""

import torch
import torch.nn as nn
import numpy as np
import cv2
import time
from pathlib import Path
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

print("=" * 70)
print("CROWD COUNTING PROJECT - DEMO")
print("=" * 70)

# ========== MODEL DEFINITION ==========

class CSRNetDemo(nn.Module):
    """Demo CSRNet model for visualization."""
    def __init__(self):
        super().__init__()
        # Simplified CSRNet-like architecture
        self.frontend = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, stride=2),
            
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, stride=2),
            
            nn.Conv2d(128, 256, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(),
        )
        
        # Dilated backend
        self.backend = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=2, dilation=2),
            nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=2, dilation=2),
            nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=2, dilation=2),
            nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=2, dilation=2),
            nn.ReLU(),
            nn.Conv2d(256, 1, 1)
        )
        
    def forward(self, x):
        x = self.frontend(x)
        x = self.backend(x)
        return torch.relu(x)  # Non-negative density

# ========== DENSITY MAP GENERATION ==========

def generate_sample_density_map(size=(128, 128), n_people=15):
    """Generate a sample density map with people as Gaussian blobs."""
    density = np.zeros(size, dtype=np.float32)
    h, w = size
    
    for _ in range(n_people):
        # Random position
        x = np.random.randint(20, w-20)
        y = np.random.randint(20, h-20)
        
        # Create Gaussian blob
        for dx in range(-10, 11):
            for dy in range(-10, 11):
                nx, ny = x + dx, y + dy
                if 0 <= nx < w and 0 <= ny < h:
                    distance = np.sqrt(dx**2 + dy**2)
                    if distance < 8:
                        weight = np.exp(-distance**2 / 8.0)
                        density[ny, nx] += weight * 0.3
    
    return density

# ========== VISUALIZATION FUNCTIONS ==========

def plot_density_comparison():
    """Show density map generation process."""
    print("\n1. Density Map Generation Demo")
    print("-" * 40)
    
    # Generate sample density map
    density_map = generate_sample_density_map(n_people=25)
    total_count = density_map.sum()
    
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    
    # 1. Point locations
    points_img = np.zeros((128, 128, 3), dtype=np.uint8)
    # Simulate some points
    for _ in range(25):
        x, y = np.random.randint(20, 108, 2)
        cv2.circle(points_img, (x, y), 3, (0, 255, 0), -1)
    
    axes[0].imshow(points_img)
    axes[0].set_title('Point Annotations\n(25 people)')
    axes[0].axis('off')
    
    # 2. Binary map
    binary_map = (density_map > 0).astype(np.float32)
    axes[1].imshow(binary_map, cmap='gray')
    axes[1].set_title('Binary Head Map')
    axes[1].axis('off')
    
    # 3. Gaussian kernels
    axes[2].imshow(density_map, cmap='hot')
    axes[2].set_title('Gaussian Kernels\n(Geometry-adaptive)')
    axes[2].axis('off')
    
    # 4. Final density map
    axes[3].imshow(density_map, cmap='jet')
    axes[3].set_title(f'Final Density Map\nTotal count: {total_count:.1f}')
    axes[3].axis('off')
    
    plt.tight_layout()
    plt.savefig('demo_density_generation.png', dpi=120, bbox_inches='tight')
    print("✓ Density map visualization saved: demo_density_generation.png")
    plt.show()

def visualize_model_architecture():
    """Visualize CSRNet architecture."""
    print("\n2. CSRNet Architecture")
    print("-" * 40)
    
    model = CSRNetDemo()
    
    # Create diagram
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Draw architecture
    layers = [
        ("Input\n(3×512×512)", 512),
        ("Conv3-64 + ReLU\nConv3-64 + ReLU", 512),
        ("MaxPool 2×2", 256),
        ("Conv3-128 + ReLU\nConv3-128 + ReLU", 256),
        ("MaxPool 2×2", 128),
        ("Conv3-256 + ReLU\nConv3-256 + ReLU\nConv3-256 + ReLU", 128),
        ("Dilated Conv3-256 (d=2)\n×4 + ReLU", 128),
        ("Conv1-1", 128),
        ("Output\n(1×128×128)", 128)
    ]
    
    y_pos = 0
    for i, (name, size) in enumerate(layers):
        # Draw box
        box_width = size / 10
        box = plt.Rectangle((400 - box_width/2, y_pos), box_width, 30, 
                          facecolor='lightblue', edgecolor='black', linewidth=2)
        ax.add_patch(box)
        
        # Add text
        plt.text(400, y_pos + 15, name, ha='center', va='center', fontsize=9)
        
        # Draw arrow
        if i < len(layers) - 1:
            plt.arrow(400, y_pos + 30, 0, 20, head_width=10, head_length=5, 
                     fc='black', ec='black')
        
        y_pos += 50
    
    # Add annotations
    plt.text(400, y_pos + 10, "CSRNet: VGG Frontend + Dilated Backend", 
             ha='center', fontsize=12, fontweight='bold')
    plt.text(100, 100, "Key Features:", fontsize=10, fontweight='bold')
    plt.text(100, 80, "• VGG-16 frontend (pretrained)", fontsize=9)
    plt.text(100, 65, "• Dilated convolutions (d=2)", fontsize=9)
    plt.text(100, 50, "• Large receptive field", fontsize=9)
    plt.text(100, 35, "• Output: density map", fontsize=9)
    plt.text(100, 20, "• Count = sum(density_map)", fontsize=9)
    
    ax.set_xlim(0, 800)
    ax.set_ylim(0, y_pos + 50)
    ax.axis('off')
    
    plt.tight_layout()
    plt.savefig('demo_architecture.png', dpi=120, bbox_inches='tight')
    print("✓ Architecture diagram saved: demo_architecture.png")
    plt.show()

def live_camera_demo():
    """Live camera demo with simulated crowd counting."""
    print("\n3. Live Camera Demo")
    print("-" * 40)
    print("Note: This simulates crowd counting. Real model requires training.")
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("✗ Camera not available. Using simulated feed.")
        # Create simulated video
        return simulated_demo()
    
    print("✓ Camera detected")
    print("Press 'q' to quit, 's' to save screenshot")
    
    # Create model for demo (not trained)
    model = CSRNetDemo()
    model.eval()
    
    # Variables for demo
    frame_count = 0
    start_time = time.time()
    simulated_counts = []
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        # Calculate FPS
        elapsed = time.time() - start_time
        fps = frame_count / elapsed if elapsed > 0 else 0
        
        # Resize frame for processing
        display_frame = frame.copy()
        h, w = frame.shape[:2]
        
        # Create info overlay
        overlay = display_frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 100), (0, 0, 0), -1)
        display_frame = cv2.addWeighted(overlay, 0.6, display_frame, 0.4, 0)
        
        # Simulate crowd counting (in real system, this would be model prediction)
        # Generate random count with some temporal consistency
        if len(simulated_counts) < 10:
            base_count = np.random.randint(0, 20)
        else:
            base_count = np.mean(simulated_counts[-5:])
        
        # Add noise and movement
        movement = np.sum(cv2.absdiff(frame, prev_frame) if 'prev_frame' in locals() else 0) / 10000
        noise = np.sin(frame_count / 30) * 3
        count = max(0, base_count + noise + movement)
        
        simulated_counts.append(count)
        if len(simulated_counts) > 20:
            simulated_counts.pop(0)
        
        # Smooth the count
        smoothed_count = np.mean(simulated_counts[-5:]) if len(simulated_counts) >= 5 else count
        
        # Determine color based on density
        if smoothed_count < 5:
            color = (0, 255, 0)  # Green
            status = "Sparse"
        elif smoothed_count < 15:
            color = (0, 255, 255)  # Yellow
            status = "Moderate"
        else:
            color = (0, 0, 255)  # Red
            status = "Crowded"
        
        # Draw UI
        cv2.putText(display_frame, "CROWD COUNTING DEMO", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(display_frame, f"People: {smoothed_count:.1f}", (10, 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
        cv2.putText(display_frame, f"Status: {status}", (w - 200, 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(display_frame, f"FPS: {fps:.1f}", (w - 100, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        # Draw "heat spots" where people might be
        heatmap_overlay = display_frame.copy()
        for i in range(int(smoothed_count)):
            if i < 15:  # Limit number of circles
                x = np.random.randint(50, w-50)
                y = np.random.randint(100, h-50)
                radius = np.random.randint(20, 40)
                cv2.circle(heatmap_overlay, (x, y), radius, color, 2)
                cv2.circle(heatmap_overlay, (x, y), 5, (0, 255, 0), -1)
        
        display_frame = cv2.addWeighted(heatmap_overlay, 0.3, display_frame, 0.7, 0)
        
        # Instructions
        cv2.putText(display_frame, "Press 'q' to quit | 's' to save", 
                   (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.imshow('Crowd Counting Live Demo', display_frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"demo_screenshot_{timestamp}.jpg"
            cv2.imwrite(filename, display_frame)
            print(f"✓ Screenshot saved: {filename}")
        
        prev_frame = frame.copy()
    
    cap.release()
    cv2.destroyAllWindows()

def simulated_demo():
    """Simulated demo when camera is not available."""
    print("Running simulated demo...")
    
    # Create simulated frames
    for i in range(100):
        # Create a blank frame
        frame = np.random.randint(50, 200, (480, 640, 3), dtype=np.uint8)
        
        # Add some "people" as circles
        n_people = np.random.randint(0, 25)
        for _ in range(n_people):
            x = np.random.randint(50, 590)
            y = np.random.randint(50, 430)
            radius = np.random.randint(10, 25)
            cv2.circle(frame, (x, y), radius, (0, 0, 255), 2)
        
        # Add UI
        cv2.putText(frame, "SIMULATED DEMO - No Camera", (50, 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(frame, f"Detected People: {n_people}", (50, 100),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        cv2.putText(frame, "Press 'q' to continue", (50, 450),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)
        
        cv2.imshow('Crowd Counting Demo (Simulated)', frame)
        
        if cv2.waitKey(100) & 0xFF == ord('q'):
            break
    
    cv2.destroyAllWindows()

def showcase_features():
    """Showcase project features."""
    print("\n4. Project Features Showcase")
    print("-" * 40)
    
    features = [
        "✓ CSRNet Architecture",
        "  - VGG-16 frontend (pretrained)",
        "  - Dilated convolutions for large receptive field",
        "  - Fully convolutional network",
        "",
        "✓ Advanced Training Pipeline",
        "  - Two-phase training (freeze then fine-tune)",
        "  - Stratified patch sampling",
        "  - Geometry-adaptive density maps",
        "  - Combined loss (Euclidean + Count)",
        "",
        "✓ Real-time Inference",
        "  - Live camera counting",
        "  - Image and video processing",
        "  - Confidence thresholding",
        "  - Temporal smoothing",
        "",
        "✓ Production Features",
        "  - TensorBoard logging",
        "  - Checkpoint management",
        "  - Early stopping",
        "  - Model export (PyTorch/ONNX)",
    ]
    
    for feature in features:
        print(feature)
    
    print("\n" + "=" * 70)
    print("GETTING STARTED")
    print("=" * 70)
    print("\nTo train your own model:")
    print("1. Download ShanghaiTech dataset")
    print("2. python train_production.py --config config.yaml")
    print("\nFor live counting:")
    print("python inference/live_camera.py --model experiments/.../best_model.pth")

def main():
    """Main demo function."""
    print("\n" + "=" * 70)
    print("DEMO MENU")
    print("=" * 70)
    print("1. Show density map generation")
    print("2. Visualize CSRNet architecture")
    print("3. Live camera demo (simulated)")
    print("4. Showcase project features")
    print("5. Run all demos")
    print("6. Exit")
    
    while True:
        choice = input("\nEnter choice (1-6): ").strip()
        
        if choice == '1':
            plot_density_comparison()
        elif choice == '2':
            visualize_model_architecture()
        elif choice == '3':
            live_camera_demo()
        elif choice == '4':
            showcase_features()
        elif choice == '5':
            plot_density_comparison()
            visualize_model_architecture()
            live_camera_demo()
            showcase_features()
        elif choice == '6':
            print("\nThank you for viewing the Crowd Counting Demo!")
            break
        else:
            print("Invalid choice. Please enter 1-6.")

if __name__ == "__main__":
    main()