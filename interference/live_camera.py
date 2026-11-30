# crowd_counting_project/inference/live_camera.py
"""
Real-time crowd counting from live camera feed.
"""

import cv2
import torch
import numpy as np
from typing import Optional, Tuple, Dict, Any
import time
from pathlib import Path
import threading
import queue

from ..models.csrnet import create_csrnet
from ..utils.density_map import generate_density_map
from ..utils.visualization import create_density_overlay, create_heatmap


class LiveCameraCounter:
    """Real-time crowd counting from camera feed."""
    
    def __init__(
        self,
        model_path: str,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        camera_id: int = 0,
        frame_width: int = 640,
        frame_height: int = 480,
        confidence_threshold: float = 0.01,
        smoothing_window: int = 5,
        max_fps: int = 30,
        visualize_density: bool = True,
        show_heatmap: bool = True,
        show_overlay: bool = True,
        region_of_interest: Optional[Tuple[int, int, int, int]] = None,
        output_size: Optional[Tuple[int, int]] = None,
        min_count_update_interval: float = 0.1,  # seconds
    ):
        """
        Args:
            model_path: Path to trained CSRNet model checkpoint
            device: 'cuda' or 'cpu'
            camera_id: OpenCV camera ID
            frame_width: Camera frame width
            frame_height: Camera frame height
            confidence_threshold: Minimum density value to count as a person
            smoothing_window: Number of frames for count smoothing
            max_fps: Maximum frames per second for processing
            visualize_density: Show density map visualization
            show_heatmap: Show heatmap overlay
            show_overlay: Show density overlay
            region_of_interest: (x1, y1, x2, y2) ROI coordinates
            output_size: Output display size (width, height)
            min_count_update_interval: Minimum time between count updates
        """
        self.device = torch.device(device)
        self.camera_id = camera_id
        self.confidence_threshold = confidence_threshold
        self.smoothing_window = smoothing_window
        self.max_fps = max_fps
        self.visualize_density = visualize_density
        self.show_heatmap = show_heatmap
        self.show_overlay = show_overlay
        self.region_of_interest = region_of_interest
        self.output_size = output_size
        self.min_count_update_interval = min_count_update_interval
        
        # Initialize counts
        self.count_history = []
        self.current_count = 0
        self.smoothed_count = 0
        
        # FPS tracking
        self.fps_history = []
        self.current_fps = 0
        
        # Timing
        self.last_count_update = 0
        self.frame_count = 0
        self.start_time = time.time()
        
        # Threading
        self.frame_queue = queue.Queue(maxsize=2)
        self.result_queue = queue.Queue(maxsize=2)
        self.running = False
        self.processing_thread = None
        
        # Initialize camera
        self.cap = cv2.VideoCapture(camera_id)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera {camera_id}")
        
        # Set camera properties
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, frame_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, frame_height)
        
        # Get actual frame dimensions
        self.actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Model input size (should match training)
        self.model_input_size = (512, 512)  # CSRNet default
        
        # Load model
        self.model = self._load_model(model_path)
        
        # Preprocessing transform
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(self.device)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(self.device)
        
        print(f"Camera initialized: {self.actual_width}x{self.actual_height}")
        print(f"Model loaded from: {model_path}")
        print(f"Device: {self.device}")
    
    def _load_model(self, model_path: str) -> torch.nn.Module:
        """Load trained CSRNet model."""
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Create model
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
        
        model = create_csrnet(
            pretrained=model_config.get('pretrained', True),
            backend_dilations=model_config.get('backend_dilations', [2, 2, 2, 2]),
            backend_channels=model_config.get('backend_channels', 512),
            use_batchnorm=model_config.get('use_batchnorm', False),
        )
        
        # Load weights
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(self.device)
        model.eval()
        
        print(f"Model loaded successfully")
        return model
    
    def preprocess_frame(self, frame: np.ndarray) -> torch.Tensor:
        """Preprocess frame for model input."""
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Apply ROI if specified
        if self.region_of_interest is not None:
            x1, y1, x2, y2 = self.region_of_interest
            frame_rgb = frame_rgb[y1:y2, x1:x2]
        
        # Resize to model input size
        height, width = self.model_input_size
        frame_resized = cv2.resize(frame_rgb, (width, height))
        
        # Convert to tensor and normalize
        frame_tensor = torch.from_numpy(frame_resized).float() / 255.0
        frame_tensor = frame_tensor.permute(2, 0, 1).unsqueeze(0)  # (1, 3, H, W)
        frame_tensor = frame_tensor.to(self.device)
        
        # Normalize with ImageNet stats
        frame_tensor = (frame_tensor - self.mean) / self.std
        
        return frame_tensor
    
    def postprocess_density(self, density_map: torch.Tensor, original_shape: Tuple[int, int]) -> np.ndarray:
        """Postprocess density map for visualization."""
        # Convert to numpy
        density_np = density_map.squeeze().cpu().numpy()
        
        # Resize to original frame dimensions
        if self.region_of_interest is not None:
            target_height = self.region_of_interest[3] - self.region_of_interest[1]
            target_width = self.region_of_interest[2] - self.region_of_interest[0]
        else:
            target_height, target_width = original_shape[:2]
        
        density_resized = cv2.resize(density_np, (target_width, target_height))
        
        # Apply confidence threshold to prevent hallucinations
        density_resized[density_resized < self.confidence_threshold] = 0
        
        return density_resized
    
    def compute_count(self, density_map: np.ndarray) -> float:
        """Compute count from density map with temporal smoothing."""
        # Sum density map to get raw count
        raw_count = np.sum(density_map)
        
        # Add to history for smoothing
        self.count_history.append(raw_count)
        if len(self.count_history) > self.smoothing_window:
            self.count_history.pop(0)
        
        # Compute smoothed count
        if len(self.count_history) > 0:
            smoothed_count = np.mean(self.count_history)
        else:
            smoothed_count = raw_count
        
        # Only update if enough time has passed
        current_time = time.time()
        if current_time - self.last_count_update >= self.min_count_update_interval:
            self.smoothed_count = smoothed_count
            self.last_count_update = current_time
        
        return self.smoothed_count
    
    def process_frame(self, frame: np.ndarray) -> Dict[str, Any]:
        """Process single frame through model."""
        # Store original frame for visualization
        original_frame = frame.copy()
        
        # Preprocess
        with torch.no_grad():
            input_tensor = self.preprocess_frame(frame)
            
            # Inference
            density_pred = self.model(input_tensor)
            
            # Get count
            count = density_pred.sum().item()
            
            # Postprocess density map
            density_map = self.postprocess_density(density_pred, frame.shape)
        
        # Compute smoothed count
        smoothed_count = self.compute_count(density_map)
        
        return {
            'original_frame': original_frame,
            'density_map': density_map,
            'raw_count': count,
            'smoothed_count': smoothed_count,
            'frame_shape': frame.shape
        }
    
    def processing_loop(self):
        """Processing thread loop."""
        while self.running:
            try:
                # Get frame from queue with timeout
                frame = self.frame_queue.get(timeout=0.1)
                
                # Process frame
                result = self.process_frame(frame)
                
                # Put result in queue
                self.result_queue.put(result)
                
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Processing error: {e}")
                continue
    
    def draw_overlay(self, frame: np.ndarray, result: Dict[str, Any]) -> np.ndarray:
        """Draw overlay information on frame."""
        frame_overlay = frame.copy()
        
        # Draw ROI if specified
        if self.region_of_interest is not None:
            x1, y1, x2, y2 = self.region_of_interest
            cv2.rectangle(frame_overlay, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # Get count
        count = result['smoothed_count']
        
        # Create count text
        count_text = f"Count: {count:.1f}"
        
        # Determine text color based on density
        if count < 5:
            text_color = (0, 255, 0)  # Green
        elif count < 15:
            text_color = (0, 255, 255)  # Yellow
        else:
            text_color = (0, 0, 255)  # Red
        
        # Draw count background
        text_size = cv2.getTextSize(count_text, cv2.FONT_HERSHEY_SIMPLEX, 1.5, 3)[0]
        text_x = 10
        text_y = 50
        cv2.rectangle(frame_overlay, 
                     (text_x - 5, text_y - text_size[1] - 5),
                     (text_x + text_size[0] + 5, text_y + 5),
                     (0, 0, 0), -1)
        
        # Draw count text
        cv2.putText(frame_overlay, count_text, (text_x, text_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, text_color, 3)
        
        # Draw FPS
        fps_text = f"FPS: {self.current_fps:.1f}"
        cv2.putText(frame_overlay, fps_text, (text_x, text_y + 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Draw confidence threshold
        conf_text = f"Thresh: {self.confidence_threshold:.3f}"
        cv2.putText(frame_overlay, conf_text, (text_x, text_y + 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        # Add density visualization if enabled
        if self.visualize_density and 'density_map' in result:
            density_map = result['density_map']
            
            if self.show_heatmap:
                # Create heatmap overlay
                heatmap = create_heatmap(density_map)
                if self.region_of_interest is not None:
                    x1, y1, x2, y2 = self.region_of_interest
                    # Resize heatmap to ROI size
                    heatmap = cv2.resize(heatmap, (x2 - x1, y2 - y1))
                    # Overlay heatmap on ROI
                    roi = frame_overlay[y1:y2, x1:x2]
                    frame_overlay[y1:y2, x1:x2] = cv2.addWeighted(
                        roi, 0.7, heatmap, 0.3, 0
                    )
                else:
                    # Overlay heatmap on entire frame
                    heatmap = cv2.resize(heatmap, (frame_overlay.shape[1], frame_overlay.shape[0]))
                    frame_overlay = cv2.addWeighted(frame_overlay, 0.7, heatmap, 0.3, 0)
            
            if self.show_overlay:
                # Create density overlay
                overlay = create_density_overlay(density_map)
                if self.region_of_interest is not None:
                    x1, y1, x2, y2 = self.region_of_interest
                    overlay_resized = cv2.resize(overlay, (x2 - x1, y2 - y1))
                    frame_overlay[y1:y2, x1:x2] = overlay_resized
                else:
                    overlay_resized = cv2.resize(overlay, (frame_overlay.shape[1], frame_overlay.shape[0]))
                    frame_overlay = overlay_resized
        
        return frame_overlay
    
    def update_fps(self):
        """Update FPS calculation."""
        self.frame_count += 1
        current_time = time.time()
        elapsed = current_time - self.start_time
        
        if elapsed >= 1.0:  # Update FPS every second
            self.current_fps = self.frame_count / elapsed
            self.fps_history.append(self.current_fps)
            if len(self.fps_history) > 10:
                self.fps_history.pop(0)
            
            # Reset counters
            self.frame_count = 0
            self.start_time = current_time
    
    def run(self):
        """Main camera loop."""
        self.running = True
        
        # Start processing thread
        self.processing_thread = threading.Thread(target=self.processing_loop)
        self.processing_thread.daemon = True
        self.processing_thread.start()
        
        print("Starting live camera inference...")
        print("Press 'q' to quit")
        print("Press 't' to toggle density visualization")
        print("Press 'h' to toggle heatmap")
        print("Press 'o' to toggle overlay")
        print("Press '+' to increase confidence threshold")
        print("Press '-' to decrease confidence threshold")
        print("Press 'r' to reset ROI")
        print("Press 's' to select ROI (click and drag)")
        
        # ROI selection state
        selecting_roi = False
        roi_start = None
        roi_end = None
        
        def mouse_callback(event, x, y, flags, param):
            """Mouse callback for ROI selection."""
            nonlocal selecting_roi, roi_start, roi_end
            
            if event == cv2.EVENT_LBUTTONDOWN:
                selecting_roi = True
                roi_start = (x, y)
                roi_end = (x, y)
            
            elif event == cv2.EVENT_MOUSEMOVE:
                if selecting_roi:
                    roi_end = (x, y)
            
            elif event == cv2.EVENT_LBUTTONUP:
                selecting_roi = False
                roi_end = (x, y)
                
                # Ensure ROI is valid
                x1, y1 = roi_start
                x2, y2 = roi_end
                x1, x2 = min(x1, x2), max(x1, x2)
                y1, y2 = min(y1, y2), max(y1, y2)
                
                # Minimum ROI size
                min_size = 50
                if abs(x2 - x1) >= min_size and abs(y2 - y1) >= min_size:
                    self.region_of_interest = (x1, y1, x2, y2)
                    print(f"ROI set: {self.region_of_interest}")
                else:
                    print("ROI too small, ignoring")
                    self.region_of_interest = None
        
        # Create window and set mouse callback
        window_name = "Live Crowd Counting"
        cv2.namedWindow(window_name)
        cv2.setMouseCallback(window_name, mouse_callback)
        
        # Frame rate limiting
        frame_interval = 1.0 / self.max_fps
        last_frame_time = time.time()
        
        try:
            while self.running:
                current_time = time.time()
                if current_time - last_frame_time < frame_interval:
                    time.sleep(0.001)  # Small sleep to prevent CPU hogging
                    continue
                
                # Capture frame
                ret, frame = self.cap.read()
                if not ret:
                    print("Failed to grab frame")
                    break
                
                # Update FPS
                self.update_fps()
                
                # Draw ROI selection if in progress
                display_frame = frame.copy()
                if selecting_roi and roi_start and roi_end:
                    cv2.rectangle(display_frame, roi_start, roi_end, (255, 0, 0), 2)
                
                # Put frame in processing queue if not full
                if not self.frame_queue.full():
                    self.frame_queue.put(frame)
                
                # Get result if available
                result = None
                try:
                    result = self.result_queue.get_nowait()
                except queue.Empty:
                    pass
                
                # Draw overlay if we have result
                if result is not None:
                    display_frame = self.draw_overlay(display_frame, result)
                
                # Resize output if specified
                if self.output_size:
                    display_frame = cv2.resize(display_frame, self.output_size)
                
                # Show frame
                cv2.imshow(window_name, display_frame)
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('t'):
                    self.visualize_density = not self.visualize_density
                    print(f"Density visualization: {'ON' if self.visualize_density else 'OFF'}")
                elif key == ord('h'):
                    self.show_heatmap = not self.show_heatmap
                    print(f"Heatmap: {'ON' if self.show_heatmap else 'OFF'}")
                elif key == ord('o'):
                    self.show_overlay = not self.show_overlay
                    print(f"Overlay: {'ON' if self.show_overlay else 'OFF'}")
                elif key == ord('+'):
                    self.confidence_threshold += 0.001
                    print(f"Confidence threshold: {self.confidence_threshold:.3f}")
                elif key == ord('-'):
                    self.confidence_threshold = max(0.0, self.confidence_threshold - 0.001)
                    print(f"Confidence threshold: {self.confidence_threshold:.3f}")
                elif key == ord('r'):
                    self.region_of_interest = None
                    print("ROI reset")
                elif key == ord('s'):
                    print("Click and drag to select ROI. Press any key when done.")
                
                last_frame_time = current_time
        
        except KeyboardInterrupt:
            print("\nInterrupted by user")
        
        finally:
            self.running = False
            if self.processing_thread:
                self.processing_thread.join(timeout=1.0)
            
            self.cap.release()
            cv2.destroyAllWindows()
            print("Camera released")


def main():
    """Main function for live camera inference."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Live camera crowd counting')
    parser.add_argument('--model', type=str, required=True,
                       help='Path to trained model checkpoint')
    parser.add_argument('--camera', type=int, default=0,
                       help='Camera ID (default: 0)')
    parser.add_argument('--width', type=int, default=640,
                       help='Camera width (default: 640)')
    parser.add_argument('--height', type=int, default=480,
                       help='Camera height (default: 480)')
    parser.add_argument('--device', type=str, default='auto',
                       choices=['auto', 'cuda', 'cpu'],
                       help='Device to run inference on (default: auto)')
    parser.add_argument('--threshold', type=float, default=0.01,
                       help='Confidence threshold (default: 0.01)')
    parser.add_argument('--fps', type=int, default=15,
                       help='Maximum processing FPS (default: 15)')
    parser.add_argument('--smoothing', type=int, default=5,
                       help='Count smoothing window (default: 5)')
    parser.add_argument('--output-width', type=int, default=None,
                       help='Output display width')
    parser.add_argument('--output-height', type=int, default=None,
                       help='Output display height')
    parser.add_argument('--no-visualize', action='store_true',
                       help='Disable density visualization')
    parser.add_argument('--roi', type=str, default=None,
                       help='ROI coordinates: x1,y1,x2,y2')
    
    args = parser.parse_args()
    
    # Determine device
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    
    # Parse ROI if provided
    roi = None
    if args.roi:
        try:
            coords = list(map(int, args.roi.split(',')))
            if len(coords) == 4:
                roi = tuple(coords)
            else:
                print(f"Invalid ROI format: {args.roi}. Using full frame.")
        except ValueError:
            print(f"Invalid ROI format: {args.roi}. Using full frame.")
    
    # Output size
    output_size = None
    if args.output_width and args.output_height:
        output_size = (args.output_width, args.output_height)
    
    # Create counter
    counter = LiveCameraCounter(
        model_path=args.model,
        device=device,
        camera_id=args.camera,
        frame_width=args.width,
        frame_height=args.height,
        confidence_threshold=args.threshold,
        smoothing_window=args.smoothing,
        max_fps=args.fps,
        visualize_density=not args.no_visualize,
        show_heatmap=True,
        show_overlay=True,
        region_of_interest=roi,
        output_size=output_size,
    )
    
    # Run
    counter.run()


if __name__ == "__main__":
    main()