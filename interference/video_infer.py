# crowd_counting_project/inference/video_infer.py
"""
Video inference for crowd counting.
"""

import cv2
import torch
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any
import time

from ..models.csrnet import create_csrnet
from ..utils.visualization import create_density_overlay


class VideoInference:
    """Inference pipeline for videos."""
    
    def __init__(self, model_path: str, device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = torch.device(device)
        self.model = self._load_model(model_path)
        
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(self.device)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(self.device)
    
    def _load_model(self, model_path: str):
        checkpoint = torch.load(model_path, map_location=self.device)
        model = create_csrnet()
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(self.device)
        model.eval()
        return model
    
    def process_video(self, input_path: str, output_path: str, show: bool = True):
        """Process a video file."""
        cap = cv2.VideoCapture(input_path)
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        start_time = time.time()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process frame
            result = self.process_frame(frame)
            
            # Create overlay
            overlay = create_density_overlay(frame, result['density_map'], alpha=0.6)
            
            # Add count text
            count = result['count']
            cv2.putText(overlay, f'Count: {count:.1f}', (20, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Write frame
            out.write(overlay)
            
            if show:
                cv2.imshow('Video Inference', overlay)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
            frame_count += 1
        
        # Cleanup
        cap.release()
        out.release()
        if show:
            cv2.destroyAllWindows()
        
        elapsed = time.time() - start_time
        print(f"Processed {frame_count} frames in {elapsed:.1f}s ({frame_count/elapsed:.1f} FPS)")
    
    def process_frame(self, frame: np.ndarray) -> Dict[str, Any]:
        """Process single frame."""
        # Preprocess
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_tensor = torch.from_numpy(frame_rgb).float() / 255.0
        frame_tensor = frame_tensor.permute(2, 0, 1).unsqueeze(0).to(self.device)
        frame_tensor = (frame_tensor - self.mean) / self.std
        
        # Inference
        with torch.no_grad():
            density_pred = self.model(frame_tensor)
        
        # Postprocess
        density_np = density_pred.squeeze().cpu().numpy()
        density_resized = cv2.resize(density_np, (frame.shape[1], frame.shape[0]))
        
        return {
            'density_map': density_resized,
            'count': np.sum(density_resized)
        }


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Video inference')
    parser.add_argument('--model', required=True, help='Model path')
    parser.add_argument('--input', required=True, help='Input video')
    parser.add_argument('--output', default='output.mp4', help='Output video')
    parser.add_argument('--no-show', action='store_true', help='Disable display')
    
    args = parser.parse_args()
    
    inference = VideoInference(args.model)
    inference.process_video(args.input, args.output, show=not args.no_show)


if __name__ == "__main__":
    main()