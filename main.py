# crowd_counting_project/main.py
"""
Main entry point for the crowd counting application.
"""

import argparse
import sys
from pathlib import Path


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description='Crowd Counting Application')
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train the model')
    train_parser.add_argument('--config', type=str, default='config.yaml',
                             help='Path to configuration file')
    train_parser.add_argument('--resume', type=str, default=None,
                             help='Path to checkpoint to resume training')
    
    # Inference commands
    image_parser = subparsers.add_parser('image', help='Inference on image')
    image_parser.add_argument('--model', type=str, required=True,
                             help='Path to trained model')
    image_parser.add_argument('--input', type=str, required=True,
                             help='Input image path')
    image_parser.add_argument('--output', type=str, default='./results',
                             help='Output directory')
    
    video_parser = subparsers.add_parser('video', help='Inference on video')
    video_parser.add_argument('--model', type=str, required=True,
                             help='Path to trained model')
    video_parser.add_argument('--input', type=str, required=True,
                             help='Input video path')
    video_parser.add_argument('--output', type=str, default='./results',
                             help='Output directory')
    
    camera_parser = subparsers.add_parser('camera', help='Live camera inference')
    camera_parser.add_argument('--model', type=str, required=True,
                              help='Path to trained model')
    camera_parser.add_argument('--camera', type=int, default=0,
                              help='Camera ID')
    
    # Test command
    test_parser = subparsers.add_parser('test', help='Test components')
    test_parser.add_argument('--component', type=str, choices=['all', 'model', 'dataset', 'density'],
                            default='all', help='Component to test')
    
    args = parser.parse_args()
    
    if args.command == 'train':
        from training.train import main as train_main
        train_args = ['--config', args.config]
        if args.resume:
            train_args.extend(['--resume', args.resume])
        sys.argv = ['training/train.py'] + train_args
        train_main()
    
    elif args.command == 'image':
        from inference.image_infer import main as image_main
        sys.argv = ['inference/image_infer.py', '--model', args.model, 
                   '--input', args.input, '--output', args.output]
        image_main()
    
    elif args.command == 'video':
        print("Video inference not implemented yet")
        # from inference.video_infer import main as video_main
        # video_main()
    
    elif args.command == 'camera':
        from inference.live_camera import main as camera_main
        sys.argv = ['inference/live_camera.py', '--model', args.model,
                   '--camera', str(args.camera)]
        camera_main()
    
    elif args.command == 'test':
        if args.component == 'all' or args.component == 'model':
            print("Testing models...")
            from models.csrnet import test_csrnet
            test_csrnet()
            
            from models.backend import test_backend
            test_backend()
            
            from models.cpp_module import test_cpp_module
            test_cpp_module()
        
        if args.component == 'all' or args.component == 'dataset':
            print("\nTesting dataset...")
            from datasets.shanghai_tech import test_dataset
            test_dataset()
            
            from datasets.transforms import test_transforms
            test_transforms()
        
        if args.component == 'all' or args.component == 'density':
            print("\nTesting density map generation...")
            from utils.density_map import test_density_map_integral
            test_density_map_integral()
    
    else:
        parser.print_help()


if __name__ == "__main__":
    main()