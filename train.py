import argparse
import os
import sys
from pathlib import Path
import torch
import cv2 as cv
import numpy as np
from ultralytics import YOLO
import yaml

def create_dataset_yaml():
    """Create the correct dataset YAML configuration file."""
    dataset_config = {
        'path': './Dataset',  # Root directory
        'train': 'images/train',     # Train images directory (relative to path)
        'val': 'images/val',         # Validation images directory (relative to path)
        
        # Class names for two-wheeler violations
        'names': {
            0: 'person',
            1: 'motorbike', 
            2: 'helmet',
            3: 'no_helmet',
            4: 'triple_riding'
        }
    }
    
    # Save the configuration
    yaml_path = 'Dataset/dataset.yaml'
    with open(yaml_path, 'w') as f:
        yaml.dump(dataset_config, f, default_flow_style=False)
    
    print(f"✓ Dataset configuration created: {yaml_path}")
    return yaml_path

def validate_project_structure():
    """Validate the project folder structure and required files."""
    required_dirs = ['Dataset', 'Dataset/images', 'Dataset/images/train', 'Dataset/images/val', 
                     'Dataset/labels', 'Dataset/labels/train', 'Dataset/labels/val']
    
    print("Validating project structure...")
    
    # Check directories
    for dir_path in required_dirs:
        if not os.path.exists(dir_path):
            print(f"❌ Missing directory: {dir_path}")
            print(f"Creating directory: {dir_path}")
            os.makedirs(dir_path, exist_ok=True)
        else:
            print(f"✓ Found directory: {dir_path}")
    
    # Check if train and val directories have content
    train_images = len([f for f in os.listdir('Dataset/images/train') if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
    val_images = len([f for f in os.listdir('Dataset/images/val') if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
    
    train_labels = len([f for f in os.listdir('Dataset/labels/train') if f.lower().endswith('.txt')])
    val_labels = len([f for f in os.listdir('Dataset/labels/val') if f.lower().endswith('.txt')])
    
    print(f"✓ Training images found: {train_images}")
    print(f"✓ Validation images found: {val_images}")
    print(f"✓ Training labels found: {train_labels}")
    print(f"✓ Validation labels found: {val_labels}")
    
    if train_images == 0:
        print("\n⚠ WARNING: No training images found!")
        print("Please add your training images to Dataset/images/train/")
        print("And corresponding label files to Dataset/labels/train/")
        return False
    
    if val_images == 0:
        print("\n⚠ WARNING: No validation images found!")
        print("Please add your validation images to Dataset/images/val/")
        print("And corresponding label files to Dataset/labels/val/")
        return False
    
    return True

def parse_arguments():
    """Parse command line arguments for training configuration."""
    parser = argparse.ArgumentParser(description='Train YOLO model for two-wheeler violations')
    
    parser.add_argument('--data', type=str, default='Dataset/dataset.yaml',
                       help='Path to dataset YAML file')
    parser.add_argument('--model', type=str, default='yolov8n.pt',
                       help='Model architecture')
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of training epochs')
    parser.add_argument('--batch', type=int, default=16,
                       help='Batch size for training')
    parser.add_argument('--imgsz', type=int, default=640,
                       help='Input image size')
    parser.add_argument('--device', type=str, default='',
                       help='Device to run on')
    parser.add_argument('--project', type=str, default='runs/detect',
                       help='Project directory to save results')
    parser.add_argument('--name', type=str, default='violation_detection',
                       help='Experiment name')
    
    return parser.parse_args()

def setup_training_environment():
    """Set up the training environment and check dependencies."""
    print("\nSetting up training environment...")
    
    if torch.cuda.is_available():
        device_name = torch.cuda.get_device_name()
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"✓ CUDA available: {device_name}")
        print(f"✓ GPU memory: {gpu_memory:.1f} GB")
        device = '0'
    else:
        print("⚠ CUDA not available, training will use CPU")
        device = 'cpu'
    
    print(f"✓ OpenCV version: {cv.__version__}")
    os.makedirs('runs', exist_ok=True)
    
    return device

def train_violation_detection_model(args):
    """Train the two-wheeler violation detection model."""
    print("="*60)
    print("TWO-WHEELER VIOLATION DETECTION MODEL TRAINING")
    print("="*60)
    
    # Validate project structure
    if not validate_project_structure():
        print("\n❌ Project structure validation failed!")
        print("\nTo fix this issue:")
        print("1. Add your training images to Dataset/images/train/")
        print("2. Add your validation images to Dataset/images/val/")
        print("3. Add corresponding YOLO format label files to Dataset/labels/train/ and Dataset/labels/val/")
        print("4. Ensure each image has a corresponding .txt label file with the same name")
        sys.exit(1)
    
    # Setup environment
    device = setup_training_environment()
    
    # Create dataset configuration
    dataset_yaml = create_dataset_yaml()
    
    # Load YOLO model
    print(f"\nLoading YOLO model: {args.model}")
    model = YOLO(args.model)
    
    # Training configuration
    train_config = {
        'data': dataset_yaml,
        'epochs': args.epochs,
        'batch': args.batch,
        'imgsz': args.imgsz,
        'device': device if args.device == '' else args.device,
        'project': args.project,
        'name': args.name,
        'exist_ok': True,
        'pretrained': True,
        'optimizer': 'SGD',
        'verbose': True,
        'patience': 50,
        'save': True,
        'plots': True,
        'val': True,
    }
    
    print("\nTraining Configuration:")
    print("-" * 40)
    for key, value in train_config.items():
        print(f"  {key}: {value}")
    
    print(f"\nStarting training for {train_config['epochs']} epochs...")
    print("-" * 60)
    
    try:
        results = model.train(**train_config)
        
        print("\n" + "="*60)
        print("🎉 TRAINING COMPLETED SUCCESSFULLY!")
        print("="*60)
        
        save_dir = Path(args.project) / args.name
        print(f"\n📁 Results saved to: {save_dir}")
        print(f"🏆 Best weights: {save_dir / 'weights' / 'best.pt'}")
        print(f"📊 Last weights: {save_dir / 'weights' / 'last.pt'}")
        
        return results
        
    except Exception as e:
        print(f"\n❌ Training failed with error: {str(e)}")
        print("\nTroubleshooting tips:")
        print("1. Check if your dataset has proper YOLO format labels")
        print("2. Ensure images and labels have matching names")
        print("3. Verify your dataset.yaml configuration")
        sys.exit(1)

def main():
    """Main function to run the training script."""
    print("Two-Wheeler Violation Detection Training Script")
    print("Designed for helmet detection and triple riding violation")
    print("Compatible with your existing project structure")
    print()
    
    args = parse_arguments()
    results = train_violation_detection_model(args)
    
    print("\nTraining pipeline completed!")

if __name__ == '__main__':
    main()
