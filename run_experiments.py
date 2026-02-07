"""
Quick Start Script for 3D Point Cloud Analysis
===============================================

This script provides an easy way to run experiments using Python scripts
instead of Jupyter notebooks. Both approaches work identically - notebooks
are recommended for interactive exploration, scripts for production training.

Usage Examples:
--------------
# Train Light MLGCN on ModelNet40 (Classification)
python run_experiments.py --task train --model mlgcn_light --dataset modelnet40

# Train PointViG on ShapeNet (Segmentation)  
python run_experiments.py --task train --model pointvig_light --dataset shapenet

# Evaluate a trained model
python run_experiments.py --task evaluate --config configs/training/mlgcn_light_modelnet40.yaml --checkpoint experiments/mlgcn_light_run_01/checkpoints/best_model.pth

# Download datasets
python run_experiments.py --task download --dataset all

# List available configurations
python run_experiments.py --list
"""

import argparse
import os
import sys
import subprocess
from pathlib import Path

# Color codes for terminal output
class Colors:
    HEADER = '\033[95m'
    OKBLUE = '\033[94m'
    OKCYAN = '\033[96m'
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'

def print_header(text):
    print(f"\n{Colors.HEADER}{Colors.BOLD}{'='*60}{Colors.ENDC}")
    print(f"{Colors.HEADER}{Colors.BOLD}{text.center(60)}{Colors.ENDC}")
    print(f"{Colors.HEADER}{Colors.BOLD}{'='*60}{Colors.ENDC}\n")

def print_success(text):
    print(f"{Colors.OKGREEN}✓ {text}{Colors.ENDC}")

def print_info(text):
    print(f"{Colors.OKCYAN}ℹ {text}{Colors.ENDC}")

def print_warning(text):
    print(f"{Colors.WARNING}⚠ {text}{Colors.ENDC}")

def print_error(text):
    print(f"{Colors.FAIL}✗ {text}{Colors.ENDC}")

def get_config_mapping():
    """Returns mapping of model+dataset combinations to config files."""
    return {
        ('mlgcn_light', 'modelnet40'): 'configs/training/mlgcn_light_modelnet40.yaml',
        ('mlgcn_light', 'shapenet'): 'configs/training/mlgcn_light_shapenet.yaml',
        ('mlgcn_lighter', 'modelnet40'): 'configs/training/mlgcn_lighter_modelnet40.yaml',
        ('mlgcn_lighter', 'shapenet'): 'configs/training/mlgcn_lighter_shapenet.yaml',
        ('pointvig_light', 'modelnet40'): 'configs/training/pointvig_light_modelnet40.yaml',
        ('pointvig_light', 'shapenet'): 'configs/training/pointvig_light_shapenet.yaml',
    }

def list_configurations():
    """Display all available configurations."""
    print_header("Available Configurations")
    
    configs = get_config_mapping()
    
    print(f"{Colors.BOLD}Classification Tasks (ModelNet40):{Colors.ENDC}")
    print("  • mlgcn_light + modelnet40      → Light MLGCN (1.2M params)")
    print("  • mlgcn_lighter + modelnet40    → Lighter MLGCN (0.3M params)")
    print("  • pointvig_light + modelnet40   → PointViG Light")
    
    print(f"\n{Colors.BOLD}Segmentation Tasks (ShapeNet):{Colors.ENDC}")
    print("  • mlgcn_light + shapenet        → Light MLGCN Part Segmentation")
    print("  • mlgcn_lighter + shapenet      → Lighter MLGCN Part Segmentation")
    print("  • pointvig_light + shapenet     → PointViG Part Segmentation")
    
    print(f"\n{Colors.BOLD}Datasets:{Colors.ENDC}")
    print("  • modelnet40  → 40 object classes, ~12K models")
    print("  • shapenet    → Part segmentation, 16 categories")
    print("  • all         → Download both datasets\n")

def download_datasets(dataset_name):
    """Download specified dataset(s)."""
    print_header("Dataset Download")
    
    sys.path.insert(0, os.getcwd())
    import scripts.download_data as downloader
    
    if dataset_name in ['modelnet40', 'all']:
        print_info("Downloading ModelNet40...")
        downloader.download_modelnet40(root_path='.')
        print_success("ModelNet40 ready!")
    
    if dataset_name in ['shapenet', 'all']:
        print_info("Downloading ShapeNet...")
        downloader.download_shapenet(root_path='.')
        print_success("ShapeNet ready!")

def run_training(model, dataset, config_path=None):
    """Execute training script."""
    print_header(f"Training: {model} on {dataset}")
    
    if config_path is None:
        configs = get_config_mapping()
        key = (model, dataset)
        
        if key not in configs:
            print_error(f"Invalid combination: {model} + {dataset}")
            print_info("Use --list to see available configurations")
            sys.exit(1)
        
        config_path = configs[key]
    
    if not os.path.exists(config_path):
        print_error(f"Config file not found: {config_path}")
        sys.exit(1)
    
    print_info(f"Using config: {config_path}")
    print_info("Starting training... (this may take 1-2 hours)")
    print()
    
    cmd = [sys.executable, "scripts/train.py", "--config", config_path]
    result = subprocess.run(cmd)
    
    if result.returncode == 0:
        print_success("Training completed successfully!")
    else:
        print_error("Training failed. Check logs above.")
        sys.exit(1)

def run_evaluation(config_path, checkpoint_path):
    """Execute evaluation script."""
    print_header("Model Evaluation")
    
    if not os.path.exists(config_path):
        print_error(f"Config not found: {config_path}")
        sys.exit(1)
    
    if not os.path.exists(checkpoint_path):
        print_error(f"Checkpoint not found: {checkpoint_path}")
        sys.exit(1)
    
    print_info(f"Config: {config_path}")
    print_info(f"Checkpoint: {checkpoint_path}")
    print()
    
    cmd = [sys.executable, "scripts/evaluate.py", "--config", config_path, "--checkpoint", checkpoint_path]
    result = subprocess.run(cmd)
    
    if result.returncode == 0:
        print_success("Evaluation completed!")
    else:
        print_error("Evaluation failed.")
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(
        description='Quick Start for 3D Point Cloud Analysis',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    parser.add_argument('--task', choices=['train', 'evaluate', 'download'],
                       help='Task to perform')
    parser.add_argument('--model', choices=['mlgcn_light', 'mlgcn_lighter', 'pointvig_light'],
                       help='Model architecture to use')
    parser.add_argument('--dataset', choices=['modelnet40', 'shapenet', 'all'],
                       help='Dataset to use')
    parser.add_argument('--config', type=str,
                       help='Path to training config file (for evaluate task)')
    parser.add_argument('--checkpoint', type=str,
                       help='Path to model checkpoint (for evaluate task)')
    parser.add_argument('--list', action='store_true',
                       help='List all available configurations')
    
    args = parser.parse_args()
    
    # Handle --list flag
    if args.list or len(sys.argv) == 1:
        list_configurations()
        print_info("Example: python run_experiments.py --task train --model mlgcn_light --dataset modelnet40")
        sys.exit(0)
    
    # Execute requested task
    if args.task == 'download':
        if not args.dataset:
            print_error("Please specify --dataset (modelnet40, shapenet, or all)")
            sys.exit(1)
        download_datasets(args.dataset)
    
    elif args.task == 'train':
        if not args.model or not args.dataset:
            print_error("Please specify both --model and --dataset")
            print_info("Example: --model mlgcn_light --dataset modelnet40")
            sys.exit(1)
        run_training(args.model, args.dataset)
    
    elif args.task == 'evaluate':
        if not args.config or not args.checkpoint:
            print_error("Please specify both --config and --checkpoint")
            print_info("Example: --config configs/training/mlgcn_light_modelnet40.yaml --checkpoint experiments/.../best_model.pth")
            sys.exit(1)
        run_evaluation(args.config, args.checkpoint)
    
    else:
        print_error("Please specify a task: train, evaluate, or download")
        print_info("Use --list to see available options")
        sys.exit(1)

if __name__ == "__main__":
    main()
