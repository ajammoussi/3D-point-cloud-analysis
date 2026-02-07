"""
Visualization Script for 3D Point Cloud Analysis
================================================

Visualize trained models, point clouds, and segmentation results.

Usage Examples:
--------------
# Visualize a point cloud sample from dataset
python scripts/visualize.py --dataset modelnet40 --sample 0

# Visualize model predictions
python scripts/visualize.py --task classification \
    --config configs/training/mlgcn_light_modelnet40.yaml \
    --checkpoint experiments/mlgcn_light_run_01/checkpoints/best_model.pth \
    --num_samples 5

# Visualize segmentation results
python scripts/visualize.py --task segmentation \
    --config configs/training/mlgcn_light_shapenet.yaml \
    --checkpoint experiments/mlgcn_light_shapenet_run_01/checkpoints/best_seg_model.pth \
    --num_samples 3

# Plot training curves from experiment
python scripts/visualize.py --plot_training --experiment experiments/mlgcn_light_run_01
"""

import argparse
import yaml
import torch
import sys
import os
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.mlgcn import MLGCN
from src.models.pointvig import PointViG
from src.datasets.modelnet40 import ModelNet40
from src.datasets.shapenet import ShapeNetPart


def visualize_point_cloud(points, colors=None, title="Point Cloud"):
    """
    Visualize a single point cloud.
    
    Args:
        points: (N, 3) numpy array
        colors: (N, 3) RGB colors or (N,) class labels
        title: Plot title
    """
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    if colors is not None:
        if colors.ndim == 1:  # Class labels
            scatter = ax.scatter(points[:, 0], points[:, 1], points[:, 2], 
                               c=colors, cmap='tab20', s=20)
            plt.colorbar(scatter, ax=ax, label='Part/Class ID')
        else:  # RGB colors
            ax.scatter(points[:, 0], points[:, 1], points[:, 2], 
                      c=colors, s=20)
    else:
        ax.scatter(points[:, 0], points[:, 1], points[:, 2], 
                  c='blue', s=20)
    
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(title)
    
    # Equal aspect ratio
    max_range = np.array([points[:, 0].max()-points[:, 0].min(),
                         points[:, 1].max()-points[:, 1].min(),
                         points[:, 2].max()-points[:, 2].min()]).max() / 2.0
    mid_x = (points[:, 0].max()+points[:, 0].min()) * 0.5
    mid_y = (points[:, 1].max()+points[:, 1].min()) * 0.5
    mid_z = (points[:, 2].max()+points[:, 2].min()) * 0.5
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    plt.tight_layout()
    return fig


def visualize_segmentation(points, pred_labels, gt_labels=None, title="Segmentation"):
    """
    Visualize segmentation results (prediction vs ground truth).
    
    Args:
        points: (N, 3) point cloud
        pred_labels: (N,) predicted part labels
        gt_labels: (N,) ground truth labels (optional)
        title: Base title
    """
    if gt_labels is not None:
        fig, (ax1, ax2) = plt.subplots(1, 2, subplot_kw={'projection': '3d'}, figsize=(16, 7))
        
        # Ground truth
        scatter1 = ax1.scatter(points[:, 0], points[:, 1], points[:, 2],
                              c=gt_labels, cmap='tab20', s=20)
        ax1.set_title(f"{title} - Ground Truth")
        ax1.set_xlabel('X')
        ax1.set_ylabel('Y')
        ax1.set_zlabel('Z')
        plt.colorbar(scatter1, ax=ax1, label='Part ID')
        
        # Prediction
        scatter2 = ax2.scatter(points[:, 0], points[:, 1], points[:, 2],
                              c=pred_labels, cmap='tab20', s=20)
        ax2.set_title(f"{title} - Prediction")
        ax2.set_xlabel('X')
        ax2.set_ylabel('Y')
        ax2.set_zlabel('Z')
        plt.colorbar(scatter2, ax=ax2, label='Part ID')
        
        plt.tight_layout()
    else:
        fig = visualize_point_cloud(points, pred_labels, title=f"{title} - Prediction")
    
    return fig


def plot_training_curves(experiment_dir):
    """Plot training curves from an experiment directory."""
    stats_file = os.path.join(experiment_dir, 'final_stats.json')
    
    if not os.path.exists(stats_file):
        print(f"❌ No final_stats.json found in {experiment_dir}")
        return
    
    import json
    with open(stats_file, 'r') as f:
        stats = json.load(f)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss curves
    if 'train_losses' in stats and 'test_losses' in stats:
        epochs = range(1, len(stats['train_losses']) + 1)
        axes[0].plot(epochs, stats['train_losses'], label='Train Loss', marker='o')
        axes[0].plot(epochs, stats['test_losses'], label='Test Loss', marker='s')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Training and Test Loss')
        axes[0].legend()
        axes[0].grid(True)
    
    # Accuracy/mIoU curves
    if 'train_accs' in stats and 'test_accs' in stats:
        metric_name = 'Accuracy' if 'accuracy' in experiment_dir.lower() else 'Accuracy/mIoU'
        axes[1].plot(epochs, stats['train_accs'], label=f'Train {metric_name}', marker='o')
        axes[1].plot(epochs, stats['test_accs'], label=f'Test {metric_name}', marker='s')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel(metric_name + ' (%)')
        axes[1].set_title(f'Training and Test {metric_name}')
        axes[1].legend()
        axes[1].grid(True)
    
    plt.tight_layout()
    
    # Save plot
    save_path = os.path.join(experiment_dir, 'training_curves.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✅ Training curves saved to: {save_path}")
    
    plt.show()
    return fig


def visualize_dataset_samples(dataset_name, num_samples=5):
    """Visualize random samples from a dataset."""
    print(f"Loading {dataset_name} dataset...")
    
    if dataset_name == 'modelnet40':
        dataset = ModelNet40(root_dir='data/ModelNet40', split='test', num_points=1024)
    elif dataset_name == 'shapenet':
        dataset = ShapeNetPart(root_dir='data/ShapeNet/shapenetcore_partanno_segmentation_benchmark_v0_normal',
                              split='test', num_points=2048)
    else:
        print(f"❌ Unknown dataset: {dataset_name}")
        return
    
    print(f"Visualizing {num_samples} random samples...")
    
    indices = np.random.choice(len(dataset), size=min(num_samples, len(dataset)), replace=False)
    
    for i, idx in enumerate(indices):
        points, label = dataset[idx]
        points = points.numpy() if torch.is_tensor(points) else points
        
        if dataset_name == 'modelnet40':
            class_name = dataset.classes[label] if hasattr(dataset, 'classes') else f"Class {label}"
            fig = visualize_point_cloud(points, title=f"Sample {i+1}: {class_name}")
        else:  # shapenet
            fig = visualize_point_cloud(points, colors=label.numpy() if torch.is_tensor(label) else label,
                                       title=f"Sample {i+1}: Part Segmentation")
        
        plt.show()


def visualize_model_predictions(task, config_path, checkpoint_path, num_samples=5):
    """Visualize model predictions on test samples."""
    print(f"Loading configuration and model...")
    
    # Load configs
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    with open(config['model_config'], 'r') as f:
        model_conf = yaml.safe_load(f)
    if 'model_overrides' in config:
        model_conf.update(config['model_overrides'])
    with open(config['dataset_config'], 'r') as f:
        data_conf = yaml.safe_load(f)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load dataset
    if task == 'classification':
        dataset = ModelNet40(root_dir=data_conf['data_dir'], split='test',
                           num_points=data_conf['num_points'])
    else:  # segmentation
        dataset = ShapeNetPart(root_dir=data_conf['data_dir'], split='test',
                             num_points=data_conf['num_points'])
    
    # Load model
    model_name = model_conf.get('name', 'mlgcn').lower()
    if 'pointvig' in model_name:
        model = PointViG(model_conf).to(device)
    else:
        model = MLGCN(model_conf).to(device)
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.eval()
    print(f"✅ Model loaded from {checkpoint_path}")
    
    # Visualize predictions
    indices = np.random.choice(len(dataset), size=min(num_samples, len(dataset)), replace=False)
    
    with torch.no_grad():
        for i, idx in enumerate(indices):
            points, label = dataset[idx]
            points_input = points.unsqueeze(0).to(device)  # (1, N, 3)
            
            output = model(points_input)
            
            points_np = points.numpy()
            
            if task == 'classification':
                _, predicted = torch.max(output, 1)
                pred_class = predicted.item()
                true_class = label
                
                class_name = dataset.classes[true_class] if hasattr(dataset, 'classes') else f"Class {true_class}"
                pred_name = dataset.classes[pred_class] if hasattr(dataset, 'classes') else f"Class {pred_class}"
                
                title = f"Sample {i+1}: True={class_name}, Pred={pred_name}"
                correct = "✓" if pred_class == true_class else "✗"
                title += f" {correct}"
                
                fig = visualize_point_cloud(points_np, title=title)
                
            else:  # segmentation
                _, predicted = torch.max(output, 1)  # (1, N)
                pred_labels = predicted.squeeze(0).cpu().numpy()
                gt_labels = label.numpy() if torch.is_tensor(label) else label
                
                fig = visualize_segmentation(points_np, pred_labels, gt_labels,
                                            title=f"Sample {i+1}")
            
            plt.show()


def main():
    parser = argparse.ArgumentParser(description='Visualization Tool',
                                   formatter_class=argparse.RawDescriptionHelpFormatter,
                                   epilog=__doc__)
    
    parser.add_argument('--dataset', choices=['modelnet40', 'shapenet'],
                       help='Dataset to visualize')
    parser.add_argument('--sample', type=int,
                       help='Specific sample index to visualize')
    parser.add_argument('--task', choices=['classification', 'segmentation'],
                       help='Task type for model predictions')
    parser.add_argument('--config', type=str,
                       help='Path to training config')
    parser.add_argument('--checkpoint', type=str,
                       help='Path to model checkpoint')
    parser.add_argument('--num_samples', type=int, default=5,
                       help='Number of samples to visualize')
    parser.add_argument('--plot_training', action='store_true',
                       help='Plot training curves')
    parser.add_argument('--experiment', type=str,
                       help='Path to experiment directory')
    
    args = parser.parse_args()
    
    # Plot training curves
    if args.plot_training:
        if not args.experiment:
            print("❌ Please specify --experiment <path>")
            sys.exit(1)
        plot_training_curves(args.experiment)
    
    # Visualize dataset samples
    elif args.dataset:
        visualize_dataset_samples(args.dataset, args.num_samples)
    
    # Visualize model predictions
    elif args.task and args.config and args.checkpoint:
        visualize_model_predictions(args.task, args.config, args.checkpoint, args.num_samples)
    
    else:
        print("❌ Please specify one of:")
        print("   --dataset <name> --num_samples <N>")
        print("   --task <type> --config <path> --checkpoint <path>")
        print("   --plot_training --experiment <path>")
        sys.exit(1)


if __name__ == "__main__":
    main()
