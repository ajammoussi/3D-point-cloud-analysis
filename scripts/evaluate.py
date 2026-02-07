import argparse
import yaml
import torch
import sys
import os
import numpy as np
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.mlgcn import MLGCN
from src.datasets.modelnet40 import ModelNet40
from src.datasets.shapenet import ShapeNetPart
from torch.utils.data import DataLoader
from torch.amp import autocast

def calculate_miou(preds, labels, num_classes):
    """Calcs mean Intersection over Union for segmentation."""
    ious = []
    preds = preds.view(-1).cpu().numpy()
    labels = labels.view(-1).cpu().numpy()
    for cls in range(num_classes):
        pred_inds = preds == cls
        target_inds = labels == cls
        intersection = (pred_inds & target_inds).sum()
        union = (pred_inds | target_inds).sum()
        if union > 0:
            ious.append(intersection / union)
    return np.mean(ious) * 100

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True, help='Path to training config used')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to .pth model file')
    args = parser.parse_args()

    # Load Configs
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    with open(config['model_config'], 'r') as f:
        model_conf = yaml.safe_load(f)
    if 'model_overrides' in config:
        model_conf.update(config['model_overrides'])
    with open(config['dataset_config'], 'r') as f:
        data_conf = yaml.safe_load(f)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    task = model_conf.get('task', 'classification')
    print(f"Evaluating Task: {task.upper()} on {device}")

    # Load Data
    if task == 'classification':
        test_set = ModelNet40(root_dir=data_conf['data_dir'], split='test', num_points=data_conf['num_points'])
    else:
        test_set = ShapeNetPart(root_dir=data_conf['data_dir'], split='test', num_points=data_conf['num_points'])

    test_loader = DataLoader(test_set, batch_size=config['training']['batch_size'], shuffle=False, num_workers=2)

    # Load Model
    model = MLGCN(model_conf).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    model.eval()

    # Inference Loop
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for data, label in tqdm(test_loader, desc="Inference"):
            data, label = data.to(device), label.to(device)
            
            with autocast('cuda'):
                outputs = model(data) # Class: (B, C), Seg: (B, C, N)
            
            # Get predictions
            if task == 'classification':
                _, predicted = torch.max(outputs.data, 1)
            else:
                _, predicted = torch.max(outputs.data, 1) # (B, N)
            
            all_preds.append(predicted.cpu())
            all_labels.append(label.cpu())

    all_preds = torch.cat(all_preds, dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    # Metrics
    if task == 'classification':
        acc = (all_preds == all_labels).float().mean().item() * 100
        print(f"\n🏆 Overall Accuracy: {acc:.2f}%")
    else:
        miou = calculate_miou(all_preds, all_labels, model_conf['num_classes'])
        print(f"\n🏆 Mean IoU (mIoU): {miou:.2f}%")

if __name__ == "__main__":
    main()
