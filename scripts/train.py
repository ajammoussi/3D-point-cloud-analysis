import argparse
import yaml
import torch
import os
import sys

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# --- UPDATE IMPORTS ---
from src.models.mlgcn import MLGCN
from src.models.pointvig import PointViG
# ----------------------

from src.datasets.modelnet40 import ModelNet40
from src.datasets.shapenet import ShapeNetPart
from src.training.trainer import Trainer
from src.training.segmentation_trainer import SegmentationTrainer
from torch.utils.data import DataLoader

def load_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def main():
    parser = argparse.ArgumentParser(description='Train Point Cloud Models')
    parser.add_argument('--config', type=str, required=True, help='Path to training config')
    args = parser.parse_args()

    # 1. Load Configurations
    config = load_config(args.config)
    
    model_conf = load_config(config['model_config'])
    if 'model_overrides' in config:
        model_conf.update(config['model_overrides'])
        
    data_conf = load_config(config['dataset_config'])
    
    full_config = {**config, 'model_config': model_conf, 'dataset_config': data_conf}
    
    # 2. Dataset & Loader
    task = model_conf.get('task', 'classification')
    print(f"🚀 Task: {task} | Model: {model_conf.get('name', 'Unknown')}")

    if task == 'classification':
        train_dataset = ModelNet40(root_dir=data_conf['data_dir'], split='train', num_points=data_conf['num_points'])
        test_dataset = ModelNet40(root_dir=data_conf['data_dir'], split='test', num_points=data_conf['num_points'])
        TrainerClass = Trainer

    elif task == 'segmentation':
        train_dataset = ShapeNetPart(root_dir=data_conf['data_dir'], split='trainval', num_points=data_conf['num_points'])
        test_dataset = ShapeNetPart(root_dir=data_conf['data_dir'], split='test', num_points=data_conf['num_points'])
        TrainerClass = SegmentationTrainer
        
    else:
        raise ValueError(f"Unknown task: {task}")

    train_loader = DataLoader(train_dataset, batch_size=config['training']['batch_size'], shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
    test_loader = DataLoader(test_dataset, batch_size=config['training']['batch_size'], shuffle=False, num_workers=2, pin_memory=True)

    # --- UPDATE MODEL INITIALIZATION ---
    model_name = model_conf.get('name', 'mlgcn').lower()
    
    if 'pointvig' in model_name:
        print("⚡ Initializing PointViG Model...")
        model = PointViG(model_conf)
    else:
        print("🧠 Initializing MLGCN Model...")
        model = MLGCN(model_conf)
    # -----------------------------------

    # 4. Train
    trainer = TrainerClass(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        config=full_config,
        dataset_config=data_conf
    )
    
    trainer.run()

if __name__ == "__main__":
    main()
