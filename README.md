# 3D Point Cloud Analysis Framework

A modular, efficient framework for 3D point cloud classification and segmentation using Graph Neural Networks (GNNs).

## Features

- **Model-Agnostic**: Easy integration of multiple GNN architectures (MLGCN, DGCNN, PointViG)
- **Dataset-Agnostic**: Supports ModelNet40, ShapeNet, ScanObjectNN, and custom datasets
- **Ultra-Efficient**: Optimized for RTX 4050 (6GB VRAM) with mixed precision training
- **Modular Design**: Clean separation of models, datasets, and training logic

## Implemented Models

1. **MLGCN** (Multi-Level Graph Convolutional Network)
   - Light-MLGCN: 1.2M parameters, 1.3 GFLOPs
   - Lighter-MLGCN: 0.3M parameters, 0.2 GFLOPs
   
2. **PointViG** (Vision GNN for Point Clouds)
   - 2.5M parameters, 9.6 GFLOPs

## Project Structure

```
├── configs/                 # Configuration files
│   ├── models/             # Model configurations
│   ├── datasets/           # Dataset configurations
│   └── training/           # Training configurations
├── src/
│   ├── models/             # Model implementations
│   ├── datasets/           # Dataset loaders
│   ├── layers/             # Reusable layers (e.g., graph convolutions)
│   ├── utils/              # Utilities (metrics, visualization, etc.)
│   └── training/           # Training logic
├── scripts/                # Training and evaluation scripts
├── data/                   # Dataset storage
└── experiments/            # Experiment outputs
```

## Quick Start

### Installation

```bash
# Create conda environment
conda create -n pointcloud python=3.9
conda activate pointcloud

# Install dependencies
pip install -r requirements.txt
```

### Two Ways to Run Experiments

This framework supports **both interactive notebooks and production scripts**:

#### 📓 Option 1: Jupyter Notebooks (Recommended for Learning)

Perfect for interactive exploration and learning:

```bash
# Open notebooks in VS Code or Jupyter
cd notebooks/
jupyter notebook

# Available notebooks:
# - Light_MLGCN.ipynb    (1.2M params)
# - Lighter_MLGCN.ipynb  (0.3M params)
# - PointViG.ipynb       (Vision GNN)
```

**Advantages**: Step-by-step execution, inline visualizations, easy debugging

#### 🐍 Option 2: Python Scripts (Recommended for Production)

Perfect for automated training and batch experiments:

```bash
# Quick start (easiest)
python run_experiments.py --list                     # Show all options
python run_experiments.py --task train --model mlgcn_light --dataset modelnet40

# Or use scripts directly
python scripts/train.py --config configs/training/mlgcn_light_modelnet40.yaml
python scripts/evaluate.py --config configs/training/mlgcn_light_modelnet40.yaml \
    --checkpoint experiments/mlgcn_light_run_01/checkpoints/best_model.pth
```

**Advantages**: Automation-friendly, reproducible, works on servers

📖 **See [USAGE_GUIDE.md](USAGE_GUIDE.md) for detailed comparison and workflows**

## Configuration System

All experiments are controlled via YAML config files:

```yaml
# Example: configs/training/mlgcn_light_modelnet40.yaml
model:
  name: mlgcn
  variant: light
  
dataset:
  name: modelnet40
  num_points: 1024
  
training:
  batch_size: 16
  epochs: 100
  learning_rate: 0.001
```

## Memory Optimization

Designed for RTX 4050 (6GB VRAM):

- ✅ Automatic Mixed Precision (AMP)
- ✅ Precomputed KNN graphs (MLGCN optimization)
- ✅ Gradient accumulation for larger effective batch sizes
- ✅ Efficient point sampling (512-1024 points)

## Performance Benchmarks

### ModelNet40 Classification

| Model | Params | FLOPs | Accuracy | GPU Memory | Training Time |
|-------|--------|-------|----------|------------|---------------|
| Light-MLGCN | 1.48M | 1.61G | 85.09% | 4.5GB | ~2.1 hours |
| Lighter-MLGCN | 0.74M | 0.42G | 85.05% | 1.0GB | ~1.8 hours |
| PointViG | 2.41M | 9.60G | 84.64% | 6GB (OOM) | ~3.0 hours |

*Benchmarks on RTX 4050 with batch_size=16, mixed precision enabled*

## Sample Results

Below are sample inference visualizations produced by the models. Drop your images into `assets/showcase` using the filenames suggested in `assets/showcase/README.md` and they will appear here.

<!-- Classification row: two images side-by-side -->
<div style="display:flex; gap:16px; flex-wrap:wrap; align-items:flex-start;">
  <div style="flex:1; min-width:260px; text-align:center;">
    <h4 style="margin-bottom:6px;">Classification</h4>
    <img src="assets/showcase/classification_1.png" alt="Classification example 1" style="max-width:100%; height:auto; border-radius:6px; box-shadow:0 2px 6px rgba(0,0,0,0.08);"/>
  </div>
  <div style="flex:1; min-width:260px; text-align:center;">
    <h4 style="margin-bottom:6px;">Classification</h4>
    <img src="assets/showcase/classification_2.png" alt="Classification example 2" style="max-width:100%; height:auto; border-radius:6px; box-shadow:0 2px 6px rgba(0,0,0,0.08);"/>
  </div>
</div>


<!-- Segmentation row: two images side-by-side -->
<div style="height:18px"></div>
<div style="display:flex; gap:16px; flex-wrap:wrap; align-items:flex-start;">
  <div style="flex:1; min-width:260px; text-align:center;">
    <h4 style="margin-bottom:6px;">Segmentation — Ground Truth</h4>
    <img src="assets/showcase/segmentation_1.png" alt="Segmentation sample 1" style="max-width:100%; height:auto; border-radius:6px; box-shadow:0 2px 6px rgba(0,0,0,0.08);"/>
  </div>
  <div style="flex:1; min-width:260px; text-align:center;">
    <h4 style="margin-bottom:6px;">Segmentation — Prediction</h4>
    <img src="assets/showcase/segmentation_2.png" alt="Segmentation sample 2" style="max-width:100%; height:auto; border-radius:6px; box-shadow:0 2px 6px rgba(0,0,0,0.08);"/>
  </div>
</div>


## Citation

```bibtex
@article{khodadad2024mlgcn,
  title={MLGCN: an ultra efficient graph convolutional neural model for 3D point cloud analysis},
  author={Khodadad, Mohammad and Shiraee Kasmaee, Ali and Mahyar, Hamidreza and Rezanejad, Morteza},
  journal={Frontiers in Artificial Intelligence},
  volume={7},
  pages={1439340},
  year={2024}
}

@article{zhang2023pointvig,
  title={PointViG: A Vision GNN for 3D Point Cloud Analysis},
  author={Zhang, Yujie and Li, Yujun and Sun, Mingming and Zhang, Rui and Qian, Yulei and Fu, Yun},
  journal={arXiv preprint arXiv:2306.17180},
  year={2023}
}
```

## 📚 Documentation

- **[Usage Guide](USAGE_GUIDE.md)** - Detailed comparison of scripts vs notebooks with examples
- **[Project Structure](project_structure.md)** - Overview of codebase organization
- **Configuration Files** - See `configs/` directory for all model, dataset, and training configs
- **[Model Rationale](model_rationale.md)** - Design choices behind MLGCN and PointViG

