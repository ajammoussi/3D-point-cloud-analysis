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
   
2. **DGCNN** (Dynamic Graph CNN) - Coming soon
3. **PointViG** - Coming soon

## Project Structure

```
├── configs/                 # Configuration files
│   ├── models/             # Model configurations
│   ├── datasets/           # Dataset configurations
│   └── training/           # Training configurations
├── src/
│   ├── models/             # Model implementations
│   ├── datasets/           # Dataset loaders
│   ├── layers/             # Reusable layers (GNN, EdgeConv, etc.)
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
| Light-MLGCN | 1.2M | 1.3G | 90.7% | 4.5GB | ~1.5 hours |
| Lighter-MLGCN | 0.3M | 0.2G | 88.6% | 1.0GB | ~45 min |

*Benchmarks on RTX 4050 with batch_size=16, mixed precision enabled*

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
```

## License

MIT License

---

## 📚 Documentation

- **[USAGE_GUIDE.md](USAGE_GUIDE.md)** - Detailed comparison of scripts vs notebooks with examples
- **[Project Structure](project_structure.md)** - Overview of codebase organization
- **Configuration Files** - See `configs/` directory for all model, dataset, and training configs

## 🛠️ Utilities

### Validation Script
Check if your environment is properly set up:
```bash
python validate_setup.py
```

### Quick Start Script
Simplified interface for common tasks:
```bash
python run_experiments.py --list              # Show all options
python run_experiments.py --task train --model mlgcn_light --dataset modelnet40
```

### Individual Scripts
For more control:
```bash
python scripts/train.py --config <config_path>
python scripts/evaluate.py --config <config_path> --checkpoint <checkpoint_path>
python scripts/visualize.py --plot_training --experiment <experiment_dir>
```

## 🐛 Troubleshooting

### PyTorch Import Errors (Windows)
If you see `OSError: Error loading fbgemm.dll`:
```bash
# Reinstall PyTorch
pip uninstall torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Or install Visual C++ Redistributables from Microsoft
```

### CUDA Out of Memory
- Reduce `batch_size` in training configs (e.g., 16 → 8)
- Reduce `num_points` in dataset configs (e.g., 1024 → 512)
- Use Lighter-MLGCN variant instead of Light-MLGCN

### Module Not Found in Notebooks
Add this at the top of your notebook:
```python
import sys
import os
sys.path.append(os.path.abspath('..'))
```

---

## 🎯 Recommended Workflow

1. **Start Here**: Run `python validate_setup.py` to check your installation
2. **Learn**: Open `notebooks/Light_MLGCN.ipynb` and run cells interactively
3. **Experiment**: Modify configs in `configs/training/`, run notebooks to test
4. **Production**: Use `python run_experiments.py` for full training runs
5. **Analyze**: Use notebooks or `scripts/visualize.py` to examine results

