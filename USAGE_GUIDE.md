# Usage Guide: Scripts vs Notebooks

This project provides **two equivalent ways** to run experiments:
1. **Python Scripts** (`.py`) - For production, automation, and command-line workflows
2. **Jupyter Notebooks** (`.ipynb`) - For interactive exploration and learning

Both approaches use the same underlying code and produce identical results.

---

## 🎯 Quick Decision Guide

| Use Case | Recommended Approach | Why? |
|----------|---------------------|------|
| **Learning & Exploration** | 📓 Notebooks | Interactive, visual, step-by-step |
| **Experimentation** | 📓 Notebooks | See intermediate results, modify on-the-fly |
| **Production Training** | 🐍 Scripts | Automated, headless servers, reproducible |
| **Batch Experiments** | 🐍 Scripts | Easy to script multiple runs |
| **Quick Testing** | Either | Both work well! |

---

## 📓 Option 1: Jupyter Notebooks (Recommended for Learning)

### Advantages
- ✅ **Interactive exploration** - Run cells one by one
- ✅ **Visual feedback** - See plots, metrics, and results inline
- ✅ **Easy debugging** - Inspect variables at any point
- ✅ **Documentation** - Mix code with markdown explanations
- ✅ **Beginner-friendly** - No command-line knowledge needed

### Available Notebooks

| Notebook | Description | Task |
|----------|-------------|------|
| `Light_MLGCN.ipynb` | MLGCN Light (1.2M params) | Classification + Segmentation |
| `Lighter_MLGCN.ipynb` | MLGCN Lighter (0.3M params) | Classification + Segmentation |
| `PointViG.ipynb` | PointViG Light | Classification + Segmentation |

### How to Use

1. **Launch Jupyter**
   ```bash
   cd notebooks/
   jupyter notebook
   # Or use VS Code's built-in notebook support
   ```

2. **Open a notebook** (e.g., `Light_MLGCN.ipynb`)

3. **Run cells sequentially** from top to bottom:
   - Setup and imports
   - Download data (automatic)
   - Train classification model
   - Train segmentation model
   - View results

4. **Modify as needed** - Change hyperparameters, add visualizations, etc.

### Typical Workflow
```python
# Cell 1: Setup
import sys, os
sys.path.append('..')
from src.models.mlgcn import MLGCN

# Cell 2: Load config
config = load_config('../configs/training/mlgcn_light_modelnet40.yaml')

# Cell 3: Create dataset
dataset = ModelNet40(root_dir='../data/ModelNet40', num_points=1024)

# Cell 4: Train (with progress bars in notebook)
trainer = Trainer(model, train_loader, test_loader, config)
trainer.run()

# Cell 5: Visualize results
plot_training_curves(trainer.history)
```

---

## 🐍 Option 2: Python Scripts (Recommended for Production)

### Advantages
- ✅ **Automation-friendly** - Easy to schedule, batch, or integrate with CI/CD
- ✅ **Reproducible** - Run same command, get same results
- ✅ **Server-compatible** - Works on headless machines
- ✅ **Version control** - Better git diffs than notebooks
- ✅ **Logging** - Results saved to files automatically

### Available Scripts

| Script | Description | Usage |
|--------|-------------|-------|
| `train.py` | Training pipeline | `python scripts/train.py --config <path>` |
| `evaluate.py` | Model evaluation | `python scripts/evaluate.py --config <path> --checkpoint <path>` |
| `download_data.py` | Dataset downloader | `python scripts/download_data.py` |
| **`run_experiments.py`** | **All-in-one launcher** | `python run_experiments.py --task train --model mlgcn_light --dataset modelnet40` |

### How to Use

#### Method A: Direct Script Execution

```bash
# 1. Download datasets
python scripts/download_data.py

# 2. Train a model
python scripts/train.py --config configs/training/mlgcn_light_modelnet40.yaml

# 3. Evaluate
python scripts/evaluate.py \
    --config configs/training/mlgcn_light_modelnet40.yaml \
    --checkpoint experiments/mlgcn_light_run_01/checkpoints/best_model.pth
```

#### Method B: Quick Start Script (Easier)

```bash
# List all options
python run_experiments.py --list

# Download data
python run_experiments.py --task download --dataset all

# Train
python run_experiments.py --task train --model mlgcn_light --dataset modelnet40

# Evaluate
python run_experiments.py --task evaluate \
    --config configs/training/mlgcn_light_modelnet40.yaml \
    --checkpoint experiments/mlgcn_light_run_01/checkpoints/best_model.pth
```

### Typical Workflow
```bash
# Step 1: Setup environment
conda create -n pointcloud python=3.9
conda activate pointcloud
pip install -r requirements.txt

# Step 2: Download data (once)
python run_experiments.py --task download --dataset all

# Step 3: Run training
python run_experiments.py --task train --model mlgcn_light --dataset modelnet40
# Outputs: experiments/mlgcn_light_run_XX/

# Step 4: Evaluate
python run_experiments.py --task evaluate \
    --config configs/training/mlgcn_light_modelnet40.yaml \
    --checkpoint experiments/mlgcn_light_run_01/checkpoints/best_model.pth
```

---

Happy experimenting! 🚀
