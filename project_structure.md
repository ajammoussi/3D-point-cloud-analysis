# Project Structure

```
3d-pointcloud-analysis/
│
├── README.md                           # Main project documentation
├── USAGE_GUIDE.md                      # Detailed usage guide
├── model_rationale.md                  # Explanation of model choices
├── requirements.txt                    # Python dependencies
├── run_experiments.py                  # Main experiment runner CLI
├── setup.py                           # Package setup (optional)
│
├── configs/                           # Configuration files (YAML)
│   ├── models/                        # Model configurations
│   │   ├── mlgcn_light.yaml          # Light-MLGCN config
│   │   ├── mlgcn_lighter.yaml        # Lighter-MLGCN config
│   │   ├── dgcnn.yaml                # DGCNN config (future)
│   │   └── pointvig.yaml            # PointViG config
│   │
│   ├── datasets/                      # Dataset configurations
│   │   ├── modelnet40.yaml           # ModelNet40 config
│   │   ├── shapenet.yaml             # ShapeNet config
│   │   └── scanobjectnn.yaml         # ScanObjectNN config (future)
│   │
│   └── training/                      # Training configurations
│       ├── mlgcn_light_modelnet40.yaml        # Complete training config
│       ├── mlgcn_lighter_modelnet40.yaml      # Faster variant
│       ├── mlgcn_light_shapenet.yaml          # Segmentation config
│       ├── mlgcn_lighter_shapenet.yaml        # Faster segmentation
│       ├── pointvig_light_modelnet40.yaml     # PointViG classification
│       └── pointvig_light_shapenet.yaml       # PointViG segmentation
│
├── src/                               # Source code
│   ├── __init__.py
│   │
│   ├── models/                        # Model implementations
│   │   ├── __init__.py
│   │   ├── mlgcn.py                  # MLGCN implementation
│   │   ├── dgcnn.py                  # DGCNN
│   │   ├── pointnet2.py              # PointNet++
│   │   └── PointViG.py               # PointViG
│   │
│   ├── layers/                        # Reusable layers
│   │   ├── __init__.py
│   │   ├── knn_graph.py              # KNN graph construction
│   │   ├── gcn_block.py              # GCN block layer
│   │   ├── gnn_block.py              # GNN block (multiple GCNs)
│   │   └── pointvig_layers.py        # PointViG-specific layers
│   │
│   ├── datasets/                      # Dataset loaders
│   │   ├── __init__.py
│   │   ├── modelnet40.py             # ModelNet40 dataset
│   │   ├── shapenet.py               # ShapeNet
│   │   └── base_dataset.py           # Base dataset class
│   │
│   ├── training/                      # Training utilities
│   │   ├── __init__.py
│   │   ├── trainer.py                # Main training loop
│   │   └── segmentation_trainer.py   # Segmentation-specific training logic 
│   │
│   └── utils/                         # Utility functions
│       ├── __init__.py
│       ├── logging.py                # Logging utilities
│       ├── metrics.py                # Evaluation metrics
│       ├── visualization.py          # Visualization tools
│       └── model_stats.py            # FLOPs and parameter counting
│
├── scripts/                           # Executable scripts
│   ├── train.py                      # Main training script
│   ├── evaluate.py                   # Evaluation script
│   ├── download_data.py              # Data download script
│   └── visualize.py                  # Visualization script
│
├── data/                              # Data directory (gitignored)
│   ├── modelnet40/
│   │   └── airplane/
│   │       │   ├── train/
│   │       │   └── test/
│   │       ├── bathtub/
│   │       └── ...
│   │
│   └── shapenet/
│       └── ...
│
├── experiments/                       # Experiment outputs (gitignored)
│   ├── mlgcn_light_modelnet40/
│   │   ├── checkpoints/              # Model checkpoints
│   │   │   └── best_model.pth        # Best model checkpoint
│   │   ├── logs/                     # TensorBoard logs
│   │   └── final_stats.yaml          # Final evaluation metrics
│   │
│   ├── mlgcn_lighter_modelnet40/
│   │   └── ...
│   │
│   └── ...
│
├── tests/                             # Unit tests (future)
│   └── ...
│
└── notebooks/                         # Jupyter notebooks
    ├── Light_MLGCN.ipynb                # Light-MLGCN training notebook
    ├── Lighter_MLGCN.ipynb              # Lighter-MLGCN training notebook
    ├── PointViG.ipynb                   # PointViG training notebook
    └── ...                              # Future notebooks
```

## Key Design Principles

### 1. Model-Agnostic Design
- All models inherit from `nn.Module` with consistent interfaces
- Models provide `get_loss()` method for task-specific losses
- Easy to add new models in `src/models/`

### 2. Dataset-Agnostic Design
- All datasets inherit from `torch.utils.data.Dataset`
- Consistent return format: `(points, labels)`
- Configuration-driven preprocessing and augmentation

### 3. Configuration-Driven
- YAML configs for models, datasets, and training
- Nested configs: training config references model and dataset configs
- Easy experimentation by changing config files

### 4. Modular Architecture
- Reusable layers in `src/layers/`
- KNN graph utilities shared across models
- GNN blocks composable for different architectures

### 5. Memory-Efficient Training
- Automatic Mixed Precision (AMP) support
- Gradient accumulation for larger effective batch sizes
- Precomputed KNN graphs (MLGCN optimization)

## File Descriptions

### Core Implementation Files

**src/layers/knn_graph.py**
- KNN graph construction utilities
- Efficient pairwise distance computation
- Edge feature extraction
- KNNGraph class for precomputation

**src/layers/gcn_block.py**
- GCN block: basic graph convolution unit
- SharedMLP block: 1x1 convolutions
- Supports different aggregation functions

**src/layers/gnn_block.py**
- GNN block: multiple GCN blocks with shared KNN
- MultiScaleGNN: multiple GNN blocks at different k values
- Core of MLGCN architecture

**src/models/mlgcn.py**
- Complete MLGCN model
- Classification and segmentation heads
- Factory functions for Light and Lighter variants

**src/datasets/modelnet40.py**
- ModelNet40 dataset loader
- Data preprocessing and augmentation
- Caching for faster loading

**src/training/trainer.py**
- Generic training loop
- Mixed precision, gradient accumulation
- Checkpointing and logging

### Configuration Files

**configs/models/mlgcn_light.yaml**
- Architecture definition
- GNN block configurations (k values, MLPs)
- Layer-specific settings

**configs/datasets/modelnet40.yaml**
- Dataset paths
- Sampling strategy
- Augmentation settings

**configs/training/mlgcn_light_modelnet40.yaml**
- Complete training configuration
- References model and dataset configs
- Optimizer, scheduler, logging settings

### Scripts

**scripts/train.py**
- Main entry point for training
- Loads configs, creates model and data
- Initializes trainer and runs training

**scripts/evaluate.py**
- Evaluation on test set
- Metrics computation
- Confusion matrix visualization

**scripts/download_data.py**
- Automated dataset download
- Dependency verification
- Setup instructions

## Adding New Models

To add a new model (e.g., DGCNN):

1. Create `src/models/dgcnn.py`:
```python
class DGCNN(nn.Module):
    def __init__(self, num_classes, ...):
        # Implementation
        
    def forward(self, xyz):
        # Forward pass
        
    def get_loss(self, logits, labels, label_smoothing=0.0):
        # Loss computation
```

2. Create `configs/models/dgcnn.yaml`

3. Update `src/models/__init__.py`

4. Create training config `configs/training/dgcnn_modelnet40.yaml`

## Adding New Datasets

To add a new dataset (e.g., ShapeNet):

1. Create `src/datasets/shapenet.py`:
```python
class ShapeNet(Dataset):
    def __init__(self, root, split, ...):
        # Implementation
        
    def __getitem__(self, idx):
        return points, labels
```

2. Create `configs/datasets/shapenet.yaml`

3. Update `src/datasets/__init__.py`

4. Update `scripts/train.py` to support the new dataset
