import torch
import numpy as np

def count_parameters(model):
    """Returns the total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def count_flops(model, num_points=1024, in_channels=3):
    """
    Estimates FLOPs. 
    Note: Precise FLOPs counting for GNNs (KNN) is tricky.
    This provides a 'Conv/Linear' layer estimate.
    """
    # Create dummy input
    dummy_input = torch.randn(1, in_channels, num_points).to(next(model.parameters()).device)
    
    try:
        from thop import profile
        macs, params = profile(model, inputs=(dummy_input, ), verbose=False)
        return macs * 2 # Convert MACs to FLOPs
    except ImportError:
        print("Warning: 'thop' library not found. Install via `pip install thop` for accurate FLOPs.")
        return 0
