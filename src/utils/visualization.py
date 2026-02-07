import numpy as np
import torch
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Define class mapping globally
IDX_TO_CLASS = {
    0: 'airplane', 1: 'bathtub', 2: 'bed', 3: 'bench', 4: 'bookshelf',
    5: 'bottle', 6: 'bowl', 7: 'car', 8: 'chair', 9: 'cone',
    10: 'cup', 11: 'curtain', 12: 'desk', 13: 'door', 14: 'dresser',
    15: 'flower_pot', 16: 'glass_box', 17: 'guitar', 18: 'keyboard', 19: 'lamp',
    20: 'laptop', 21: 'mantel', 22: 'monitor', 23: 'night_stand', 24: 'person',
    25: 'piano', 26: 'plant', 27: 'radio', 28: 'range_hood', 29: 'sink',
    30: 'sofa', 31: 'stairs', 32: 'stool', 33: 'table', 34: 'tent',
    35: 'toilet', 36: 'tv_stand', 37: 'vase', 38: 'wardrobe', 39: 'xbox'
}

def plot_point_cloud(points, label=None, pred=None, task='classification'):
    """
    Visualizes a single 3D point cloud using Plotly.
    Supports both Classification (single label) and Segmentation (per-point label).
    """
    # 1. Standardize input to numpy (N, 3)
    if isinstance(points, torch.Tensor):
        points = points.cpu().numpy()
    
    # Handle different point cloud formats
    if points.ndim == 2:
        # Case 1: (C, N) format where C could be 3, 6, 7, etc (coords + normals + features)
        if points.shape[0] in [3, 6, 7] and points.shape[1] > points.shape[0]:
            # Take only first 3 channels (x, y, z) and transpose to (N, 3)
            points = points[:3, :].T
        # Case 2: Already (N, 3) or (N, C)
        elif points.shape[1] >= 3:
            # Take only first 3 columns
            points = points[:, :3]
        else:
            # Fallback: try to reshape
            if points.size >= 3:
                points = points.reshape(-1, 3)
            else:
                raise ValueError(f"Cannot extract 3D coordinates from shape {points.shape}")
    else:
        raise ValueError(f"Expected 2D point cloud array, got shape {points.shape}")

    # 2. Setup Colors and Titles based on Task
    if task == 'segmentation':
        # --- SEGMENTATION MODE ---
        # Label/Pred are arrays of shape (N,)
        title_text = "Segmentation (Color = Part Labels)"
        status_color = "black"
        
        # Color strategy: Use prediction if available, else GT
        if pred is not None:
            if isinstance(pred, torch.Tensor): pred = pred.cpu().numpy()
            color_values = pred
            title_text += " | Visualizing: Prediction"
        elif label is not None:
            if isinstance(label, torch.Tensor): label = label.cpu().numpy()
            color_values = label
            title_text += " | Visualizing: Ground Truth"
        else:
            color_values = points[:, 1] # Fallback
            
        colorscale = 'Jet' # Discrete-ish colors for parts
        
    else:
        # --- CLASSIFICATION MODE ---
        # Label/Pred are Integers
        true_name = IDX_TO_CLASS.get(int(label), str(label)) if label is not None else "Unknown"
        pred_name = IDX_TO_CLASS.get(int(pred), str(pred)) if pred is not None else "N/A"
        
        if label is not None and pred is not None:
            status_color = "green" if label == pred else "red"
            title_text = f"True: {true_name} | Pred: {pred_name}"
        else:
            status_color = "black"
            title_text = f"Class: {true_name}"
            
        # Color by height for classification objects
        color_values = points[:, 1] 
        colorscale = 'Viridis'

    # 3. Create Interactive Plot
    fig = go.Figure(data=[go.Scatter3d(
        x=points[:, 0],
        y=points[:, 1],
        z=points[:, 2],
        mode='markers',
        marker=dict(
            size=3,                 
            color=color_values,     
            colorscale=colorscale,  
            opacity=0.8
        )
    )])

    # 4. Update Layout
    fig.update_layout(
        title=dict(
            text=title_text, 
            font=dict(color=status_color, size=20),
            x=0.5, # Center the title
            xanchor='center'
        ),
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            aspectmode='data' 
        ),
        margin=dict(l=0, r=0, b=0, t=40)
    )
    
    fig.show()


def _standardize_points(points):
    """Return numpy array of shape (N,3) from various tensor/array formats."""
    if isinstance(points, torch.Tensor):
        points = points.cpu().numpy()
    if points.ndim == 2:
        # (C, N) format
        if points.shape[0] in [3, 6, 7] and points.shape[1] > points.shape[0]:
            return points[:3, :].T
        elif points.shape[1] >= 3:
            return points[:, :3]
        else:
            if points.size >= 3:
                return points.reshape(-1, 3)
            raise ValueError(f"Cannot extract 3D coordinates from shape {points.shape}")
    else:
        raise ValueError(f"Expected 2D point cloud array, got shape {points.shape}")

def visualize_batch(data_loader, model=None, num_samples=3, device='cuda', task='classification'):
    """
    Plots a few random samples from the loader.
    """
    data_iter = iter(data_loader)
    points_batch, labels_batch = next(data_iter)

    # Determine whether this is a segmentation or classification batch.
    # Honor explicit task request; otherwise auto-detect from labels (preferred) and
    # fall back to inspecting point channels if necessary.
    is_segmentation = False
    if task == 'segmentation':
        is_segmentation = True
    else:
        # Auto-detect from labels: per-point labels (B, N) indicate segmentation
        if isinstance(labels_batch, torch.Tensor):
            if labels_batch.dim() == 2 and labels_batch.shape[1] > 1:
                is_segmentation = True
        elif isinstance(labels_batch, (list, tuple)) and len(labels_batch) > 0:
            first_lbl = labels_batch[0]
            if isinstance(first_lbl, torch.Tensor) and first_lbl.dim() == 1 and first_lbl.numel() > 1:
                is_segmentation = True

        # Fallback: if labels are ambiguous, inspect points channels for >3 channels (normals)
        if not is_segmentation:
            try:
                # points_batch may be torch.Tensor with shape (B, C, N) or (B, N, C)
                if isinstance(points_batch, torch.Tensor):
                    p_shape = points_batch.shape
                    # Common case: (B, C, N)
                    if len(p_shape) == 3 and p_shape[1] > 3:
                        is_segmentation = True
            except Exception:
                pass

    if is_segmentation:
        task = 'segmentation'

    batch_size = len(labels_batch)
    preds_batch = None

    if model:
        model.eval()
        points_dev = points_batch.to(device)
        with torch.no_grad():
            outputs = model(points_dev)
            # For classification: outputs -> (B, C)
            # For segmentation: common shape is (B, C, N) -> take argmax over class dim
            if task == 'classification':
                _, preds = torch.max(outputs, 1)  # (B,)
            else:
                # assume outputs shape (B, C, N) or (B, N, C)
                if outputs.dim() == 3:
                    # prefer taking argmax over dim=1 (class dim) for (B, C, N)
                    _, preds = torch.max(outputs, 1)  # (B, N)
                else:
                    # fallback
                    _, preds = torch.max(outputs, 1)
            preds_batch = preds.cpu()

    print(f"Visualizing {num_samples} samples for task: {task}...")

    for i in range(num_samples):
        pts = points_batch[i]
        lbl = labels_batch[i]

        # Safely extract prediction for this sample
        prd = None
        if preds_batch is not None:
            if isinstance(preds_batch, torch.Tensor):
                prd = preds_batch[i]
            elif isinstance(preds_batch, (list, tuple)):
                prd = preds_batch[i]

        # Classification expects scalar labels; segmentation expects per-point arrays
        if task == 'classification':
            if isinstance(lbl, torch.Tensor):
                lbl = lbl.item()
            if isinstance(prd, torch.Tensor):
                prd = prd.item()
            plot_point_cloud(pts, label=lbl, pred=prd, task=task)
        else:
            # Segmentation: if predictions available, show GT and Pred side-by-side
            try:
                pts_np = _standardize_points(pts)
            except Exception:
                # fallback to single plot
                plot_point_cloud(pts, label=lbl, pred=prd, task=task)
                continue

            # get gt and pred arrays as numpy
            gt_arr = None
            pred_arr = None
            if isinstance(lbl, torch.Tensor):
                gt_arr = lbl.cpu().numpy()
            elif isinstance(lbl, np.ndarray):
                gt_arr = lbl
            else:
                try:
                    gt_arr = np.array(lbl)
                except Exception:
                    gt_arr = None

            if prd is not None:
                if isinstance(prd, torch.Tensor):
                    pred_arr = prd.cpu().numpy()
                elif isinstance(prd, np.ndarray):
                    pred_arr = prd
                else:
                    try:
                        pred_arr = np.array(prd)
                    except Exception:
                        pred_arr = None

            # If no predictions, fall back to single GT plot
            if pred_arr is None:
                plot_point_cloud(pts_np, label=gt_arr, pred=None, task='segmentation')
                continue

            # Calculate sample accuracy
            sample_acc = 0.0
            if gt_arr is not None and pred_arr is not None and gt_arr.shape == pred_arr.shape:
                sample_acc = (gt_arr == pred_arr).mean()
            
            # Build side-by-side subplot
            titles = ['Ground Truth', f'Prediction (Acc: {sample_acc:.2%})']
            fig = make_subplots(rows=1, cols=2, specs=[[{'type': 'scene'}, {'type': 'scene'}]], subplot_titles=titles)

            # GT trace
            fig.add_trace(go.Scatter3d(
                x=pts_np[:, 0], y=pts_np[:, 1], z=pts_np[:, 2],
                mode='markers',
                marker=dict(size=3, color=gt_arr, colorscale='Jet', opacity=0.8)
            ), row=1, col=1)

            # Pred trace
            fig.add_trace(go.Scatter3d(
                x=pts_np[:, 0], y=pts_np[:, 1], z=pts_np[:, 2],
                mode='markers',
                marker=dict(size=3, color=pred_arr, colorscale='Jet', opacity=0.8)
            ), row=1, col=2)

            # Update scenes
            fig.update_layout(
                scene=dict(xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False), aspectmode='data'),
                scene2=dict(xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False), aspectmode='data'),
                margin=dict(l=0, r=0, b=0, t=40)
            )

            fig.show()
