import torch
import numpy as np
from torch.utils.data import Dataset

class BaseDataset(Dataset):
    def __init__(self, num_points=1024, transform=None):
        self.num_points = num_points
        self.transform = transform

    def normalize(self, pointcloud):
        """
        Centers and scales point cloud to unit sphere.
        pointcloud: (N, 3) numpy array
        """
        centroid = np.mean(pointcloud, axis=0)
        pointcloud = pointcloud - centroid
        m = np.max(np.sqrt(np.sum(pointcloud ** 2, axis=1)))
        pointcloud = pointcloud / m
        return pointcloud

    def augment(self, pointcloud):
        """
        Applies random rotation and jittering.
        """
        # Random Rotation
        theta = np.random.uniform(0, 2 * np.pi)
        rotation_matrix = np.array([
            [np.cos(theta), -np.sin(theta), 0],
            [np.sin(theta), np.cos(theta), 0],
            [0, 0, 1]
        ])
        pointcloud = pointcloud.dot(rotation_matrix)
        
        # Random Jitter
        pointcloud += np.random.normal(0, 0.02, size=pointcloud.shape)
        
        return pointcloud

    def apply_sampling(self, pointcloud, label=None):
        """
        Ensures point cloud has exactly self.num_points.
        If label is provided (for segmentation), it samples the label too.
        """
        N = pointcloud.shape[0]
        if N >= self.num_points:
            choice = np.random.choice(N, self.num_points, replace=False)
        else:
            choice = np.random.choice(N, self.num_points - N, replace=True)
            choice = np.concatenate([np.arange(N), choice])
            
        pointcloud = pointcloud[choice, :]
        
        if label is not None and len(label.shape) > 0: # Point-wise labels
            label = label[choice]
            
        return pointcloud, label

    def to_tensor(self, pointcloud):
        # Ensure we only pass XYZ coordinates to the model.
        # Many dataset files include normals or extra features (N, 6/7...).
        # Models expect (N, 3) -> provided as (3, N) for Conv1d inputs.
        if pointcloud.ndim == 2 and pointcloud.shape[1] > 3:
            pointcloud = pointcloud[:, :3]
        return torch.from_numpy(pointcloud).transpose(1, 0).float()
