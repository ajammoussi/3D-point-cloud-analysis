import os
import glob
import numpy as np
import torch
from tqdm import tqdm
from src.datasets.base_dataset import BaseDataset

def read_off(file_path):
    with open(file_path, 'r') as f:
        header = f.readline().strip()
        if 'OFF' not in header:
             header = f.readline().strip()
        if header.startswith('OFF') and len(header) > 3:
            n_verts = int(header[3:].split()[0])
        else:
            line = f.readline().strip()
            while line.startswith('#') or not line:
                line = f.readline().strip()
            n_verts = int(line.split()[0])
        verts = []
        for _ in range(n_verts):
            line = f.readline().strip()
            verts.append([float(x) for x in line.split()[:3]])
        return np.array(verts, dtype=np.float32)

class ModelNet40(BaseDataset):
    def __init__(self, root_dir, split='train', num_points=1024, transform=None):
        super().__init__(num_points, transform)
        self.root_dir = root_dir
        
        # Discover Classes
        self.classes = sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))])
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
        
        # Scan Files
        self.file_list = []
        for cls_name in self.classes:
            cls_path = os.path.join(root_dir, cls_name, split)
            if os.path.exists(cls_path):
                for f in glob.glob(os.path.join(cls_path, '*.off')):
                    self.file_list.append((f, self.class_to_idx[cls_name]))

        # Cache Data
        print(f"[{split}] Caching {len(self.file_list)} ModelNet40 samples...")
        self.data_cache = []
        self.label_cache = []
        
        for file_path, label in tqdm(self.file_list):
            try:
                verts = read_off(file_path)
                self.data_cache.append(verts)
                self.label_cache.append(label)
            except:
                pass

    def __len__(self):
        return len(self.data_cache)

    def __getitem__(self, idx):
        pointcloud = self.data_cache[idx]
        label = self.label_cache[idx]
        
        pointcloud, _ = self.apply_sampling(pointcloud)
        pointcloud = self.normalize(pointcloud)
        
        if self.transform:
            pointcloud = self.augment(pointcloud)
            
        return self.to_tensor(pointcloud), label
