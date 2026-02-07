import os
import json
import glob
import numpy as np
import torch
from tqdm import tqdm
from src.datasets.base_dataset import BaseDataset

class ShapeNetPart(BaseDataset):
    def __init__(self, root_dir, split='train', num_points=2048, transform=None):
        super().__init__(num_points, transform)
        self.root_dir = root_dir
        self.split = split
        
        # ShapeNet Part mapping
        self.catfile = os.path.join(self.root_dir, 'synsetoffset2category.txt')
        self.cat = {}
        with open(self.catfile, 'r') as f:
            for line in f:
                ls = line.strip().split()
                self.cat[ls[0]] = ls[1]
                
        # Load meta data
        # Assumes standard folder structure: shapenetcore_partanno_segmentation_benchmark_v0_normal/
        # Inside: 02691156/ (category folders)
        
        self.meta = {} # list of (point_path, seg_path, cat_label)
        
        # NOTE: Standard ShapeNet Part usually comes with 'train_test_split' json files
        split_file = os.path.join(root_dir, 'train_test_split', f'shuffled_{split}_file_list.json')
        
        if os.path.exists(split_file):
            with open(split_file, 'r') as f:
                file_ids = json.load(f)
            # file_ids look like "shape_data/02691156/1a04e3e..."
            # We need to adjust paths based on how data is unzipped
        else:
             # Fallback if specific split file missing: scan all
             print("Warning: Split file not found, scanning all...")
             file_ids = []
        # If both train/test split lists exist, filter overlaps to avoid leakage
        other_split = 'test' if split == 'train' else 'train'
        other_split_file = os.path.join(root_dir, 'train_test_split', f'shuffled_{other_split}_file_list.json')
        overlap_uuids = set()
        if os.path.exists(other_split_file) and os.path.exists(split_file):
            try:
                with open(other_split_file, 'r') as f:
                    other_ids = json.load(f)
                # extract uuids
                ids_this = {item.split('/')[2] for item in file_ids if len(item.split('/')) >= 3}
                ids_other = {item.split('/')[2] for item in other_ids if len(item.split('/')) >= 3}
                overlap_uuids = ids_this & ids_other
                if len(overlap_uuids) > 0:
                    print(f"Warning: Found {len(overlap_uuids)} overlapping samples between {split} and {other_split} splits. These will be removed from the current split to avoid leakage.")
                    # Remove overlapping items from file_ids
                    file_ids = [it for it in file_ids if it.split('/')[2] not in overlap_uuids]
            except Exception:
                pass

        # Build datapath but include only samples where segmentation labels are available
        self.datapath = []
        skipped_no_seg = 0
        for item in file_ids:
            try:
                _, cat, uuid = item.split('/')
            except Exception:
                continue

            pts_path = os.path.join(root_dir, cat, uuid + '.txt')
            seg_path = os.path.join(root_dir, cat, uuid + '.seg')

            if not os.path.exists(pts_path):
                continue

            has_seg = False
            # explicit seg file
            if os.path.exists(seg_path):
                has_seg = True
            else:
                # search for candidate files with matching uuid
                candidates = glob.glob(os.path.join(os.path.dirname(pts_path), uuid + '.*'))
                for cand in candidates:
                    if cand == pts_path:
                        continue
                    try:
                        arr = np.loadtxt(cand)
                    except Exception:
                        continue
                    if arr.shape[0] == np.loadtxt(pts_path).shape[0] and (arr.ndim == 1 or (arr.ndim == 2 and arr.shape[1] == 1)):
                        seg_path = cand
                        has_seg = True
                        break
                # check for embedded last-column labels in pts file
                if not has_seg:
                    try:
                        pts_arr = np.loadtxt(pts_path)
                        if pts_arr.ndim == 2 and pts_arr.shape[1] > 3:
                            last_col = pts_arr[:, -1]
                            if np.all(np.mod(last_col, 1) == 0):
                                has_seg = True
                                # mark seg_path as None to indicate labels embedded in pts
                                seg_path = None
                    except Exception:
                        pass

            if has_seg:
                self.datapath.append((pts_path, seg_path))
            else:
                skipped_no_seg += 1

        print(f"[{split}] Found {len(self.datapath)} ShapeNet samples. Skipped {skipped_no_seg} samples with no segmentation labels.")

        # Cache is risky for ShapeNet (large), but for Lighter MLGCN we try small subset or load on fly
        # We will load ON FLY for ShapeNet to save RAM
        
    def __len__(self):
        return len(self.datapath)

    def __getitem__(self, idx):
        pts_path, seg_path = self.datapath[idx]
        
        # Load Points
        pts = np.loadtxt(pts_path).astype(np.float32)
        
        # Load Seg Labels
        seg = None
        # Primary: explicit seg file
        if seg_path is not None and os.path.exists(seg_path):
            try:
                seg = np.loadtxt(seg_path).astype(np.int64)
            except Exception:
                seg = None

        # Secondary: try to find nearby files that may contain segs (different extensions)
        if seg is None:
            # Look for files with same uuid in the category folder
            base = os.path.splitext(os.path.basename(pts_path))[0]
            pattern = os.path.join(self.root_dir, os.path.dirname(pts_path).replace(self.root_dir + os.sep, ''), base + '.*')
            # Use glob in the category folder to find candidate seg files
            import glob
            candidates = glob.glob(os.path.join(os.path.dirname(pts_path), base + '.*'))
            for cand in candidates:
                if cand == pts_path:
                    continue
                # try to load as ints and check length
                try:
                    arr = np.loadtxt(cand)
                except Exception:
                    continue
                if arr.shape[0] == pts.shape[0]:
                    # If single column or integer-like, accept as seg
                    if arr.ndim == 1 or arr.shape[1] == 1:
                        try:
                            seg = arr.astype(np.int64).reshape(-1)
                            break
                        except Exception:
                            continue

        # Tertiary: if points file itself contains extra columns, the last column may be seg labels
        if seg is None and pts.ndim == 2 and pts.shape[1] > 3:
            last_col = pts[:, -1]
            # check if last_col looks like integer labels
            if np.all(np.mod(last_col, 1) == 0):
                # heuristics: values within reasonable range
                if last_col.max() < self.config_num_classes() if hasattr(self, 'config_num_classes') else True:
                    seg = last_col.astype(np.int64)
                    # strip labels from pts coordinates
                    pts = pts[:, :3]

        # Final fallback: empty seg (warn)
        if seg is None:
            print(f"Warning: segmentation labels not found for {pts_path}. Using zeros placeholder.")
            seg = np.zeros(pts.shape[0], dtype=np.int64)

        # Sampling
        pts, seg = self.apply_sampling(pts, seg)
        
        # Norm
        pts = self.normalize(pts)
        
        if self.transform:
            pts = self.augment(pts)
            
        # Return: Points (3, N), SegLabel (N)
        return self.to_tensor(pts), torch.from_numpy(seg)
