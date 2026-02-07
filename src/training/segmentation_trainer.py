import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import GradScaler, autocast
from tqdm import tqdm
import time
import numpy as np
from src.utils.logging import ExperimentLogger
from src.utils.model_stats import count_parameters, count_flops

class SegmentationTrainer:
    def __init__(self, model, train_loader, test_loader, config, dataset_config):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.test_loader = test_loader
        
        # Initialize Logger under project root experiments folder
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
        experiments_root = os.path.join(project_root, 'experiments')
        self.exp_logger = ExperimentLogger(config['experiment_name'], root_dir=experiments_root)
        
        # Stats
        self.exp_logger.log(f"Params: {count_parameters(model)/1e6:.2f}M")
        
        self.optimizer = optim.Adam(model.parameters(), lr=config['training']['learning_rate'])
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=config['training']['epochs'])
        self.criterion = nn.CrossEntropyLoss()
        self.scaler = GradScaler('cuda')
        self.best_iou = 0.0

    def calculate_miou(self, preds, labels, num_classes):
        """
        preds: (B, N)
        labels: (B, N)
        """
        ious = []
        preds = preds.view(-1).cpu().numpy()
        labels = labels.view(-1).cpu().numpy()
        
        for cls in range(num_classes):
            pred_inds = preds == cls
            target_inds = labels == cls
            intersection = (pred_inds & target_inds).sum()
            union = (pred_inds | target_inds).sum()
            if union > 0:
                ious.append(intersection / union)
        return np.mean(ious) * 100

    def run_epoch(self, loader, is_train=True):
        if is_train: self.model.train()
        else: self.model.eval()
        
        total_loss = 0
        all_preds = []
        all_labels = []
        
        iter_wrapper = tqdm(loader, desc="Train" if is_train else "Eval", leave=False)
        for data, label in iter_wrapper:
            data, label = data.to(self.device), label.to(self.device)
            
            with torch.set_grad_enabled(is_train):
                with autocast('cuda'):
                    # Output: (B, Classes, N)
                    logits = self.model(data)
                    # Loss expects (B, Classes, N) vs (B, N)
                    loss = self.criterion(logits, label)
                
                if is_train:
                    self.optimizer.zero_grad()
                    self.scaler.scale(loss).backward()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()

            total_loss += loss.item()
            
            # Store for metrics
            preds = logits.argmax(dim=1) # (B, N)
            if not is_train: # Only store full eval data to save RAM
                all_preds.append(preds.cpu())
                all_labels.append(label.cpu())

        if not is_train:
            all_preds = torch.cat(all_preds, dim=0)
            all_labels = torch.cat(all_labels, dim=0)
            miou = self.calculate_miou(all_preds, all_labels, self.model.config['num_classes'])
            return total_loss / len(loader), miou
        else:
            return total_loss / len(loader), 0.0

    def run(self):
        self.exp_logger.log("Starting Segmentation Training...")
        for epoch in range(self.config['training']['epochs']):
            start = time.time()
            train_loss, _ = self.run_epoch(self.train_loader, is_train=True)
            test_loss, test_miou = self.run_epoch(self.test_loader, is_train=False)
            self.scheduler.step()
            
            self.exp_logger.log(f"Epoch {epoch+1} | Loss: {train_loss:.4f} | Test mIoU: {test_miou:.2f}% | Time: {time.time()-start:.0f}s")
            
            if test_miou > self.best_iou:
                self.best_iou = test_miou
                torch.save(self.model.state_dict(), self.exp_logger.get_checkpoint_path("best_seg_model.pth"))
        
        self.exp_logger.save_stats({"best_miou": self.best_iou})
