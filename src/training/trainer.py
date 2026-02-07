import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import GradScaler, autocast
from tqdm import tqdm
import time
import numpy as np
from src.utils.model_stats import count_parameters, count_flops
from src.utils.logging import ExperimentLogger
from src.utils.metrics import calculate_accuracy, calculate_calss_accuracy

class Trainer:
    def __init__(self, model, train_loader, test_loader, config, dataset_config):
        self.config = config
        self.dataset_config = dataset_config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.test_loader = test_loader
        
        # Initialize Logger (place experiments under project root 'experiments' folder)
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
        experiments_root = os.path.join(project_root, 'experiments')
        self.exp_logger = ExperimentLogger(config['experiment_name'], root_dir=experiments_root)
        
        # Log Model Stats
        self.num_params = count_parameters(self.model)
        self.flops = count_flops(self.model, num_points=dataset_config['num_points'])
        
        self.exp_logger.log(f"Model: {config['model_config']}")
        self.exp_logger.log(f"Params: {self.num_params / 1e6:.2f}M")
        self.exp_logger.log(f"FLOPs: {self.flops / 1e9:.2f}G")
        
        # Optimization
        self.optimizer = optim.Adam(
            model.parameters(), 
            lr=config['training']['learning_rate'], 
            weight_decay=float(config['training']['weight_decay'])
        )
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=config['training']['epochs'], eta_min=1e-3
        )
        self.criterion = nn.CrossEntropyLoss()
        self.scaler = GradScaler('cuda')
        
        self.epochs = config['training']['epochs']
        self.best_acc = 0.0

    def train_one_epoch(self):
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        self.optimizer.zero_grad()
        
        for i, (data, label) in enumerate(tqdm(self.train_loader, desc="Training", leave=False)):
            data, label = data.to(self.device), label.to(self.device)
            
            with autocast('cuda'):
                outputs = self.model(data)
                loss = self.criterion(outputs, label.long())
                
            self.scaler.scale(loss).backward()
            
            # Gradient Accumulation
            if (i + 1) % self.config['training'].get('grad_accum_steps', 1) == 0:
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()
                
            total_loss += loss.item()
            
            # Accuracy Calc
            _, predicted = torch.max(outputs.data, 1)
            total += label.size(0)
            correct += (predicted == label).sum().item()
            
        return total_loss / len(self.train_loader), 100 * correct / total

    def evaluate(self):
        self.model.eval()
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for data, label in self.test_loader:
                data, label = data.to(self.device), label.to(self.device)
                with autocast('cuda'):
                    outputs = self.model(data)
                _, predicted = torch.max(outputs.data, 1)
                
                all_preds.append(predicted.cpu().numpy())
                all_labels.append(label.cpu().numpy())
        
        all_preds = np.concatenate(all_preds)
        all_labels = np.concatenate(all_labels)
        
        # Calculate Metrics
        oa = np.mean(all_preds == all_labels) * 100
        macc = calculate_calss_accuracy(all_preds, all_labels, num_classes=self.dataset_config['num_classes'])
        
        return oa, macc

    def run(self):
        self.exp_logger.log(f"Starting training on {self.device}...")
        
        for epoch in range(self.epochs):
            start_time = time.time()
            
            train_loss, train_acc = self.train_one_epoch()
            test_oa, test_macc = self.evaluate()
            
            self.scheduler.step()
            end_time = time.time()
            
            log_msg = (f"Epoch {epoch+1}/{self.epochs} | "
                       f"Loss: {train_loss:.4f} | "
                       f"Train Acc: {train_acc:.2f}% | "
                       f"Test OA: {test_oa:.2f}% | "
                       f"Test mAcc: {test_macc:.2f}% | "
                       f"Time: {end_time - start_time:.1f}s")
            self.exp_logger.log(log_msg)
            
            # Save Best Model
            if test_oa > self.best_acc:
                self.best_acc = test_oa
                save_path = self.exp_logger.get_checkpoint_path("best_model.pth")
                torch.save(self.model.state_dict(), save_path)
                self.exp_logger.log(f" ⭐ New Best Model saved to {save_path}")

        # Final Stats Saving
        final_stats = {
            "model": self.config['model_config'],
            "params": self.num_params,
            "flops": self.flops,
            "best_overall_accuracy": self.best_acc,
            "final_macc": test_macc
        }
        self.exp_logger.save_stats(final_stats)
        return self.best_acc
