import os
import logging
import json
from datetime import datetime

class ExperimentLogger:
    def __init__(self, experiment_name, root_dir="experiments"):
        """
        Creates a folder: root_dir/experiment_name/
        """
        self.exp_dir = os.path.join(root_dir, experiment_name)
        self.ckpt_dir = os.path.join(self.exp_dir, "checkpoints")
        self.logs_dir = os.path.join(self.exp_dir, "logs")
        
        os.makedirs(self.ckpt_dir, exist_ok=True)
        os.makedirs(self.logs_dir, exist_ok=True)
        
        # Setup Python Logger
        self.logger = logging.getLogger(experiment_name)
        self.logger.setLevel(logging.INFO)
        if not self.logger.handlers:
            # File handler
            fh = logging.FileHandler(os.path.join(self.logs_dir, "training.log"))
            fh.setFormatter(logging.Formatter('%(asctime)s - %(message)s'))
            self.logger.addHandler(fh)
            
            # Console handler
            ch = logging.StreamHandler()
            ch.setFormatter(logging.Formatter('%(message)s'))
            self.logger.addHandler(ch)

        self.logger.propagate = False

    def log(self, message):
        self.logger.info(message)
        
    def save_stats(self, stats_dict, filename="final_stats.json"):
        path = os.path.join(self.exp_dir, filename)
        # Convert non-serializable items if needed
        clean_dict = {k: float(v) if hasattr(v, 'item') else v for k, v in stats_dict.items()}
        
        with open(path, 'w') as f:
            json.dump(clean_dict, f, indent=4)
        self.log(f"Stats saved to {path}")
        
    def get_checkpoint_path(self, name="best_model.pth"):
        return os.path.join(self.ckpt_dir, name)
    