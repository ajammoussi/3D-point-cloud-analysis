import torch
import torch.nn as nn
from src.layers.pointvig_layers import PointViGBlock

class PointViG(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.task = config.get('task', 'classification')
        
        in_channels = config.get('in_channels', 3)
        stem_dim = config.get('stem_dim', 64)
        k = config.get('k', 32)
        dilations = config.get('dilations', [1, 2, 4, 8])
        dropout = config.get('dropout', 0.5)
        
        # 1. Stem (Input Embedding)
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, stem_dim, 1),
            nn.BatchNorm1d(stem_dim),
            nn.GELU()
        )
        
        # 2. Backbone (PointViG Blocks)
        self.blocks = nn.ModuleList()
        self.stage_channels = []
        
        current_dim = stem_dim
        
        for i, block_cfg in enumerate(config['blocks']):
            out_dim = block_cfg['channels']
            dilation = dilations[i] if i < len(dilations) else 1
            
            # Transition layer if channels change
            if current_dim != out_dim:
                self.blocks.append(nn.Sequential(
                    nn.Conv1d(current_dim, out_dim, 1),
                    nn.BatchNorm1d(out_dim),
                    nn.GELU()
                ))
                current_dim = out_dim
            
            # PointViG Block (Grapher + FFN)
            self.blocks.append(PointViGBlock(current_dim, k=k, dilation=dilation, drop=0.1))
            self.stage_channels.append(current_dim)

        # 3. Heads
        # Feature aggregation
        total_dim = sum(self.stage_channels) + current_dim # Rough estimate of concat size if needed
        emb_dims = config.get('emb_dims', 1024)
        
        # We use the final feature for the head to keep it lightweight
        self.conv_emb = nn.Sequential(
            nn.Conv1d(current_dim, emb_dims, 1),
            nn.BatchNorm1d(emb_dims),
            nn.GELU()
        )
        
        num_classes = config.get('num_classes', 40)
        
        if self.task == 'classification':
            self.classifier = nn.Sequential(
                nn.Linear(emb_dims * 2, 512),
                nn.BatchNorm1d(512),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(512, 256),
                nn.BatchNorm1d(256),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(256, num_classes)
            )
        elif self.task == 'segmentation':
            # For segmentation, we concat all stages for multi-scale info
            # Re-calculate total dims based on exact block construction
            self.seg_head = nn.Sequential(
                nn.Conv1d(emb_dims + current_dim, 512, 1), # Simplified for VRAM
                nn.BatchNorm1d(512),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Conv1d(512, num_classes, 1)
            )

    def forward(self, x):
        # x: (B, 3, N)
        B, N = x.shape[0], x.shape[2]
        
        x = self.stem(x)
        
        local_features = []
        
        for block in self.blocks:
            x = block(x)
            # Store output if it's a PointViGBlock (not a transition layer)
            if isinstance(block, PointViGBlock):
                local_features.append(x)
        
        # Global Feature
        x_emb = self.conv_emb(x) # (B, 1024, N)
        x_max = x_emb.max(dim=2)[0]
        x_avg = x_emb.mean(dim=2)
        
        if self.task == 'classification':
            x_global = torch.cat([x_max, x_avg], dim=1)
            return self.classifier(x_global)
            
        elif self.task == 'segmentation':
            x_max_expand = x_max.unsqueeze(2).repeat(1, 1, N)
            x_concat = torch.cat([x, x_max_expand], dim=1)
            return self.seg_head(x_concat)
