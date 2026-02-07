import torch
import torch.nn as nn
import torch.nn.functional as F
from src.layers.gnn_block import GNNBlock

class MLGCN(nn.Module):
    def __init__(self, config):
        super(MLGCN, self).__init__()
        self.config = config
        self.k = config.get('k', 20)
        self.task = config.get('task', 'classification') # 'classification' or 'segmentation'
        
        # Dynamic Backbone
        self.gnn_blocks = nn.ModuleList()
        input_channels = config.get('in_channels', 3)
        total_gnn_out = 0
        
        # For segmentation, we often want to track intermediate sizes
        self.inter_channels = []

        for block_cfg in config['blocks']:
            out_channels = block_cfg['channels']
            self.gnn_blocks.append(
                GNNBlock(in_channels=input_channels, hidden_channels=out_channels, k=self.k)
            )
            self.inter_channels.append(out_channels)
            total_gnn_out += out_channels
            input_channels = out_channels

        # Embedding Layer (Global)
        emb_dims = config.get('emb_dims', 1024)
        self.conv_emb = nn.Sequential(
            nn.Conv1d(total_gnn_out, emb_dims, kernel_size=1, bias=False),
            nn.BatchNorm1d(emb_dims),
            nn.LeakyReLU(negative_slope=0.2)
        )
        
        if self.task == 'classification':
            num_classes = config.get('num_classes', 40)
            self.classifier = nn.Sequential(
                nn.Linear(emb_dims * 2, 512),
                nn.BatchNorm1d(512),
                nn.LeakyReLU(negative_slope=0.2),
                nn.Dropout(0.5),
                nn.Linear(512, 256),
                nn.BatchNorm1d(256),
                nn.LeakyReLU(negative_slope=0.2),
                nn.Dropout(0.5),
                nn.Linear(256, num_classes)
            )
        elif self.task == 'segmentation':
            # Segmentation Head
            # We concatenate: [Local Features (total_gnn_out) + Global Features (emb_dims)]
            num_part_classes = config.get('num_classes', 50) # ShapeNet has 50 parts
            seg_in_dim = total_gnn_out + emb_dims
            
            self.seg_head = nn.Sequential(
                nn.Conv1d(seg_in_dim, 256, kernel_size=1),
                nn.BatchNorm1d(256),
                nn.LeakyReLU(negative_slope=0.2),
                nn.Dropout(0.2),
                nn.Conv1d(256, 128, kernel_size=1),
                nn.BatchNorm1d(128),
                nn.LeakyReLU(negative_slope=0.2),
                nn.Conv1d(128, num_part_classes, kernel_size=1)
            )

    def forward(self, x):
        # x: (B, 3, N)
        B, C, N = x.shape
        
        local_features = []
        current_x = x
        
        # 1. Backbone
        for block in self.gnn_blocks:
            current_x = block(current_x)
            local_features.append(current_x)
        
        # Concatenate all local levels: (B, sum_channels, N)
        x_concat = torch.cat(local_features, dim=1)
        
        # 2. Global Embedding
        x_emb = self.conv_emb(x_concat) # (B, emb_dims, N)
        x_max = x_emb.max(dim=2)[0]     # (B, emb_dims)
        
        if self.task == 'classification':
            x_avg = x_emb.mean(dim=2)
            x_global = torch.cat((x_max, x_avg), dim=1) # (B, emb_dims*2)
            return self.classifier(x_global)
            
        elif self.task == 'segmentation':
            # 3. Repeat Global Feature
            x_max_expanded = x_max.unsqueeze(-1).repeat(1, 1, N) # (B, emb_dims, N)
            
            # 4. Concat Local + Global
            x_fused = torch.cat([x_concat, x_max_expanded], dim=1) # (B, sum+emb, N)
            
            # 5. Point-wise Classification
            out = self.seg_head(x_fused) # (B, num_parts, N)
            return out
