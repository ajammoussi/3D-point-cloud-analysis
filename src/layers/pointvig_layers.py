import torch
import torch.nn as nn
from src.layers.knn_graph import get_knn_graph

def get_graph_feature(x, k=32, dilation=1):
    """
    Implements Adaptive Dilated Graph Construction.
    
    Paper Equivalent:
    - 'k' the final number of neighbors (Paper: k=32)
    - 'search_k' is the sampling pool (Paper: m=64 if dilation=2)
    """
    B, C, N = x.shape
    
    # 1. Define 'm' (Search Pool) based on dilation
    # If dilation=1, m=k. If dilation=2, m=2k (64), etc.
    m = k * dilation
    
    # 2. Dynamic KNN (Semantic Search)
    # We search for 'm' neighbors first
    if dilation == 1:
        idx = get_knn_graph(x, k)
    else:
        search_k = min(m, N)
        idx_all = get_knn_graph(x, search_k)
        
        # 3. Dilated Sampling (Select 'k' from 'm')
        # This gives us the "Adaptive" sparse receptive field
        idx = idx_all[:, :, ::dilation]
        
        # Safety clip
        if idx.shape[2] > k:
            idx = idx[:, :, :k]

    # 4. Gather Neighbors
    x_flat = x.transpose(1, 2).contiguous().view(B*N, C)
    batch_offset = torch.arange(B, device=x.device).view(B, 1).mul(N).repeat(1, N*k).view(-1)
    idx_flat = idx.contiguous().view(B*N*k) + batch_offset
    
    x_neighbors = torch.index_select(x_flat, 0, idx_flat).view(B, N, k, C).permute(0, 3, 1, 2)
    
    return x_neighbors

class MRConv2d(nn.Module):
    """
    Max-Relative Graph Convolution with LeakyReLU(0.2)
    """
    def __init__(self, in_channels, out_channels, k=32, dilation=1, act_ratio=0.2):
        super().__init__()
        self.k = k
        self.dilation = dilation
        
        self.nn = nn.Sequential(
            nn.Conv2d(in_channels * 2, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=act_ratio) # Fixed: r=0.2 equivalent
        )

    def forward(self, x):
        x_neighbors = get_graph_feature(x, k=self.k, dilation=self.dilation)
        x_center = x.unsqueeze(-1).expand(-1, -1, -1, self.k)
        edge_feature = torch.cat([x_center, x_neighbors - x_center], dim=1)
        out = self.nn(edge_feature)
        return out.max(dim=-1)[0]

class FFN(nn.Module):
    def __init__(self, in_channels, hidden_ratio=4.0, drop=0.0, act_ratio=0.2):
        super().__init__()
        hidden_channels = int(in_channels * hidden_ratio)
        self.fc1 = nn.Sequential(
            nn.Conv1d(in_channels, hidden_channels, 1),
            nn.BatchNorm1d(hidden_channels),
            nn.LeakyReLU(negative_slope=act_ratio)
        )
        self.fc2 = nn.Sequential(
            nn.Conv1d(hidden_channels, in_channels, 1),
            nn.BatchNorm1d(in_channels),
        )
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class PointViGBlock(nn.Module):
    def __init__(self, channels, k=32, dilation=1, drop=0.0):
        super().__init__()
        self.grapher = MRConv2d(channels, channels, k=k, dilation=dilation)
        self.ffn = FFN(channels, drop=drop)
    
    def forward(self, x):
        x = x + self.grapher(x)
        x = x + self.ffn(x)
        return x
