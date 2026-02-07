import torch

def get_knn_graph(x, k=20):
    """
    Calculates k-nearest neighbors for a point cloud.
    
    Args:
        x: (B, C, N) Input features or coordinates. 
            Note: We expect channels-first (B, C, N) to match Conv1d conventions,
            but we transpose for distance calc.
        k: Number of neighbors.
        
    Returns:
        idx: (B, N, k) Indices of the k nearest neighbors.
    """
    batch_size, channels, num_points = x.shape
    
    # Transpose to (B, N, C) for matrix multiplication logic
    x = x.permute(0, 2, 1) 
    
    # Optimized pairwise distance calculation: ||a-b||^2 = a^2 - 2ab + b^2
    inner = -2 * torch.matmul(x, x.transpose(2, 1))
    xx = torch.sum(x**2, dim=2, keepdim=True)
    pairwise_distance = -xx - inner - xx.transpose(2, 1)
    
    # Retrieve indices of the top-k nearest neighbors
    # (B, N, N) -> (B, N, k)
    idx = pairwise_distance.topk(k=k, dim=-1)[1]
    
    return idx
