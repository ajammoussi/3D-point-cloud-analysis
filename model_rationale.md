# Model Rationale: Why MLGCN & PointViG?

This document explains the design choices behind selecting **MLGCN** (Multi-Level Graph Convolutional Network) and **PointViG** (Point Vision Graph) for this framework. Our primary goal is **high efficiency** without sacrificing accuracy, enabling these models to run on consumer hardware (e.g., laptop GPUs like RTX 4050) with limited VRAM.

---

## 1. The Bottleneck of 3D Deep Learning

Traditional point cloud methods often suffer from computational scalability issues:
*   **PointNet++**: Hierarchical sampling is effective but can be slow due to the set abstraction layers.
*   **DGCNN (Dynamic Graph CNN)**: Dynamically re-computing the k-Nearest Neighbors (KNN) graph at *every* layer is extremely expensive ($O(L \cdot N^2)$ or $O(L \cdot N \log N)$), making it the primary bottleneck for training and inference.
*   **Transformers (PCT, PointMAE)**: Global attention mechanisms equate to $O(N^2)$ complexity, demanding massive VRAM.

We address these by using architectures that optimize the **Structure-Computation trade-off**.

---

## 2. MLGCN: Multi-Level Graph Convolutional Network

**MLGCN** is designed to minimize the cost of graph construction while maintaining the expressiveness of graph convolutions.

### Core Innovation: Shared KNN Graphs
Instead of re-computing the KNN graph at every single layer (like DGCNN), MLGCN organizes layers into **GNN Blocks**. Within a block, the graph structure (KNN) is computed **once** and reused across multiple convolutions.

*   **Standard DGCNN**: 1 KNN per Conv Layer.
*   **MLGCN**: 1 KNN per *Block* (where a Block contains $M$ Conv Layers).

### Mathematical Formulation
Given input features $X \in \mathbb{R}^{N \times C}$:

1.  **Graph Construction (Once per Block)**:
    We compute the k-Nearest Neighbors **only once** at the beginning of each block to save computation.
    $$ \mathcal{N}(i) = \text{KNN}(x_i, k) $$

2.  **Repeated Convolutions (GCN Layers)**:
    The features are passed through multiple GCN layers using the *same* fixed neighbor indices $\mathcal{N}(i)$.
    For layer $l$ in the block:
    
    a. **Edge Feature Construction**:
    $$ e_{ij}^{(l)} = \text{Concat}(x_i^{(l)}, x_j^{(l)} - x_i^{(l)}) $$
    
    b. **Aggregation**:
    $$ x_i^{(l+1)} = \max_{j \in \mathcal{N}(i)} \sigma \left( \mathbf{W}^{(l)} \cdot e_{ij}^{(l)} \right) $$
    
    Where:
    *   $\mathbf{W}^{(l)}$: Learnable weights (Implemented as 1x1 Conv).
    *   $\sigma$: Activation (LeakyReLU with slope 0.2).
    *   The graph $\mathcal{N}$ is **static** across these layers, avoiding the expensive $O(N^2)$ KNN re-calculation.

### Efficiency Gain
By reducing the frequency of KNN computations, we significantly drop the FLOPs and inference latency. This allows us to work with deeper networks (more layers) within the same computational budget.

---

## 3. PointViG: Point Vision Graph

**PointViG** adapts the "Vision GNN" (ViG) paradigm to 3D point clouds. Our implementation uses a **simplified, highly efficient variant** of the original paper's architecture to maximize speed on consumer hardware.

### Design Choice: KNN-based Dilated Graph
While the original PointViG paper utilizes **Ball-Query** with radius-based constraints and masking for semantic segmentation (S3DIS), our implementation utilizes a **KNN-based Dilated Sampling** strategy. This avoids the irregular memory access patterns of radius search and masking, ensuring consistent GPU throughput.

### Mathematical Formulation (Implementation Specific)
1.  **Deterministic Dilated Sampling**:
    Instead of semantic adaptive sampling, we perform a deterministic dilation on the K-Nearest Neighbors. We first retrieve a larger pool of neighbors ($k \times d$) and sample uniformly.
    
    Let the sorted nearest neighbors of point $i$ be $\mathcal{N}_{total} = \text{KNN}(x_i, k \times d)$.
    The dilated neighborhood $\mathcal{N}_d(i)$ is formed by taking every $d$-th neighbor from this sorted list:
    $$ \mathcal{N}_d(i) = \{ n_1, n_{1+d}, n_{1+2d}, \dots, n_{1+(k-1)d} \} $$
    
    *   This approximation captures the "expanded receptive field" effect of the original paper ($O(N)$ breadth) while maintaining the $O(N \log N)$ or $O(N^2)$ efficiency of standard KNN implementations, without the overhead of radius checks.

2.  **Max-Relative Graph Convolution (MRConv)**:
    The "Grapher" module matches the paper's core convolution logic:
    
    a. **Edge Feature**:
    $$ e_{ij} = \text{Concat}(x_i, x_j - x_i) $$
    
    b. **Aggregation**:
    $$ h_i = \max_{j \in \mathcal{N}_d(i)} \sigma(\mathbf{W}_{mr} \cdot e_{ij}) $$
    
    c. **Residual Connection**:
    $$ x'_i = x_i + h_i $$

3.  **FFN (Feed-Forward Network)**:
    Standard point-wise MLP with residual connection:
    $$ x''_i = x'_i + \text{MLP}(x'_i) $$

### Efficiency Gain
*   **Linear Complexity**: Complexity remains $O(N \times k)$ in terms of graph edges.
*   **Global Context**: Stacking blocks with dilations $[1, 2, 4, 8]$ allows the model to "see" the entire object geometry efficiently, simulating global attention.

---

## Summary of Advantages

| Feature | DGCNN / PointNet++ | Our Implementation (MLGCN / PointViG) |
| :--- | :--- | :--- |
| **Graph Construction** | Expensive (Every Layer) | **Optimized** (Shared / Dilated KNN) |
| **Receptive Field** | Local | **Global** (via Stacking & Dilation) |
| **Memory Efficiency** | Low (High Cache Misses) | **High** (Deterministic Memory Access) |
| **Target Hardware** | Server / High VRAM | **Consumer / Laptop GPU** |

These optimizations are explicitly designed to enable training on limited VRAM environments (e.g., RTX 4050 mobile) where standard implementations of Transformers or dense DGCNNs would OOM.
