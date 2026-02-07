import torch
import numpy as np

def calculate_accuracy(outputs, labels):
    """
    Args:
        outputs: (B, Num_Classes) Logits
        labels: (B,) Ground Truth
    Returns:
        acc: float
    """
    _, predicted = torch.max(outputs.data, 1)
    total = labels.size(0)
    correct = (predicted == labels).sum().item()
    return 100 * correct / total

def calculate_calss_accuracy(pred_np, target_np, num_classes=40):
    """
    Computes mean Class Accuracy (mAcc) which is better for imbalanced data.
    """
    class_acc = np.zeros((num_classes, 3)) # seen, correct, acc
    for i in range(len(target_np)):
        k = target_np[i]
        class_acc[k, 0] += 1
        if pred_np[i] == k:
            class_acc[k, 1] += 1
            
    # Avoid division by zero
    mask = class_acc[:, 0] > 0
    class_acc[mask, 2] = class_acc[mask, 1] / class_acc[mask, 0]
    
    return np.mean(class_acc[mask, 2]) * 100
