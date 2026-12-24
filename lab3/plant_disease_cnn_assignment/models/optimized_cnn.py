"""Task 3 轻量化方向。只在自行设计网络时填写，其他方向可复用现有模型。"""
import torch.nn as nn


class OptimizedCNN(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        raise NotImplementedError("TODO 自主设计网络结构")

    def forward(self, x):
        """输入 [N, 3, H, W]，输出 [N, num_classes] 的 logits。"""
        raise NotImplementedError("TODO 前向传播")
