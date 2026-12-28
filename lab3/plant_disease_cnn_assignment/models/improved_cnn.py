"""Task 2 改进网络与固定骨架消融。

参考 ImprovedCNN 的结构：三组卷积（32/64/128 通道），每组卷积后依次接
BatchNorm、ReLU 和三次 2×2 最大池化中的前两次，第三次卷积后改用全局平均
池化；分类头为 Dropout + 128→3 线性层。

消融只切换 BatchNorm 与分类头 Dropout：
- ``use_batchnorm=False`` 时每个 BatchNorm 替换为 ``nn.Identity``，卷积仍保留
  原有偏置参数，其余通道、卷积、池化和分类头不变；
- ``dropout=0`` 时分类头 Dropout 替换为 ``nn.Identity``。
"""
import torch.nn as nn


class ImprovedCNN(nn.Module):
    def __init__(self, num_classes=3, use_batchnorm=True, dropout=0.3):
        super().__init__()
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError("dropout 应在 [0, 1) 内")
        self.use_batchnorm = bool(use_batchnorm)
        self.dropout = float(dropout)

        def norm(channels):
            return nn.BatchNorm2d(channels) if self.use_batchnorm else nn.Identity()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            norm(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            norm(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            norm(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=self.dropout) if self.dropout > 0 else nn.Identity(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# 参考组合默认为 BN 开、Dropout=0.3；改变通道或池化不能单独归因于 BN/Dropout。
