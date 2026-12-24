# 检查点索引：A1 / seed-42

- **构造方式**：B 冻结基础包 `SimpleCNN`（num_classes=3，输入 `[N,3,128,128]`，输出 `[N,3]` logits；交叉熵前不加 Softmax），从 B 冻结权重配置从头训练。
- **选中轮次**：第 10 轮（最低验证 loss 0.490734，验证 Accuracy 0.7820）；已恢复该轮权重后评价。
- **本地文件**：`D:/2026秋/人工智能/实验/ouc26-AI2/lab3/.local/checkpoints/A1-seed-42-epoch10-best.pt`（位于 Git 忽略的 `.local/` 目录，不提交二进制）。
- **SHA-256**：`d50ca5edb3f9d80e2e452970adbdb5b42896174f80fc4619bb6465fe752d9ec0`
- **可访问附件/链接**：`https://github.com/ma-yinuo/ouc26-AI2/releases/download/lab3-a-checkpoints/A1-seed-42-epoch10-best.pt`
- **恢复方法**：`torch.load(path, map_location='cpu', weights_only=True)`，按 `config` 重建 `SimpleCNN`，加载 `model_state_dict`，类别映射 `{"angular_leaf_spot": 0, "bean_rust": 1, "healthy": 2}`，评估变换为 `Resize((128,128)) + ToTensor + Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])`。

> 交付前请将该权重文件上传到小组可访问附件或网盘，并把链接替换为真实地址；不要在 Git 中提交大二进制。
