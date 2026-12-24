# 基于 CNN 的植物叶片病害识别

使用 Beans 图像区分健康叶片、角斑病和豆锈病。先阅读 [作业清单](ASSIGNMENT.md)，再从 config.py 和 data.py 开始。配套任务书规定实验内容，代码中的函数签名是实现建议。

本组的分工、选做加分实验、接口和材料交付路径见 [Lab 3 小组入口](../README.md)。E0 已完成。接收代码或权重请先看 [B 的基线交接说明](../docs/baseline-handoff.md)，解压附件后运行 `python check_handoff.py` 即可验收。

## 使用框架

解压后在包含 main.py 的项目目录打开终端。使用 Python 3.9 或以上版本，安装兼容的 PyTorch、torchvision 和其他依赖。

```bash
python -m pip install -r requirements.txt
```

图片另行准备，按 [数据目录说明](datasets/README.md) 放入 datasets/beans，保留官方划分。可从 [Beans 文件列表](https://huggingface.co/datasets/AI-Lab-Makerere/beans/tree/main/data) 获取 train.zip、validation.zip 和 test.zip。将解压后的 validation 目录改名为 val，确保各划分目录下直接放置三个类别文件夹。

代码中已给出 ImageFolder 加载示例、基础与增强变换、SimpleCNN、ImprovedCNN 和类别加权示例。E0 所需接口已实现，剩余 NotImplementedError 属于其他任务的可选扩展。

## 从数据到结果

1. 在 config.py 选择训练轮次和学习率。main.py 负责选择设备并组织实验。基础模型使用 simple 和 128×128 输入。
2. 在 transforms.py 选择训练及评估变换，在 data.py 创建加载器。可参考 reference_loaders。随机增强只用于训练。
3. 在 models/__init__.py 选择网络。在 train.py 实现训练和通用评估。用验证集观察效果，确定方案后再评估测试集。
4. 在 test.py 复用 train.evaluate，计算指标并整理预测记录。visualize.py 使用训练记录、混淆矩阵和逐图预测结果绘图。
5. 比较增强前后的验证集和测试集表现时，保持网络结构一致。参考 ImprovedCNN 还调整了通道数与池化方式，整体变化不能单独归因于 BatchNorm 或 Dropout。
6. 对比表可手工整理，也可以使用 experiments.py。分别记录验证集和测试集准确率，并结合参数量与训练时间讨论计算代价。可从 fit 的结果取 val_accuracy，用测试结果的 accuracy 填写 test_accuracy。

仅在需要重训 E0 时运行以下命令。复核已交付模型无需重训，详见上方交接说明。

```bash
python main.py
```

## 自主设计

Task 2 的自拟增强可放在 transforms.py。Task 3 可按优化方向修改 transforms.py、train.py、data.py 或 models/optimized_cnn.py。采用现有网络时无需实现新模型。不启用扩展时，保留参考模型默认参数并跳过相应函数。train.py 中给出的类别权重仅作示例，使用前核对类别顺序和训练集分布。
