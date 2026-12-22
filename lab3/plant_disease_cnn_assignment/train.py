"""E0 训练、通用评价及按验证损失选择模型。"""
from copy import deepcopy
from math import isfinite
from time import perf_counter

import torch
from torch import nn


def reference_weighted_loss(device):
    """老师提供的类别加权示例，E0 不启用。"""
    class_weights = torch.tensor([1.0, 1.3, 1.2], device=device)
    return nn.CrossEntropyLoss(weight=class_weights)


def build_criterion(config, train_class_counts, device):
    """E0 使用普通交叉熵，输入原始 logits 和整数标签。"""
    if config.use_class_weights:
        raise ValueError("E0 不使用类别权重，请在自定义任务中提供损失函数")
    return nn.CrossEntropyLoss().to(device)


def build_optimizer_and_scheduler(model, config):
    """E0 采用固定学习率 Adam。"""
    if config.optimizer_name.lower() != "adam" or config.scheduler_name is not None:
        raise ValueError("E0 要求 Adam 且不启用学习率调度")
    if not isfinite(config.learning_rate) or config.learning_rate <= 0:
        raise ValueError("学习率必须是正的有限数")
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    return optimizer, None


def _averages(loss_sum, correct, count):
    if not count:
        raise ValueError("数据加载器没有返回任何样本")
    if not isfinite(loss_sum):
        raise FloatingPointError("损失不是有限数，请检查数据和训练参数")
    return {"loss": loss_sum / count, "accuracy": correct / count}


def train_one_epoch(model, loader, criterion, optimizer, device):
    """训练一轮。损失函数对每批取均值，轮末按样本数加权。"""
    model.train()
    loss_sum = 0.0
    correct = count = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        n = labels.size(0)
        loss_sum += loss.item() * n
        correct += (logits.detach().argmax(dim=1) == labels).sum().item()
        count += n
    return _averages(loss_sum, correct, count)


@torch.inference_mode()
def evaluate(model, loader, criterion, device):
    """按加载顺序返回预测。验证与后续测试复用同一个函数。"""
    model.eval()
    loss_sum = 0.0
    y_true, y_pred, y_prob = [], [], []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss_sum += criterion(logits, labels).item() * labels.size(0)
        y_true.extend(labels.tolist())
        y_pred.extend(logits.argmax(dim=1).tolist())
        y_prob.extend(logits.softmax(dim=1).tolist())

    correct = sum(t == p for t, p in zip(y_true, y_pred))
    scores = _averages(loss_sum, correct, len(y_true))
    return dict(scores, y_true=y_true, y_pred=y_pred, y_prob=y_prob)


def fit(model, train_loader, val_loader, criterion, optimizer, scheduler, config, device):
    """完成全部轮次，恢复最低验证损失对应的权重。计时只涵盖训练和逐轮验证。"""
    if config.epochs < 1 or config.early_stopping_patience is not None:
        raise ValueError("请指定正整数轮数并关闭早停")
    history = []
    best_loss = float("inf")
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = perf_counter()
    for epoch in range(1, config.epochs + 1):
        lr = optimizer.param_groups[0]["lr"]
        train = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val = evaluate(model, val_loader, criterion, device)
        history.append({
            "epoch": epoch, "train_loss": train["loss"], "val_loss": val["loss"],
            "train_accuracy": train["accuracy"], "val_accuracy": val["accuracy"],
            "learning_rate": lr,
        })
        # 严格小于保留并列时较早的轮次。深拷贝避免后续更新覆盖最佳参数。
        if val["loss"] < best_loss:
            best_loss = val["loss"]
            selected_epoch = epoch
            best_state = deepcopy(model.state_dict())
        print(f"Epoch {epoch:02}/{config.epochs}  "
              f"train {train['loss']:.5f} / {train['accuracy']:.2%}  "
              f"val {val['loss']:.5f} / {val['accuracy']:.2%}  "
              f"best {selected_epoch}", flush=True)
        if scheduler is not None:
            scheduler.step()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = perf_counter() - start
    model.load_state_dict(best_state)
    model.eval()
    return {
        "model": model, "history": history, "selected_epoch": selected_epoch,
        "val_loss": best_loss, "val_accuracy": history[selected_epoch - 1]["val_accuracy"],
        "parameters": sum(p.numel() for p in model.parameters()), "training_seconds": seconds,
    }
