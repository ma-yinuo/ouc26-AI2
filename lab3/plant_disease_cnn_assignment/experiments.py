"""模型对比表可手工整理。下面提供可选的代码整理方式。"""


def summarize_results(records):
    """每条记录包含模型与设置、val_accuracy、test_accuracy、parameters、
    training_seconds。可附加 Macro-F1 和混淆矩阵等，返回模型对比表。"""
    raise NotImplementedError("TODO summarize_results")


def custom_experiments(config):
    """Task 2 自主优化或 Task 3 对比与消融（选做加分）。
    自行选择改变的因素和对照条件，返回各组独立配置。"""
    raise NotImplementedError("TODO custom_experiments")
