"""按实验配置创建模型，保留老师提供的网络结构。"""
from .simple_cnn import SimpleCNN


def build_model(config):
    """E0 使用 SimpleCNN，分类头的输入长度由 128×128 的图片尺寸决定。"""
    if config.model_name == "simple":
        if config.image_size != 128:
            raise ValueError("SimpleCNN 的第一层全连接要求输入图片为 128×128")
        return SimpleCNN(num_classes=config.num_classes)
    if config.model_name == "improved":
        from .improved_cnn import ImprovedCNN

        return ImprovedCNN(num_classes=config.num_classes)
    if config.model_name == "optimized":
        from .optimized_cnn import OptimizedCNN

        return OptimizedCNN(num_classes=config.num_classes)
    raise ValueError(f"未知模型 {config.model_name}")
