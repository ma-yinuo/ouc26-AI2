# L1 检查点与恢复

状态：代码与实验材料已提交 [PR #33](https://github.com/ma-yinuo/ouc26-AI2/pull/33)，模型 ZIP 已在本地校验，远程附件尚未发布。模型二进制不进入 Git。

- 本地权重：`lab3/plant_disease_cnn_assignment/outputs/L1/seed-42/best.pt`
- 本地交付 ZIP：`lab3/plant_disease_cnn_assignment/outputs/L1/seed-42/L1-OptimizedCNN-seed42-epoch10.zip`，包内为 best.pt 和 run.json；不随 Git 克隆分发，由组长另行共享，收到后先核对下列校验值。取得远程附件后在此补充地址。
- ZIP 字节数：92021；SHA-256：`de6e1f3edd2b4706b2d294afafb00f45753ce953cf08c25abb478383027c15a8`。
- best.pt 字节数：99235；SHA-256：`2ffb308af0399c079e8c2204c49d5c0f7ca14990c9d7e2786eeff01929de05a0`。
- 所选轮次：10；验证 loss=0.703257156；验证 Accuracy=69.92481203%。
- 类别编号：angular_leaf_spot=0，bean_rust=1，healthy=2。

从工程根目录运行 `python -B -X utf8 -m tasks.lightweight.run evaluate --checkpoint outputs/L1/seed-42/best.pt --output outputs/L1-recheck` 可只做推理、指标与绘图，不训练、不覆盖正式材料。恢复时使用任务内 `load_l1_checkpoint`，它重建 OptimizedCNN 并通过 weights_only=True 读权重；检查点含配置、映射、选中轮次和权重，不含优化器状态。

复核前先按上述摘要验证文件。其他机器先取得本分支的源码、正式 run/config 和 B 的固定数据划分，再恢复权重。
