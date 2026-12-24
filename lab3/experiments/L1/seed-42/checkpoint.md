# L1 检查点与恢复

状态：代码与实验材料已提交 [PR #33](https://github.com/ma-yinuo/ouc26-AI2/pull/33)，冻结检查点已通过 [GitHub 预发布页](https://github.com/ma-yinuo/ouc26-AI2/releases/tag/lab3-l1-seed42-epoch10)共享。模型二进制不进入 Git，发布附件不代表 PR 已合并。

- 本地权重：`lab3/plant_disease_cnn_assignment/outputs/L1/seed-42/best.pt`
- [下载检查点 ZIP](https://github.com/ma-yinuo/ouc26-AI2/releases/download/lab3-l1-seed42-epoch10/L1-OptimizedCNN-seed42-epoch10.zip)，包内为 best.pt 和 run.json。附件不含原始图片；下载后先核对下列校验值。
- ZIP 字节数：92021；SHA-256：`de6e1f3edd2b4706b2d294afafb00f45753ce953cf08c25abb478383027c15a8`。
- best.pt 字节数：99235；SHA-256：`2ffb308af0399c079e8c2204c49d5c0f7ca14990c9d7e2786eeff01929de05a0`。
- 所选轮次：10；验证 loss=0.703257156；验证 Accuracy=69.92481203%。
- 类别编号：angular_leaf_spot=0，bean_rust=1，healthy=2。

在工程根目录下载并解压到一个新的目录，例如：

```powershell
$l1Zip = Join-Path $PWD 'outputs/L1-shared.zip'
if (Test-Path -LiteralPath $l1Zip) { throw '目标 ZIP 已存在，请先检查已有文件' }
Invoke-WebRequest -Uri 'https://github.com/ma-yinuo/ouc26-AI2/releases/download/lab3-l1-seed42-epoch10/L1-OptimizedCNN-seed42-epoch10.zip' -OutFile $l1Zip
if ((Get-FileHash -LiteralPath $l1Zip -Algorithm SHA256).Hash -ne 'de6e1f3edd2b4706b2d294afafb00f45753ce953cf08c25abb478383027c15a8') { throw 'ZIP 校验失败' }
if (Test-Path -LiteralPath './outputs/L1-shared') { throw '解压目录已存在，请先检查已有文件' }
Expand-Archive -LiteralPath $l1Zip -DestinationPath ./outputs/L1-shared
python -B -X utf8 -m tasks.lightweight.run evaluate --checkpoint outputs/L1-shared/best.pt --output outputs/L1-recheck
```

该命令只做推理、指标与绘图，不训练、不覆盖正式材料。恢复时使用任务内 `load_l1_checkpoint`，它重建 OptimizedCNN 并通过 weights_only=True 读权重；检查点含配置、映射、选中轮次和权重，不含优化器状态。仓库的正式 run.json 与附件内的 run.json 数值一致，可能因换行规范化而字节不同；权重与整个 ZIP 按上表摘要核验。

其他机器先取得本分支源码、正式 run/config 和 B 的固定数据划分，再恢复权重。预发布标签固定原始实验记录；复现入口修复在 PR #33 最新分支，使用最新分支运行上述命令。
