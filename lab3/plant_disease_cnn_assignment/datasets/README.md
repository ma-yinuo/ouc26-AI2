# 数据目录说明


保留官方划分，将validation目录统一命名为val。

```text
beans/
  train/
    angular_leaf_spot/
    bean_rust/
    healthy/
  val/
    angular_leaf_spot/
    bean_rust/
    healthy/
  test/
    angular_leaf_spot/
    bean_rust/
    healthy/
```

三份数据均包含同名类别目录。ImageFolder通常按名称排序建立类别编号，
不要将文档列举顺序当成类别编号。文档给出的1034/133/128为参考数量，
请以实际统计为准。不得用复制图片的方式补足数量，不得重新混合划分。
