# 本机分割与训练的硬件选择

Apollo 可以单独安装显卡运行环境。安装前先确认 [CPU 版和模型已就绪](../../Apollo/README.md)。这里的设置只影响 Apollo 的分割和指定的训练脚本，Photoshop 和 Astra 各自使用自己的执行环境。

## 怎样启用

在仓库根目录打开 PowerShell，运行以下命令。安装后的显卡依赖保存在当前用户目录中。请先退出已经启动的本地服务，使下一次启动能读到设置。

```powershell
py -3.12 -B -X utf8 Apollo/install_accelerator.py cuda
$env:OYSTER_APOLLO_DEVICE = "auto"
```

- NVIDIA 用户可选 CUDA。当前构建测试组合为 Windows x64、Python 3.12、PyTorch 2.10.0+cu128、ONNX Runtime 1.24.4。版本要求见 [PyTorch 安装矩阵](https://pytorch.org/get-started/previous-versions/) 和 [ONNX Runtime CUDA 兼容表](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)。
- 其他兼容 Windows 显卡可把安装参数改为 `directml`。参考 [DirectML 执行提供程序](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html)。DirectML 仅用于兼容的 ONNX 网络，不能代替 PyTorch 的 CUDA 训练。
- [设备选择](../../Apollo/apollo_compute.py) 默认按已安装的运行环境选择。若可用显存不足、某个模型不支持加速或初始化失败，可使用 CPU。设置 `$env:OYSTER_APOLLO_DEVICE = "cpu"` 后从同一窗口启动服务，可把显存留给 Photoshop。再设为 `auto` 并重启服务即可恢复。检查实际执行记录时要逐个查看模型的运行设备。
- 数据下载、图片解码、去重、生成索引、整理分区与浏览器交互仍主要使用 CPU。训练单独配置设备，先跑一次小样本并检查显存峰值，不要同时装入多套大型模型。

## 本机实测

测试机使用 RTX 5060 Ti 8 GB、i5-14600KF、32 GB 内存。分割基准在同一台电脑上分批测量，照片、缓存、后台程序和驱动均会改变结果。

| 工作负载 | CPU | GPU | 解读 |
| --- | ---: | ---: | --- |
| 单个 B0 网络中位耗时，CUDA 对照 | 72.70 毫秒 | 8.27 毫秒 | 仅含网络运行 |
| 单个 B0 网络中位耗时，DirectML 对照 | 85.37 毫秒 | 11.84 毫秒 | 使用单独一轮 CPU 基准 |
| 12 张长边约 1152 像素，首次分割 | 8.25 秒 | 38.98 秒 | 首次装载耗时较大 |
| 后续分割中位耗时 | 4.28 秒 | 1.11 秒 | 保持服务驻留 |
| 同一批合计 | 75.29 秒 | 53.09 秒 | 包含首次装载 |
| Odin 1.4 XGBoost 66 轮，三次中位耗时 | 2.58 秒 | 2.11 秒 | 只比较相同算法的训练时间 |

同一批分割结果的 5,849,872 个像素位置中，按标签通道统计的一致率约为 99.93%。一致率描述两个运行环境的输出相似度，无法代替人工标注精度。整图高分辨率细化还需切块、重叠合并和回到原图边缘，不能将表中的缩放图耗时直接套用。

对于反复处理多张照片，优先选择已经预热的 GPU。只试一张小图或 Photoshop 接近显存上限时，可先选 CPU。Odin 小型表格任务的速度增益有限，模型是否更换仍取决于 [独立验证](ODIN.md)。[XGBoost 对照脚本](odin_acceleration.py) 使用 [XGBoost GPU 实现](https://xgboost.readthedocs.io/en/stable/gpu/index.html)。
