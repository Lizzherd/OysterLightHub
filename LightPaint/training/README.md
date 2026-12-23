# Yggdrasil · 摄影光照先验模型

[![Yggdrasil](../../docs/architecture/yggdrasil.png)](../../docs/architecture/README.md)

给照片打光，先读当前画面的层次，再决定哪些位置应该亮、哪些位置应该保留。模型估计相近照片里常见的明度和色差范围。Ag*Picasso* 把可用的数值作为弱参考交给 Astra，随后本机将方案变为可调整的蒙版。正常使用直接读取随项目提供的 [JSON 模型](../assets)，无需安装训练环境。

[技术路线图](../../docs/architecture/README.md) · [面板与复测教程](../README.md#复盘与经验) · [当前验证数据](portrait-validation.json) · [首轮对照](benchmark-v1.json)

## 当前四个分支

| 分支 | 默认版本 | 在绘光时做什么 | 评估边界 |
| --- | --- | --- | --- |
| [Odin](ODIN.md) | 1.3.0 | 复核整图高光、局部对比与冷暖 | 估计另一套取样的读数，不能还原灯具 |
| [Sif](SIF.md) | 1.3.0 | 从周围明暗估计面部反差范围 | 遮挡、大角度、多人需逐一核对 |
| [Thor](THOR.md) | 1.3.1 | 根据背景物体和环境判断受光 | [1.4 空间模型](THOR14.md) 需另行开启。[1.7 建筑研究](thor17_study.md) 尚未接入 |
| [Loki](LOKI.md) | 1.2.0 | 估计室内材质随灯位改变的明暗 | 玻璃和金属需先检查反射方向和遮挡 |

各分支有独立版本。[基础模型](../assets/portrait-model.json) 仍保留原有统计参考。复制项目能带走已发布的权重，自己的 [经验记录](../README.md#数据保存在什么地方) 需另外备份。分割与训练设备可参考 [硬件指南](ACCELERATION.md)。

图像统计误差、同一灯位下的视觉改善与 Photoshop 图层执行精度需分别检验。Astra 的基础权重由模型提供方管理。

另见[按灯位验证面部响应](FACE-RESPONSE.md)。这个实验单独测量同一张脸在不同灯位下的变化。只将定性的方向检查用于绘光，实验权重未接入默认模型。

## 如何读这次结果

<!-- release-begin -->
**基础统计模型 1.2.0** 使用 8,926 张 COS 摄影主集，包含 6,361 篇作品、2,141 个平台内发布账号。另有 216 张按账号隔离，只用于外部复核。下表是基础版对训练中位数的比较。后续分支分别记录版本和基线。

| 检查对象 | 训练 | 验证 | 测试 | 外部 | 测试平均误差降低 | 外部平均误差降低 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 全图 | 5,962 | 1,349 | 1,615 | 216 | 40.70% | 39.33% |
| 可用面部子集 | 4,213 | 1,001 | 1,178 | 178 | 4.28% | 3.30% |

训练、验证、测试与外部四列按发布账号分隔，面部子集包含在全图中。艺术人像仅补充人像训练，基础版接受 294 张此类候选，其中 72 张用于面部训练，权重合计约 1.57%。发布账号与摄影师身份未必相同。
<!-- release-end -->

每项先求各作者的平均绝对误差，再让每位作者等权，与训练集加权中位数比较。表中是各项相对误差降幅的算术平均。若某一项没有通过验证，回退总体中位数，对应降幅为 0。负值说明该项在此集合上较差。区间估计取第 25、50、75 百分位，`bandCoverage` 单独记录实际覆盖比例。模型侧的误差包含运行时可能因输入过于极端而跳过的照片。

**不要将上述百分比写成审美提升。** 全图特征与目标从同一幅图取得，很多指标可直接测量。这个实验检查分布估计，无法单凭照片知道现场灯的型号、真实距离、色温或强度。头侧区域可能包含头发、饰品或背景，面部改善幅度较小。发布迭代复用部分评估图，严谨的下一轮需另留新作者及新照片。多人、面具和大角度姿势另做人工核验。

## 怎样学习

1. 先检查单帧，剔除插画、明显拼图、过大的水印和无关内容。人像主集以米游社、小红书、抖音的 COS 摄影为主。平台互动数据只作站内弱信号。米游社采用点赞与两倍收藏的合计，并考虑浏览量，其他来源按可见赞数排序。互动量不等于好评率。降低同一作品连拍和大量投稿账号的权重。
2. 先按清单裁图并旋转。用 48 × 48 网格取样，得到 14 项亮度分位、中心与边缘差、上下和左右差、红蓝差和通道极差特征。目标包括亮部跨度、亮部比例、明暗部冷暖差、暗部通道差、水平和垂直亮度关系、局部反差。
3. 训练时，[YuNet](https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/README.md) 只定位临时测量区域，不识别身份。按眼距、姿态、遮挡和区域反差筛掉不稳的点。面部另测 8 项，例如两颊明暗差、眼窝反差和面部相对头侧的亮度差。运行时由模型推断参考范围，面板内的本图局部检查使用另外的取样点。
4. 平台内作者作为一组。由 `fit.partition` 稳定分配约 65% 训练、15% 验证、20% 测试，实际按作者作品量波动。作者别名必须稳定，跨平台同一人未必能关联。差分哈希和几何检索也无法排除所有同源图片。外部复核照片不参加拟合及选择。
5. 全图用 [HistGradientBoostingRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html)，每项 3 个分位模型、每个 72 轮。面部用 20 棵多输出随机森林估计叶节点分位数。某一项在验证集的误差相对总体中位数至少降低 3% 才用条件估计，否则保留总体范围。
6. 发布时导出分裂阈值、叶节点数值、区间、计数和合成测试向量。用户每次复测改变的是本地经验库中的记录及规则计数。替换统计模型需另行训练和验证，Astra 的权重由提供方管理。

## 从本地照片训练

使用合法可用的本地素材。运行命令的位置为仓库根目录，下面以 Windows PowerShell 和 Python 3.12 x64 为例。训练依赖与日常运行 Photoshop MCP 的依赖分开安装。

```powershell
py -3.12 -m venv LightPaint/training/.venv
$python = 'LightPaint/training/.venv/Scripts/python.exe'
& $python -m pip install -r LightPaint/training/requirements.txt
$private = 'LightPaint/training/private'
New-Item -ItemType Directory -Force -Path $private
Invoke-WebRequest -Uri 'https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx' -OutFile "$private/yunet.onnx"
Get-FileHash -Algorithm SHA256 -LiteralPath "$private/yunet.onnx"
```

本次使用的检测文件 SHA-256 为 `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`。请记录实际版本。数据目录内准备 `images` 和两个 UTF-8 清单。每行一个 JSON 对象，仅列示例。

```json
{"id":"frame0001","source":"cos","file":"images/frame0001.jpg","work":"set021","author":"opaque-group-16","interest":273,"views":null,"singleFrameChecked":true}
```

- `file` 必须位于清单所在目录以内。`id` 全局唯一，同作品沿用同一个 `work` 和 `author`。没有互动量时同来源统一填 1，`views` 可为空。匿名分组标识避免使用账号原文。
- `crop` 可写为左上、右下的四个 0–1 坐标。裁完再按 `quarterTurns` 逆时针转 0–3 个直角。只有确认是一张相关照片才设 `singleFrameChecked`，此时面部不合格仍可留下全图。人工排除结果要在清单中落实。
- 主集用 `main.ndjson`，另留不同作者的 `external.ndjson`。清单顺序影响去重保留项。几何报告中的 `later` 为候选中较后者。本项目保守排除了全部 `conservativeExclusions`，实际使用可先复查。光线变化很小的连拍也可能被判重。下列命令只在私有目录生成新文件。

```powershell
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
& $python LightPaint/training/near_duplicates.py "$private/near.json" "$private/external.ndjson" "$private/main.ndjson"
& $python LightPaint/training/curate.py "$private/near.json" "$private/external.ndjson" "$private/main.ndjson"
& $python LightPaint/training/extract.py "$private/main.clean.ndjson" "$private/yunet.onnx" "$private/observations.ndjson" --jobs 3
& $python LightPaint/training/extract.py "$private/external.clean.ndjson" "$private/yunet.onnx" "$private/check.ndjson" --jobs 3
& $python LightPaint/training/upgrade.py "$private/observations.ndjson" "$private/candidate" --version local.1 --external "$private/check.ndjson"
```

没有外部照片时，只传主清单给前两步，删除外部提取命令和 `--external` 及其参数。全图、面部的训练、验证、测试每份至少需 35 张且有 4 个作者分组。外部验证集需至少 4 位未出现的作者。上述是程序防误用下限，实际稳定性仍需更多样本。全图候选没有在验证集胜过森林时导出会终止。已清理的离线包可使用自己的固定清单与观察文件从拟合步骤开始。公开仓库不含原始参考图，无法从代码独自复现私有训练样本。

## 横评和发布

可选横评使用 Pillow 13.0.0、LightGBM 4.6.0、CPU 版 PyTorch 2.10.0 与 torchvision 0.25.0。[MobileNetV3 Small](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.mobilenet_v3_small.html) 只抽取冻结特征。将匹配的权重放在私有目录。横评的森林参数必须来自 `fit.py`。

```powershell
& $python LightPaint/training/fit.py "$private/observations.ndjson" "$private/forest" --version local.baseline
& $python LightPaint/training/embed.py "$private/main.clean.ndjson" "$private/observations.ndjson" "$private/mobilenet_v3_small-047dcff4.pth" "$private/embeddings.npz"
& $python LightPaint/training/benchmark.py "$private/observations.ndjson" "$private/forest/portrait-model.json" "$private/embeddings.npz" "$private/comparison.json"
```

检查验证与外部结果及分组，确认比基线稳定后再发布。需要保留对照版时先备份。用同次导出的 `portrait-model.json` 替换 `LightPaint/assets` 下的同名文件，把 `portrait-validation.json`、`portrait-vectors.json` 一同放到本目录。重启 AgPicasso 服务。用 `node --test LightPaint/tests/review.test.js` 检查 Python 与 JavaScript 数值一致及复测逻辑，再用同一照片、同一灯位比较蒙版和原尺寸输出。不要发布照片、原始清单、逐张观测、手工反馈或模型调用凭据。
