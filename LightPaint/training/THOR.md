# Thor 1.3.1 · 人像背景的受光参考

当前默认仍为 1.3.1。[可选的 Thor 1.4.0](THOR14.md) 在新的 110 个有效作者组上，五项误差较本版降低 12.80%。新版本还需关注人像背景树木和建筑的退步。

[验证记录](thor-validation.json) · [推理接口](../lib/thor.js) · [数值模型](../assets/thor.json) · [训练样本计数](../assets/thor-support.json) · [上一版与基础材质](SURFACE-EXPERIMENT.md)

在新作者的 217 张 COS 照片中，199 张有可测背景。用这 476 个区域做独立检查，Thor 1.3.1 的五项平均预测误差相对 1.0.0 条件模型降低 **6.15%**。这项指标衡量照片的背景亮度、反差和色彩统计量。实际出片仍需人工检查光向、遮挡、色偏和贴地阴影。

## 如何在 AgPicasso 里检查

1. 载入一张主体和背景都清楚的人像，核对 Apollo 的人物、物体标签。示例是窗边人物、白墙和深色木门。光从窗户射入时，先确认哪段墙真的接收到光。
2. 在「复盘与经验」启用 Yggdrasil 光感参考，生成方案，展开背景与材质参考。区域编号与 Apollo 相同。以当前墙面为例，分别看它与整幅图、人物的明度差，避免正面补光把背景一起提平。
3. 下表的区间表示相似样本中间一半的估计范围。若室内墙面本来就很暗，且被人物遮住，应保留原影。不要把数字直接填进曝光、蒙版面积或画笔流量。材质反射方式由 Loki 另行提示。

| 字段 | 统计含义与局限 |
| --- | --- |
| `relativeLuma` | 该类物体的中位亮度减全图中位亮度，可用于查看人物周围的明暗层次 |
| `highlightSpan` | 物体第 95 百分位亮度减中位亮度，可用于检查高光分布 |
| `shadowSpan` | 物体中位亮度减第 5 百分位亮度，可用于检查暗部跨度 |
| `relativeRB` | 物体与全图的红蓝通道差中位数之差。不能直接换算成色温 |
| `vsPerson` | 物体与人物的中位亮度之差。缺少可靠人物时省略 |

训练使用 0–255 的显示通道值。光源强度、现场曝光和表面反射率无法从这些数值唯一确定。

## 版本选择

| 版本 | 改动 | 验证集平均绝对误差降幅 | 分位损失降幅 | 山体、岩石和栏杆合计误差降幅 |
| --- | --- | ---: | ---: | ---: |
| 1.0.0 | 原有类别和全图条件模型 | 比较基线 | 比较基线 | 比较基线 |
| 1.1.0 | 加入边缘与中心反差、色彩分布、空间变化等 24 项网格特征 | 6.37% | 5.20% | 3.89% |
| 1.2.0 | 按作者做五折交叉预测，控制各类对全图信息的依赖程度 | 6.25% | 5.07% | 4.43% |
| 1.3.0 | 根据交叉预测残差估计随画面变化的区间宽度 | 6.25% | 6.38% | 4.43% |
| **1.3.1** | 保持算法不变，加入新 COS 训练照片 | **6.36%** | **6.47%** | **4.71%** |

1.1.0 至 1.3.0 使用原训练分组。1.3.0 的平均绝对误差改善略小于 1.1.0，但分位损失与三个重点类别的表现更好。候选需同时满足以下条件。

- 作者等权的平均绝对误差至少降低 3%，各项最多退步 1%，配对重抽样的 95% 区间下界大于 0。
- 三类重点背景的合计误差不增加，五项平均分位损失降低至少 1.5%，各区间实际覆盖率为 42% 至 58%。
- 在通过者中，取平均绝对误差与分位损失降幅的均值最高者。1.3.1 沿用 1.3.0 的参数，额外要求两项平均降幅和重点类别合计降幅均不低于 1.3.0。该规则在扩样拟合前确定。旧测试集在早期版本已使用过，新作者集在最终版本确定后才查看。

## 样本与测量

[背景提取](background.py) 使用 [SegFormer-B0 分割](segment.py) 选取类别内部较可靠的像素。同一照片中的同类物体合并测量。训练用的是弱标注，实时 Apollo 的实例边界可能不同。原训练分组中，5,573 张 COS 照片有 12,474 个区域，173 张艺术写真补充 397 个区域。新增的 379 张 COS 训练照片中，358 张另提供 799 个区域。

三者共 13,670 个候选区域。沿用原有 24 类，去掉 30 个灯具和 18 个雕塑区域，**实际拟合 13,622 个区域，覆盖 1,563 个作者分组**。按训练、验证、测试、外部、艺术留出和独立新作者划分检查了 10,032 张照片。作品和作者分组没有跨组，字节摘要及原向和镜像的 64 位差分哈希未发现距离不超过 4 的重复。不能排除同一人使用多个账号或未检测到的裁切图。

- 输入包含 [原模型](surface_candidate.py) 的 10 项特征和 [额外的 24 项统计](thor_grid.py)。按 48 × 48 网格中心读取原图，计算中心与边缘、上下区域的明暗反差、局部纹理和色彩变化。未输入物体区域的亮度、所预测的区域值、人物测量或作者身份。输入与测量均来自同一照片，全图网格可能采到目标物体。
- [训练脚本](thor.py) 用稳健回归拟合整体响应，各物体的参数向共享斜率收缩。把训练作者分为五折，用其余四折估计留出折的亮度分布。每个物体、每项统计各自选择网格预测和类中位数之间的权重。用同批交叉预测残差拟合宽度，最后在所有训练分组重新拟合。类别和全图特征的标准化、残差宽度都不使用验证或测试标签。
- 每个指标先对同一作者的所有区域取平均误差，再给每位作者相同权重。五项降幅取算术平均。分位损失为第 25、50、75 百分位的 pinball loss 均值。按整位作者配对重抽样 2,000 次。覆盖率按区域计算。比较包含回退区域，缺少支持的灯具和雕塑在离线评估中两边都按训练总体分布打分，在应用中则不返回区间。

| 评估集 | 区域 | 有效作者分组 | 比条件版 1.0.0 降低 | 95% 重抽样区间 | 比只用类别降低 | 比固定中位数降低 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 验证 | 2,816 | 323 | 6.36% | 5.32%–7.47% | 19.16% | 22.87% |
| 主测试 | 3,456 | 399 | 6.28% | 5.32%–7.28% | 19.96% | 23.23% |
| 原有外部复核 | 416 | 80 | 7.63% | 5.40%–10.26% | 19.40% | 22.23% |
| 艺术写真留出 | 254 | 81 | 4.96% | 1.63%–8.36% | 15.30% | 24.31% |
| 新作者 COS 盲测 | 476 | 100 | 6.15% | 4.23%–8.05% | 18.64% | 22.22% |

**仍需关注栏杆和小样本。** 主测试 24 类中，23 类的平均误差下降。山体 26 个区域下降 12.69%，岩石 25 个区域下降 14.25%，栏杆 43 个区域上升 1.31%。新作者集含 106 个账号，其中 100 个有可用测量。三类重点背景合计只有 15 个区域，合计降幅为 2.63%，95% 区间从 −4.47% 到 7.60%。其中 3 个岩石区域退步 3.04%。只有一两个区域的类别，百分比对分母极敏感，不能据此排出同类物体的优劣。


## 独立风景复核

额外从 Open Images 选取山体、岩石、栏杆或围栏、桥与楼梯相关照片，每个账号最多一张。1,450 条备选里取到 1,448 张，17 张因尺寸或长宽比排除。对其余 1,431 张分割，排除人物像素超过 0.5% 的 303 张及无稳定区域的 1 张，剩 **1,127 张、3,883 个区域**。图像级来源标签与分割出的物体可能不同，极小或漏检人物仍可能保留。与旧样本按原始字节摘要去重，无法排除跨平台近似转发。

这批照片仅在模型冻结后评估，不用于训练或参数选择。只比较前四项，省略 `vsPerson`。相对 1.0.0 的四项平均误差降低 **8.81%**，按作者配对重抽样 95% 区间为 8.18%–9.53%。山体 359 个区域降低 6.18%，岩石 165 个降低 4.95%，栏杆 149 个降低 5.82%。花朵 4 个区域退步 2.19%。这些数据仅用于观察人像条件模型在其他照片上的变化。应用里纯风景仍按单独的风景流程处理。

### 显卡分割复查

本机使用 NVIDIA GeForce RTX 5060 Ti 8 GB，先保留 1,234 个 CPU 遮罩，从第 1,235 个有效样本起用 DirectML 增补 197 个。ONNX Runtime 1.24.4 实际启用 `DmlExecutionProvider` 与 `CPUExecutionProvider`。抽取 10 张既有照片对照，163,840 个分类像素全部一致，逐图的 8 位置信度平均绝对误差最大为 0.0001221。该小样本无法保证其他显卡、驱动或照片上的逐像素相同。

运行记录显示 DirectML 执行 4,090 次节点计算，包含卷积、矩阵乘法，CPU 仍执行 1,620 次索引与形状等操作。节点调用次数不等于耗时占比。该加速仅用于 SegFormer-B0 分割。已拟合的 1.3.1 权重在此过程中保持不变。

## 应用接口和回退

```js
const Thor = require('./LightPaint/lib/thor')
const Portrait = require('./LightPaint/lib/portrait')
const scene = Portrait.observe(img)?.scene
const ctx = Thor.prepare(img, scene)
const wall = Thor.inspect(ctx, 'wall')
```

`img` 是原始 RGBA 预览，宽和高至少各 48 像素。每张照片只需准备一次网格。调用者 [surfaces.js](../lib/surfaces.js) 先检查 Apollo，要求人物足够可靠且占画面至少 1.8%。无人物风景使用单独的流程。

- 受支持时，`wall` 返回 `basis: "conditional"`、`version`、该类的 `regions` 及五项 `bands`。实际版本以返回值为准。
- 新模型文件、计数表或版本不兼容，或至少五项标准化特征达到三个标准差时，退回 [1.0.0 条件模型](../lib/surface-conditional.js)。该模型继续检查原图是否过平、过于异常。两个条件分支都不满足时，仅提供静态分类区间。超出词表则返回 `null`。
- 主应用的原始图像、像素网格及作者标识不写入模型文件。公开验证记录只保存汇总统计。线上分割模型与离线弱标注的差异、原片已有的布光和创作意图都要在实图复盘中另看。

## 如何复现

推理只依赖随项目提供的数值模型。先用 Node.js 验证部署和回退。测试用人工构造的小图，运行过程不访问网络。

```powershell
node --test LightPaint/tests/thor.test.js LightPaint/tests/surface-conditional.test.js
```

重训需要[旧版数据约定](SURFACE-EXPERIMENT.md)、[Python 依赖](requirements.txt)和本地原图。五套数据均按名称提供同序的 `<名称>.ndjson`、`<名称>-obs.ndjson`、`<名称>-surfaces.ndjson`。前三套为 `clean12-base`、`art-clean`、`clean12-external`，后两套为 `odin13-train` 和 `odin13-blind`。图像目录相对清单，裁切和旋转遵循 [segment.py](segment.py)。训练脚本会复建并核对旧版条件权重。缺少相同的私有照片时，不能从汇总 JSON 还原数据。运行命令的位置为仓库根目录，以下以 PowerShell 为例。

```powershell
$root = Join-Path $env:LOCALAPPDATA 'OysterLightLab\Research\portrait-v1'
$run = Join-Path $root ('thor-next\' + [guid]::NewGuid())
$v130 = Join-Path $run 'initial'
$v131 = Join-Path $run 'expanded'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
python -X utf8 LightPaint/training/thor_grid.py $root
python -X utf8 LightPaint/training/thor.py fit $root $v130
python -X utf8 LightPaint/training/thor_update.py lock $root $v131 --source $v130
python -X utf8 LightPaint/training/thor_update.py test $root $v131
python -X utf8 LightPaint/training/thor_verify.py support $root $v131
python -X utf8 LightPaint/training/thor_verify.py verify $root $v131
```

`fit` 和 `lock` 使用新输出目录，版本和参数分别写入该目录，不会替换应用权重。`lock` 只接受已选定的 1.3.0 配方。`test` 对锁定版本评估主测试、原有外部、写真留出和新作者盲测。`support` 导出各物体拟合数量及数值文件摘要。`verify` 要求本次候选与应用安装的权重和计数表逐字节一致。发布时应在单独工作副本核验，不直接覆盖现用版。

本轮独立复训产生的两个部署文件逐字节相同。10,032 张照片的 Python 和 Node 网格特征完全一致。21,014 个支持区域中有 20,848 个启用新模型，其他区域退回旧版。15 个分位值的最大绝对偏差低于 9 × 10⁻¹⁴。

如需额外的无人物风景复核，准备 [SegFormer-B0](segment.py) 所要求的模型文件 `$root\segformer-b0\model.onnx` 和 ONNX Runtime。下列命令会下载公开元数据及额外照片，仅用于独立评估。已完成的照片会保留，来源记录存在私有缓存中的 `attribution.ndjson`。

```powershell
$cache = Join-Path $root 'thor-next'
python -X utf8 LightPaint/training/thor_open.py index $cache
node LightPaint/training/thor_fetch.js $cache
python -X utf8 LightPaint/training/thor_audit.py $root
python -X utf8 LightPaint/training/thor.py external $root $v131
```

[Open Images V7](https://storage.googleapis.com/openimages/web/download_v7.html) 提供图像级人工标注和授权元数据，[CVDF](https://github.com/cvdfoundation/open-images-dataset) 提供对应验证和测试子集的照片。通过公开元数据选择标记为 [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) 的记录。项目仓库不分发这些照片。任何再次发布图片的行为都应先核对原作者页面、署名和许可范围。

如使用 Windows 显卡，先在独立的 Python 环境准备 `onnxruntime-directml==1.24.4`。本机已有独立依赖目录。以下命令可从现有遮罩继续处理，并对照 10 张 CPU 结果。无待处理照片时第一行推理命令只会读取缓存，第二行仍会运行显卡复核。

```powershell
$env:PYTHONPATH = "$root\gpu-1223\m-ort-dml;$env:PYTHONPATH"
python -X utf8 LightPaint/training/thor_audit.py $root --backend dml
python -X utf8 LightPaint/training/thor_audit.py $root --verify-dml
```

其他机器可略过本地路径设置，使用已装好 DirectML 的环境。程序使用单个顺序推理会话，关闭内存模式优化，检查首选执行器。复核会读取实际节点运行记录，检查 DirectML 是否参与、像素标签差异是否超过 0.1% 或单张置信度平均差是否超过 0.5 级。复核不会替换原有遮罩，也不会更改训练结果。
