# Loki 1.6.0 至 1.8.0 的室内材质换光实验

**应用继续使用 1.2.0。** 1.7.0 在八栋训练楼的交叉验证中，五项平均绝对误差相对原算法降了 13.44%。在另一批真实房间中，高光跨度更接近实拍，中间亮度却偏离了实拍。新权重留在本地研究目录，现有项目的 `Loki.inspect`、画笔参数和回退规则不变。

本记录的对象是给定单张照片、一个可信材质区域，估计同机位换光后的明暗统计。数据只涉及公开的室内或物体实拍。下述分数不能说明成片审美、任意灯位的物理照度或人脸受光品质。完整数值在 [本轮汇总](loki-fresh.json)，运行接口和最初的基线见 [Loki 1.2.0](LOKI.md)。

## 改了什么

之前的代码将同一机位所有相同材质的像素合在一起统计。两个相距很远的木柜或两块朝向不同的墙可能因此获得相同的训练目标，Apollo 却会送来单独的物体区域。此次先把 MIT 原始材质掩膜拆成连通区域，每个区域独立测量。

- 沿用 [MIT Multi-Illumination Dataset](https://projects.csail.mit.edu/illumination/) 的原始八栋训练楼。每个机位 25 张不同光向的实拍，5 张分别作为单张输入，其余 20 张用于测量固定目标。保留 [原始五项定义](LOKI.md#怎样衡量效果)。没有再打开原来三栋验证楼或 Everett 测试楼的照片。
- 固定 375 × 250 测量网格。去除标定球及材质边界，按八连通拆分，保留至少 120 像素且面积不到画面 80% 的区域。输入全图亮度 P50 须在 15 至 250 之间，P95 − P05 至少为 25。822 个机位中 806 个有合格观测，得到 11,676 个区域和 58,237 个有效单图与区域组合。相同机位的灯位和区域有相关性。
- 1.6.0 在 1.2.0 的 38 个数值上加入 8 个场景项、12 个范围和几何项，共 58 项。1.7.0 再加入 30 个邻域项，共 88 项。分别从原片的区域外框、两倍边长的外框和内部锚点附近抽取 16 × 16 个像素，估计明暗、色差、相邻变化和近白像素比例。训练目标和其他灯位的图像没有进入这些输入。
- 两版都用两层 SiLU 隐藏层、三种固定随机种子、每批 2,048 例、48 轮 AdamW。按每栋输入数、同一机位同材质区域数和每区有效输入数的平方根倒数加权。三个分位数为 P25、P50、P75，训练时对中央分位数加倍计权，用非负间距保证上下顺序。输出保留原单位和范围。
- 每次留出一整栋建筑，在其余七栋上分别重训原版算法和候选。原版沿用整类材质的训练样本，两种算法都在留出的单个连通区域上评分。比较同时包含训练单位、特征和拟合方法的变化，不能将全部增益归于某一种网络。

## 训练内选型

[预先固定的方案](loki-fresh-plan.json)规定，先等权汇总八栋的误差，再取各指标相对误差降幅的算术平均。每个候选按同一个比例混合三组分位数和五个输出。额外核对单项退步、逐楼和逐材质稳定性、分位数损失、区间覆盖及按建筑重新抽样的配对区间。下表为开发阶段，不能当成独立测试。

| 候选 | 神经网络占比 | 五项平均误差降幅 | 分位数损失平均降幅 | 有改善的材质 | 结论 |
| --- | ---: | ---: | ---: | ---: | --- |
| 1.6.0 | 65% | 11.06% | 11.20% | 18 / 19 | 通过训练内门槛 |
| 1.6.0 | 100% | 11.84% | 11.86% | 18 / 19 | 通过训练内门槛 |
| 1.7.0 | 65% | 13.44% | 13.54% | 19 / 19 | 锁定外测 |
| 1.7.0 | 100% | 14.37% | 14.25% | 18 / 19 | 换光范围区间校准未过 |

锁定版在八栋各自的平均降幅为 11.48% 至 14.61%。按建筑重复抽样 2,000 次，平均降幅的 95% 区间为 12.77% 至 13.97%。只有八个建筑分组，该区间仅说明这批训练楼内的变动。

| 测量项 | 重拟合 1.2.0 MAE | 1.7.0 混合 MAE | 降幅 | P25 至 P75 实际覆盖率 |
| --- | ---: | ---: | ---: | ---: |
| `directionRange` 换光幅度 | 17.57 | 16.47 | 6.27% | 43.89% |
| `directionRangeTail` 局部较大变化 | 21.85 | 20.35 | 6.83% | 43.30% |
| `highlightSpan` 高光跨度 | 12.14 | 10.41 | 14.32% | 49.25% |
| `temporaryBrightPercent` 短暂亮斑占比 | 17.53 | 12.47 | 28.88% | 44.82% |
| `medianLuma` 中位亮度 | 19.66 | 17.52 | 10.88% | 49.80% |

短暂亮斑的误差单位为百分点，其余是 8 位显示灰度差。两版 16 折共 58,752 步。选定后再用全部有效输入拟合 4,176 步。设备是 NVIDIA GeForce RTX 5060 Ti，PyTorch 2.10.0+cu128，CUDA 12.8。最终网络导出为 371,745 字节，抽查 512 行的最大导出数值差为 0.000019 以内。PyTorch 峰值预留 112 MiB，不含驱动及其他库。

### 哪些改动带来了提升

选型后补做了 16 次对照训练。每次仍然留出一整栋楼。下表各行都相对该行的对照计算，降幅不能直接相加。对照只用于解释结果，不参与选型。

| 对照和改动 | 五项平均误差降幅 | 高光跨度误差降幅 |
| --- | ---: | ---: |
| 保留原树模型和 38 项输入，把同一材质的整张掩膜拆成独立区域 | 6.22% | 6.64% |
| 在拆分区域的树模型上补全 88 项输入 | 5.77% | 3.54% |
| 用已锁定的混合网络替换 88 项输入的树模型 | 2.01% | 4.85% |

分开训练同材质的不同表面，再利用邻域信息，已经能解释大部分改善。最后一步虽然平均误差更低，短暂亮斑占比的误差却上升了 4.54%。这一步同时改变了拟合方式、样本权重和原版预测占比，不能单独归因于网络结构。

## 外部房间核查

采用 David Serrano-Lozano、Anand Bhattad、Luis Herranz、Jean-François Lalonde、Javier Vazquez-Corral 的 [SyncLight 真实场景](https://huggingface.co/datasets/davidserra9/synclight)，按[原作者的数据说明](https://github.com/CVC-Color/synclight/blob/main/dataset/README.md)使用 CC BY 4.0 数据。只用公开训练部分。排除解码试验的 scene35，其余 34 组均取第一机位。共解码 76 张实拍。先看不含模型输出的预览，按相同地点合并，并在预测前固定了 [69 处人工标注](loki-fresh-rooms.json)。这些标签是根据外观判断的材质，不能代替物理测量。

- RAW 采用相机白平衡，关闭自动提亮，固定亮度系数与伽马，统一缩到 400 × 300。预览的亮度调整只供确定标注位置。用各个灯位依次做输入，同一机位其他灯下的同一个表面分别做对照。
- 每组只有 2 至 4 个灯位，能检查单次换光的高光跨度和中位亮度，无法验证另外三项依赖大量光向的统计。先在机位内部平均，再在地点内平均，最后等权汇总各个地点。
- 22 个地点中有 21 个存在合格输入，覆盖 31 组拍摄、64 个区域、9 种材质、118 个输入和 151 对实测换光。墙面和织物占 42 区，稀少类别仍有较大不确定性。人工标注绕过了实际的 Apollo 识别误差。

| 实测项目 | 1.2.0 MAE | 1.7.0 混合 MAE | 降幅 |
| --- | ---: | ---: | ---: |
| 高光跨度 | 13.93 | 11.01 | 20.97% |
| 中位亮度 | 34.00 | 38.78 | −14.07% |

两项平均降幅 3.45%，其中只有 11 / 21 个地点改善。事先要求单项最多退步 1%，改善地点至少占 60%。中位亮度和地点占比同时未达到要求。即使纯训练数据好看，也不把这组权重换进正式应用。

## 仅改变高光跨度的 1.8.0

这版保留 1.2.0 的四个其他输出。高光跨度复用已冻结的 1.7.0 网络及 65% 混合比例，没有重新拟合或从外部图像校准。原训练楼及 SyncLight 已用于提出此假设。后续验证根据 [单项方案](loki-highlight-plan.json) 在此前未评分的实拍上进行。脚本在所有输入逐值断言其他四项没有变化。

### 掩膜边缘稳定性

在八栋训练楼的每个机位只用第一张预先确定的输入，在同一张 375 × 250 图上给材质区域做上下左右各一像素的平移，以及 3 × 3 腐蚀和膨胀。移出画面的像素不会绕到另一端。重算区域亮度、几何与邻域，材质和原图不变。记录相对原来掩膜的高光跨度估计偏移。

- 原始区域 11,652 个，六种操作中有 1,380 个变体不再满足面积限制，最终比较了 68,532 个变体。
- 平均偏移由 1.70 变为 1.65，P95 偏移由 7.06 变为 6.04，偏移超过 8 的比例由 4.14% 变为 3.24%。偏移中位数从 0.27 增至 0.71。腐蚀时平均偏移从 2.09 增至 2.15，纸张、玻璃、织物、纸板和橡胶的平均偏移也有增加。
- 候选见过这些训练楼。上述数字只描述换一个边界时估计值会移动多少，无法证明哪个结果更接近真实受光。

### 外部实拍

**OpenIllumination 单物体压力测试。** 采用 Isabella Liu 等人发布的 [OpenIllumination 实拍数据](https://huggingface.co/datasets/OpenIllumination/OpenIllumination/blob/main/README.md)（CC BY 4.0）和 [官方材料表](https://oppo-us-research.github.io/OpenIllumination/data_olat.json)。预先选 13 个有材质标签的物体，机位 A4 和 C1，每个机位 50 个互不重复灯位。用原始物体掩膜外接框各边扩 5%，裁切后按统一尺寸测量。每个物体每个机位分两组，每组五张输入和二十张监督照片。只让有效曝光的输入参与，按物体等权。为核查域外误差，刻意绕过了日常室内判断。此处与 1.7.0 共用一次实测，单独列出高光项，避免重复计入。

本轮网络中断，已取得 1,211 张照片和 24 份掩膜，合计 1,235 / 1,326 件。16 号物体缺 1 件，19 号缺 62 件，20 号缺 28 件。获取统计在 `objectAcquisition`。已有 10 件完整物体的实测记录，未计算预测得分。全量校验前不做该项评分，也不启动实际 Apollo 回放。

**Middlebury 固定机位换光。** 采用 [Middlebury Stereo](https://vision.middlebury.edu/stereo/data/) 明确允许使用的公开照片。原作者要求引用 D. Scharstein、C. Pal 的 *Learning Conditional Random Fields for Stereo*（CVPR 2007）及 D. Scharstein 等的 *High-resolution Stereo Datasets with Subpixel-accurate Ground Truth*（GCPR 2014）。这里仅用固定机位下不同照明的实拍，不用深度或视差真值。

- [2005](https://vision.middlebury.edu/stereo/data/scenes2005/) 及 [2006](https://vision.middlebury.edu/stereo/data/scenes2006/) 采用 view1 的三个照明设置，曝光档位分别为官方默认的 Exp1 和 Exp2。排除仅做文件结构核查的 Aloe。相同曝光档位可能对应不同快门时间，测到的变化包括相机响应。
- [2014](https://vision.middlebury.edu/stereo/data/scenes2014/) 仅取公开场景的右视图 im1 和 im1L。[2021](https://vision.middlebury.edu/stereo/data/scenes2021/) 每个布景仅取第一组左视图，选择所有照明共用、最接近 e2 的档位，同距离优先较低档。闪光、环境灯和常亮灯都保留。
- 预览用于标注，固定 400 × 300 网格。先在同一表面对其他灯位的 P95 − P50 取中位数，再比较当前输入的预测误差。按机位和场景组依次等权，Cloth1 到 Cloth4 等共享布景的场景只作为一组。重抽样单位也是场景组。这仍是少灯位迁移诊断。

[完整标注](loki-highlight-regions.json)覆盖 63 组拍摄、187 张不同照明照片、180 处区域、13 类材质。462 次有效输入合并为 52 个布景组。高光跨度 MAE 从 10.7144 降至 10.0979，降幅 5.75%。按布景配对重抽样 4,000 次，95% 区间为 1.25% 至 9.78%。33 / 52 组改善，分位数损失降 7.86%。四个其他输出逐值一致。

| 采集年份 | 布景组数 | 高光误差降幅 |
| --- | ---: | ---: |
| 2005 与 2006 | 19 | 6.67% |
| 2014 | 22 | 0.36% |
| 2021 | 11 | 14.85% |

通过了此数据集的八项门槛，结果并不适用于每一种材质。至少出现于五组布景的材质中，涂漆面降 16.52%、纸板降 15.65%、木材降 11.24%、纸张降 5.56%、织物降 1.08%、塑料降 0.85%。玻璃仅见于两组，误差反升 52.02%，金属仅见于一组，误差反升 39.33%。这两类样本太少，不能据此确认新的高光估计对反光材质有效。也不能将同一布景的更多机位当成独立重复。

## 复现

在仓库根目录使用 PowerShell，准备 Node.js、Python 3.12 和支持 CUDA 的设备。将 MIT JPEG mip2 的 `train.zip` 放在 `$mit` 下，无需下载旧测试集。以下命令使用新目录，不会修改当前安装的权重。之前已按 [1.2.0](LOKI.md) 准备过 `train.ndjson` 的用户，可复用该文件并跳过第一步提取。

```powershell
$mit = 'D:\datasets\MIT'
$run = Join-Path $env:LOCALAPPDATA ("OysterLightLab\Research\Loki-" + [guid]::NewGuid())
$sets = Join-Path $run 'sets'
$work = Join-Path $run 'connected'
py -3.12 -m venv "$run\python"
$python = Join-Path $run 'python\Scripts\python.exe'
& $python -m pip install -r LightPaint/training/requirements.txt Pillow==13.0.0 rawpy==0.28.0
& $python -m pip install torch==2.10.0+cu128 --index-url https://download.pytorch.org/whl/cu128
& $python -B -X utf8 LightPaint/training/loki_fresh_checks.py -v
& $python -B -X utf8 LightPaint/training/loki_samples.py $mit $sets --jobs 1 --train-only
& $python -B -X utf8 LightPaint/training/loki_scene.py $mit $sets "$run\q14.json" --train-only
& $python -B -X utf8 LightPaint/training/loki_fresh_samples.py $mit $sets "$run\q14.json" $work
& $python -B -X utf8 LightPaint/training/loki_fresh_fit.py trees $work --sets $sets
& $python -B -X utf8 LightPaint/training/loki_fresh_fit.py nets $work
& $python -B -X utf8 LightPaint/training/loki_fresh_fit.py select $work
```

`--train-only` 通过已固定的 [机位指纹](loki-train-keys.json) 只选择原八栋训练数据。独立提取与原训练文件逐字节相同。树对照使用 CPU，两个网络候选要求 CUDA。显存余量不足时可重新运行 `nets`，自动跳过完整折。不要编辑本地登记文件和选型记录。核对 `selection.json` 的 `chosen` 应为 1.7.0、混合比例 0.65。若有差异，请检查数据版本、环境和阈值。没有获选版本时停止外测。

```powershell
& $python -B -X utf8 LightPaint/training/loki_fresh_fit.py refit $work
& $python -B -X utf8 LightPaint/training/loki_fresh_controls.py $work
& $python -B -X utf8 LightPaint/training/loki_highlight_sensitivity.py $mit $sets $work
& $python -B -X utf8 LightPaint/training/loki_fresh_data.py rooms $work
& $python -B -X utf8 LightPaint/training/loki_fresh_external.py rooms $work
& $python -B -X utf8 LightPaint/training/loki_fresh_data.py objects $work
& $python -B -X utf8 LightPaint/training/loki_fresh_external.py prepare $work
& $python -B -X utf8 LightPaint/training/loki_fresh_external.py objects $work
& $python -B -X utf8 LightPaint/training/loki_highlight_data.py $work
& $python -B -X utf8 LightPaint/training/loki_highlight.py score $work
& $python -B -X utf8 LightPaint/training/loki_fresh_report.py $work "$work\audit.json" --objects --middlebury
```

公开来源的下载脚本可重新运行以恢复未完成的文件。`prepare` 只缓存照片完整的物体在不同灯位下的实测值，恢复下载后可再次执行。`objects` 只在全部文件齐备并通过校验后评分一次。JPEG、PNG、压缩包、模型和分区记录都要通过完整性检查。全部原片、预览图、逐样本记录、候选权重只放在本地研究目录。独立报告只保留数值汇总和验证指纹。代码不会自动覆盖已封存的评分或把研究版本装进应用。可在同一目录上去掉报告命令的 `--objects --middlebury`，只重建训练与房间阶段的汇总。
