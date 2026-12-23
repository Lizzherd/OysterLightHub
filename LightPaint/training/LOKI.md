# Loki 1.2.0 · 在不同灯位下估计室内材质的明暗变化

Loki 是 Yggdrasil 的材质分支。给定一张原片和一块可信的室内材质区域，它会估计同一机位换光后的五项统计量。新版保留 19 类材质，使用原片的全局亮度和局部明暗来细化判断。训练只更新了 [Loki 的数值权重](../assets/loki.json)，没有调整 Astra、Apollo 或其他分支的权重。

## 在项目里怎么用

1. 对原片运行 Apollo，用其区域编号、归属关系、材质和亮度做判断。对同一张原片运行 `Portrait.observe(img)`。编辑后再观察同一块区域会把已画的光带入下一次预测。
2. 调用 [`Surfaces.guidance(img, annotations, scope)`](../lib/surfaces.js)。室内要有窗帘、家具或天花板等证据，还要有另一种墙面、地面或天花板的证据，各占画面至少 1%。出现明确室外线索时回退。只考虑可信的场景区域及其表面，区域与所属物体各占画面不足 80%，材质只有一种，且已人工校正或置信度至少 0.65。
3. 读取 `materials[]` 的 `id`、`material`、`basis`、`version`、`directions` 和 `bands`。只有返回 `1.2.0` 与 `20` 才采用本次估计。人物、服饰、室外图、整幅材质特写等不满足室内场景要求的区域，可能返回旧版 `1.0.0` 与 `25`，也可能因缺少可靠标注省略该条目。每张图最多输出五种不同材质。
4. 先看原图中的光源、法线、遮挡和反射面，再读每项的 P25、P50、P75。区间较宽时先保守试画、复查。比如玻璃的亮部跨度较大，要先核对玻璃朝向及能反射到的光源。不能把某个统计值直接转成画笔流量、蒙版比例、物理反射率、精确曝光或指定方向的补光量。

底层 [`Loki.inspect(scene, key, luma)`](../lib/loki.js) 只负责数值估计，调用者仍需检查场景与物体归属。`scene` 是 `Portrait.observe(img)?.scene` 的 14 项原始向量，实际特征只取前六项。`key` 用 `metal` 等内部材质名。`luma` 是 Apollo 区域的 P10、P50、P90 三项亮度。已知类别在权重缺失、输入异常、全图 P95 − P05 小于 25、P50 不在 15 至 250 之间时，返回 `basis="class"` 和旧版区间。有效估计返回 `basis="conditional"`。未知类别返回 `null`，调用方不应猜测材质。

## 怎样衡量效果

用 [MIT Multi-Illumination Dataset](https://projects.csail.mit.edu/illumination/) 的固定机位实拍，采用 JPEG mip2 和原始索引材质图。数据作者为 Lukas Murmann、Michael Gharbi、Miika Aittala、Fredo Durand，ICCV 2019，数据按 CC BY 发布。每个机位的 25 张照片按固定散列顺序抽出 5 张作为输入，逐张独立预测。另 20 个光位只做监督，同一机位共享目标。输入不会读到目标光位的像素。所有分区共 1,015 个机位、25,375 张互不重复的照片。5 个输入共享一份目标，不能按 5 个独立场景解释。

| 分区 | 建筑 | 机位 | 材质区域 | 单图与区域组合 | 启用条件估计 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 拟合 | 8 | 822 | 4,576 | 22,880 | 22,097 |
| 选版 | 3 | 163 | 902 | 4,510 | 4,315 |
| 锁定后测试 | 1 | 30 | 182 | 910 | 843 |

图像解码为 375 × 250。每张图按 48 × 48 网格取全局 P05、P25、P50、P75、P95、P99。区域亮度用 OpenCV 灰度的 P10、P50、P90，另加亮度差、跨度与材质类别。训练使用原始标注，同机位同类像素合并，剔除标定球一带、材质边界和过小区域。每个目标区域最多均匀取 1,024 个位置。以下亮度均为显示空间的灰度值，单位不是勒克斯。相对亮度按每个光位分别减去全图抽样中位数。

| 输出 | 监督目标的定义 | 1.0.0 测试 MAE | 1.2.0 测试 MAE | 降幅 |
| --- | --- | ---: | ---: | ---: |
| `directionRange` | 每个位置跨灯位的相对亮度 P90 − P10，再取区域中位数 | 20.74 | 17.92 | 13.62% |
| `directionRangeTail` | 上述位置跨度的 P90，关注变化大的局部 | 25.59 | 22.40 | 12.46% |
| `highlightSpan` | 每个光位的区域亮度 P95 − P50，再取灯位中位数 | 21.36 | 16.52 | 22.69% |
| `temporaryBrightPercent` | 只在 1 至 4 个光位上出现强亮的像素比例，单位为百分点 | 18.08 | 16.89 | 6.62% |
| `medianLuma` | 每个光位的区域亮度中位数，再取灯位中位数 | 32.54 | 20.46 | 37.13% |

强亮要求该点相对亮度超过自身跨灯位中位数 36 以上，同时灰度比当前区域中位数高出 32 以上，两个比较都用严格大于。一个像素偶尔变亮可能来自镜面反射、阴影移开或其他原因。此值不能定位高光。

## 版本与选版依据

每项 MAE 使用预测 P50，先在每栋内平均各材质区域的五次误差，再对建筑等权平均。表内总降幅是五个指标各自的相对降幅再等权平均，正值代表误差下降。超出 19 类的标注保留在离线评估分母内，各版统一采用旧版训练集的通用统计。线上不输出这些未知类别。

| 版本 | 方法 | 选版集相对 1.0.0 | 选版集相对 1.0.1 | Everett 测试相对 1.0.0 |
| --- | --- | ---: | ---: | ---: |
| 1.0.0 | [原 25 光位静态统计](../assets/surface-model.json) | 基准 | — | 基准 |
| 1.0.1 | 将同类静态统计重新拟合到 20 个目标光位 | +2.52% | 基准 | −1.40% |
| 1.1.0 | Huber 稳健线性估计，按类别收缩残差分位数 | +25.13% | +22.80% | 未打开此候选测试 |
| 1.2.0 | 每项三组分位数提升树，各 64 棵，每棵最多 9 个叶子 | **+28.53%** | **+26.32%** | **+18.50%** |

门槛在验证集应用。相对两个静态对照，平均降幅都要至少 3%，分位损失均不可上升。同时对 1.0.0 的每个目标均不得退步，三栋建筑都要改善。两版候选均过关，按预定规则选平均改进最大的 1.2.0。Joy、Marlborough、West 的降幅分别为 27.45%、30.44%、27.11%。保存选版文件和各候选摘要后，只对锁定版本与两项静态对照打开 Everett。

测试相对 1.0.1 的 MAE 降幅为 19.75%。相对 1.0.0 的分位损失平均降低 18.30%，五项 P25 至 P75 的实际覆盖率为 43.85%、44.73%、50.00%、46.37%、49.01%。在 Everett 内按机位做 2,000 次有放回重抽，平均降幅的 2.5% 和 97.5% 分位为 14.79% 和 22.06%。此范围只描述这栋楼内的抽样波动。

材质之间差异明显。验证集叶片 9 个区域退步 20.06%。测试集有 17 个支持类型，11 个改善，另有陶瓷 3 个区域、透明塑料 11 个、皮革 4 个、大理石 2 个、海绵 2 个、编织 1 个出现退步。单个区域或对照误差接近零会放大相对百分比。详细结果见 [逐材质与分区报告](loki-validation.json)。这些结果不能推出人物、户外、其他建筑或最终绘光审美的改善。

## Apollo 真实区域与独立材质压力测试

**真实输入回放**在同一批 Everett 照片上验证程序路径。Apollo 在 375 × 250 输入上独立识别，随后依次调用 `Apollo/bridge`、`Portrait.observe`、`Surfaces.guidance`，核对每个条目的版本、光位数和区间。只在最后评分时使用 MIT 标注。评分至少要有 120 个有效内部像素，且覆盖返回区域的一半以上。以同一片区域在其他 20 个灯位下的实测为目标，先在机位内平均，再等权平均机位。它检验了标注不完美时的实际表现，复用了同一栋测试楼，不能多算一个独立测试集。

- 150 张原片都有材质条目，94 张实际启用新版。656 个返回区域中有 266 个进入新版。
- 563 个区域可以评分，其中 361 个的预测类别与占有效像素至少一半的主材质一致。全部 563 个区域相对旧版平均 MAE 下降 **10.80%**，包含回退结果和类别不一致的结果。
- 其中 228 个实际使用新版的可测区域分布在 26 个机位，平均下降 **26.09%**。这组由现场规则筛选，不能拿此数字代替全量结果。逐项结果见 [Apollo 集成核查](loki-apollo.json)。

**域外特写**来自 [University of Bonn BTF Database](https://cg.cs.uni-bonn.de/data/btfdbb-btf-database-bonn-and-measurement-lab)。材料仅按该库研究用途条款用于压力测试，未用于拟合、校准或选版，仓库不含实拍数据。每块样片有 81 个视角，每个视角有 81 个光位。每个视角取不重叠的三组 5 + 20 个光位，余下 6 个不用。原始 JPEG 中有 3 张解码异常，剔除它们所在的整组，剩 726 组，共 18,150 张照片、3,630 次单图输入。物理样片只有三块。

| 材质 | 输入数 | 直接启用条件估计 | 相对 1.0.0 的降幅 |
| --- | ---: | ---: | ---: |
| 灯芯绒 CORDUROY | 1,215 | 1,204 | −6.69% |
| 地砖 FLOORTILE | 1,205 | 1,205 | −13.60% |
| 粉色砖 PINKTILE | 1,210 | 0 | 0.00% |

此处特意绕过室内判断，给模型喂整幅材质特写。前两组出现退步，粉色砖全部因画面对比度或明度条件回退。这支持保留室内场景限制。逐项结果和压缩包校验值见 [Bonn 压力报告](loki-bonn.json)。

## CUDA 后续试验

部署仍使用 **1.2.0**。后续版本只在独立研究目录保存权重。CUDA 设备实测为 GeForce RTX 5060 Ti，PyTorch 2.10.0+cu128。以下训练都未使用 Everett。1.3.0 和 1.4.0 在相同的 22,097 条有效输入上以 AdamW 训练，每批 1,024 条，三组随机种子各 80 轮，每版 5,280 步。网络为两层 SiLU 隐藏层，五项都用中位数和两个正间距生成有序分位数。每个种子分别训练，预测时等权平均。训练过程中 PyTorch 峰值预留 90 MiB，驱动和其他库另占显存。

| 版本 | 相对 1.0.0 的验证降幅 | 相对 1.2.0 的验证降幅 | 保留为研究版本的原因 |
| --- | ---: | ---: | --- |
| [1.3.0](loki-gpu.json) | 29.33% | 0.91% | 原 38 项输入，短暂亮斑和中位亮度退步，Marlborough 退步 0.57% |
| [1.4.0](loki-gpu-scene.json) | 29.98% | 1.57% | 从 4,925 张输入补入 8 项空间明暗和色差，全楼平均变好，短暂亮斑与中位亮度仍退步 0.89% 和 1.86% |

**1.5.0** 按[预先锁定的指标和门槛](loki-hybrid-plan.json)只用八栋训练楼逐栋留一，每折分别在其余七栋重训 1.2.0 对照和小型神经网络。原三栋验证楼和 Everett 均未打开。对 4,110 张原始输入提取全场景特征。汇总 22,097 条真正可启用条件估计的单图与材质组合，回退样本在此试验中剔除。两组种子各 48 轮，八折合计 14,784 次 CUDA 优化。仅保留换光幅度和尾部两个中位数，按同一比例混合，将基准的上下分位数平移并检查上下界和顺序。另三项直接复制。

- 神经网络占 50%、75%、100% 时，两项平均改善分别为 1.00%、0.28%、−1.20%，都未达到 3%。没有候选获得下一轮验证资格。
- 50% 配比下，七栋改善，两项实际区间覆盖率为 47.62% 和 47.66%，所有区间有序，其余三项逐值相同。19 类只有 12 类改善。油毡地板和编织材质分别退步 5.80% 与 3.46%，越过单类允许退步 3% 的上限。
- 完整训练区另拟合一份只供独立测速的网络，额外占 82,691 字节。Node 合成输入 380 组与 Python 最大差为 2.85 × 10⁻¹⁴ 以内。600 个五区域批次里，基准推理中位耗时 0.209 ms，混合推理中位 0.293 ms、P95 为 0.379 ms。计时只含数值推理，不含照片解码、Apollo 或 Photoshop。见[交叉验证与耗时报告](loki-hybrid.json)。

## 连通区域与新场景

[1.6.0 至 1.8.0 的独立实验记录](LOKI-FRESH.md)补充了拆分材质区域、掩膜边缘扰动及真实房间换光验证。1.7.0 在训练楼的五项平均误差降了 13.44%，但实拍新房间的中位亮度误差增加 14.07%。因此应用仍沿用 1.2.0。

[1.9.0 至 1.11.0 的高光实验](LOKI-MATERIALS.md)说明如何判断修正是否可靠，以及如何用 90 件实物的 9,000 张换光实拍核对材质变化。1.11.0 在训练楼对高光跨度的平均误差降 16.07%，独立实拍中普通塑料的误差却升 13.44%。该版本未采用。

## 复现

在仓库根目录使用 PowerShell。准备 Python 3.12 及 Node.js，按 [training 的依赖表](requirements.txt) 安装环境，另装 Pillow 13.0.0。以下示例在仓库外创建新输出目录。训练不会自动替换运行中的权重。`$mit` 放 MIT 的 JPEG mip2 训练包与测试包，文件名为 `train.zip` 和 `test.zip`。不要解压后重排内部路径。每次复现实验使用一个空输出目录。

```powershell
$run = Join-Path $env:LOCALAPPDATA ("OysterLightLab\Research\Loki-" + [guid]::NewGuid())
$mit = 'D:\datasets\MIT'
$sets = Join-Path $run 'sets'
py -3.12 -m venv "$run\python"
$python = Join-Path $run 'python\Scripts\python.exe'
& $python -m pip install -r LightPaint/training/requirements.txt Pillow==13.0.0
& $python -B -X utf8 LightPaint/training/loki_checks.py -v
node --test LightPaint/tests/loki.test.js LightPaint/tests/surface-conditional.test.js
& $python -B -X utf8 LightPaint/training/loki_samples.py $mit $sets --jobs 2
& $python -B -X utf8 LightPaint/training/loki.py select $sets $run
```

先核对 `loki-selection.json`，其中 `selected` 应为 `1.2.0`，检查项均通过。以下命令只用于重现已锁定的原版报告。新的研究候选禁止借此反复使用 Everett 选版。数据或权重有变时，`test` 和 `verify` 会检查选择文件、候选及分区摘要。

```powershell
& $python -B -X utf8 LightPaint/training/loki_samples.py $mit $sets --test --jobs 2
& $python -B -X utf8 LightPaint/training/loki.py test $sets $run
& $python -B -X utf8 LightPaint/training/loki.py verify $sets $run
```

本机从归档完整重复提取和拟合两遍，三份候选和选择文件的 SHA-256 一致。树导出相对 scikit-learn 最大差小于 10⁻⁸。JavaScript 与 Python 核查 28,300 条组合，27,255 条条件估计、110 条类别回退、935 条无支持标签，启用判断一致，数值最大差为 0。数值对齐核查用前六项真实场景特征并填充未使用项。上文的 Apollo 回放额外检查了实际完整场景向量。

复现实拍核查时，在 `$bonn` 下放 Bonn 的 `UBO_CORDUROY256.zip`（也接受 `CORDUROY.zip`）、`FLOORTILE.zip`、`PINKTILE.zip`。先安装 [Apollo](../../Apollo/Install.cmd) 的本地模型。历史回放使用 CPU 和 Aethon 1.0.0，可在独立的 PowerShell 窗口先设置 `$env:OYSTER_APOLLO_DEVICE = 'cpu'` 与 `$env:OYSTER_AETHON_VERSION = '1.0.0'` 重现。当前程序默认自动选择已安装的后端和最新服饰融合模型。切换模型或加速后端时使用不同的缓存目录。缓存只保存区域描述和测量值。

```powershell
$bonn = 'D:\datasets\Bonn'
& $python -B -X utf8 LightPaint/training/loki_bonn.py $bonn $run
& $python -B -X utf8 LightPaint/training/loki_apollo.py cache $mit $sets "$run\apollo" $run
& $python -B -X utf8 LightPaint/training/loki_apollo.py audit $mit $sets "$run\apollo" $run
```

研究候选仅需训练和验证文件，1.5.0 只需训练文件。使用兼容的 CUDA 环境。没有可用 GPU 时脚本会停止，避免把 CPU 结果记作显卡训练。1.5.0 的 `trees` 使用 CPU 重拟合原版对照，`nets` 使用 CUDA 训练网络。下列命令不会安装候选权重到应用。

```powershell
& $python -m pip install torch==2.10.0+cu128 --index-url https://download.pytorch.org/whl/cu128
& $python -B -X utf8 LightPaint/training/loki_gpu.py $sets "$run\gpu"
& $python -B -X utf8 LightPaint/training/loki_scene.py $mit $sets "$run\scene.json"
& $python -B -X utf8 LightPaint/training/loki_gpu.py $sets "$run\gpu" --scene "$run\scene.json"
& $python -B -X utf8 LightPaint/training/loki_scene.py $mit $sets "$run\train-scene.json" --train-only
foreach ($step in 'trees','nets','report') {
    & $python -B -X utf8 LightPaint/training/loki_hybrid.py $step $sets "$run\train-scene.json" "$run\hybrid"
    if ($LASTEXITCODE) { throw "Loki $step failed" }
}
```

复现实验优先核对分区、门槛和误差。显卡型号、驱动或计算库变化可能改变浮点末位与耗时。模型与公开报告仅保存数值、版本、匿名合计和校验值，不包含原片或用户资料。
