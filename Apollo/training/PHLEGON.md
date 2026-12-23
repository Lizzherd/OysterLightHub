# Phlegon · 室内背景的材质可信度

当 Apollo 在室内背景上判断某块区域像玻璃，Phlegon 的实验校准器会估计这个判断有多可靠。**默认使用原 DMS46 分数，实验校准关闭。** DMS46 材质识别始终保留。显式启用实验后，校准分会影响材质提示和复核逻辑。原始材质编号、人物与五官解析和区域形状保持不变。

可以先看 [验证报告](phlegon-validation.json) 或 [21 组参数](../assets/phlegon-adapter.json)。本版只有 42 个拟合参数，每个材质一组斜率与截距，无需新增神经网络。

**区分网格校准与面板收益。** 测试集原始网格的分数误差降低 18.78%。在 [60 张实图回放](#实际应用区域的表现)中，经过人物、实例和室内筛选后，启用区的分数误差上升 2.14%，置信区间跨零。目前尚无可靠证据表明面板实际受益。

[后续 2.0 至 2.4 的区域实验](PHLEGON-REGIONS.md)直接对照面板里可见的背景材质。有效区域内的置信度误差有改善，跨建筑时仍可能丢失正确提示，后续候选全部保留作研究。

## 结果怎么读

基准和候选在完全相同的有效像素上比较。主评估先复用原材质网络的接纳条件，保留原始最高概率至少 0.35 且类别不为 9 的结果。达到 0.80 的像素单列为受信区。这个门槛仅用于评估。

| 分区 | 指标 | 原分数 | 校准后 |
| --- | --- | ---: | ---: |
| 验证，487,498 个像素 | Brier | 0.182522 | 0.156036 |
| 验证 | ECE | 0.141203 | 0.029554 |
| 验证 | 受信区覆盖率 | 70.49% | 43.40% |
| 验证 | 受信区正确率 | 83.18% | 91.83% |
| 测试，88,826 个像素 | Brier | 0.201434 | 0.163597 |
| 测试 | ECE | 0.163874 | 0.029302 |
| 测试 | 受信区覆盖率 | 64.14% | 35.46% |
| 测试 | 受信区正确率 | 80.99% | 94.23% |

Brier 是预测分数与命中标记 0 或 1 的均方差。ECE 把概率分成 15 个等宽区间，再按像素数加权，计算各区间平均概率与实际正确率的绝对差。两者越低越好。原类别从未改变，因此测试集中所有接纳像素的分类正确率维持在 **66.06%**。

采用规则在拟合前固定。验证 Brier 相对降低至少 2%，同时 ECE 不上升，候选才能通过离线标准。验证实际降低 14.51%，三个留出建筑各自都改善，故冻结候选，再读测试结果。测试 Brier 相对降低 18.78%。连同低置信度及混杂类在内的全部映射像素也做了单独检查，测试 Brier 相对降低 18.22%。

**同覆盖率下仍需谨慎。** 事后对照中，两边各保留 31,498 个测试像素，原分数最高的这一批正确率为 94.41%，校准后达到 0.80 的一批为 94.23%。验证同样保留 211,550 个像素时分别为 92.68% 和 91.83%。固定门槛下的正确率提升伴随明显的覆盖损失。这个实验支持以更可信的分数提示何处需复核，没有证据表明同等覆盖下挑选得更准。事后对照未参与训练和选型。

## 数据和隔离

输入来自 MIT Multi-Illumination 的原始 mip2 归档。目标是人工标注的索引材质图。映射表取自 [material.py](../../LightPaint/training/material.py)，材质顺序见 [labels.py](../labels.py)。未知或无法映射的标注、灰球和铬球所在区域、跨越标签边界的 5×5 邻域都不参与抽样。

| 用途 | 建筑数 | 场景数 | 光照视图数 | 已标注抽样像素 | 原网络接纳 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 训练 | 8 | 822 | 1,644 | 2,525,184 | 2,451,396 |
| 验证 | 3 | 163 | 326 | 500,736 | 487,498 |
| 测试 | 1 | 30 | 60 | 92,160 | 88,826 |

- 每个场景从 25 个光照方向里按场景哈希选两个方向，每个方向采 1,536 个像素。缓存保存 46 通道半精度输出与人工目标，训练时用单精度计算原最高分。
- 原训练归档的 joy、west、marlborough 三栋建筑专用于验证。测试归档为 everett。按建筑成组，同一场景的两个方向始终放在同一分区。
- [训练程序](train_phlegon.py)核对所有场景、方向、分区和建筑清单，重放原始蒙版的每个目标，并检查 25,375 个照明文件的大小与 CRC 组合。2,030 张实采照明图、1,015 张蒙版和 2,030 组缓存预测各自按 SHA-256 检查重复。程序在数据不一致时中止。这里只验证本轮校准的分区隔离，基础模型预训练图像的完整来源没有在这一步验证。
- 训练按**原预测的材质**分组，以原预测是否等于人工目标为二元标签。每类至少有 4,096 个接纳像素、各 128 个命中和错误像素、20 个场景以及 3 栋建筑。未知、混杂、发丝与皮肤始终跳过。合计 21 类的 2,407,701 个像素用于拟合，其余分数原样返回。
- 记原分数为 p，先裁至 [0.000001, 0.999999]，再令 q = sigmoid(a × logit(p) + b)。拟合最小化二元交叉熵**总和**加 64 × ((a − 1)² + b²)。斜率限制在 [0.05, 3]，截距限制在 [−5, 5]，从恒等映射起步。参数保留 10 位小数，评估直接使用序列化后读回的参数。

## 已知局限

测试仅含一栋建筑。按场景成组重采样 2,000 次，在这批场景上测试 Brier 相对降幅的 95% 区间约为 3.49%–29.47%。该区间不能表示跨新建筑的泛化范围。像素之间相关，不能把 88,826 个测试像素当作同等数量的独立照片。

验证中漆面、抛光石材两类 Brier 上升。测试中混凝土、布料、玻璃、皮革、漆面、橡胶六类 Brier 上升，玻璃尤其明显。未根据测试结果剔除类别或重新选参数。玻璃倒影、强逆光、高反光饰物、材质接缝和细小物件应优先人工检查。评估针对 512×342 解码网格上避开边界的像素，实际面板还会缩放、插值并按场景选择区域，报告不能直接代表面板的最终分区精度。

## 调用方式

只有允许适配器并且当前工作进程的环境变量 `OYSTER_PHLEGON_ADAPTER` 为 `1` 时，[区域处理程序](../regions.py)才启用实验校准。默认不设置该变量。数值文件存在和 `available()` 为真只表示可用。`--no-adapters` 或 `OYSTER_APOLLO_BASELINE=1` 会关闭全部可选适配器。

如需单次对照，在仓库根目录执行以下 PowerShell 命令。运行时输入本机一张室内照片的路径。两次输出保存在独立的临时目录。结束后恢复当前终端的环境设置。已在运行的工作进程需要重启后才会继承新设置。

```powershell
if ($env:OYSTER_APOLLO_BASELINE -eq '1') { throw '当前已禁用全部可选适配器，请在允许适配器的终端复核。' }
$image = (Resolve-Path -LiteralPath (Read-Host '请输入室内照片的完整路径')).Path
$out = Join-Path $env:TEMP ('phlegon-' + [guid]::NewGuid())
New-Item -ItemType Directory -Path $out | Out-Null
$previous = $env:OYSTER_PHLEGON_ADAPTER
try {
    $env:OYSTER_PHLEGON_ADAPTER = '0'
    python -B -X utf8 Apollo/segment.py $image (Join-Path $out 'base.json')
    if ($LASTEXITCODE) { throw '基准分割失败' }
    $env:OYSTER_PHLEGON_ADAPTER = '1'
    python -B -X utf8 Apollo/segment.py $image (Join-Path $out 'experimental.json')
    if ($LASTEXITCODE) { throw '实验分割失败' }
    $base = Get-Content -Raw -Encoding UTF8 -LiteralPath (Join-Path $out 'base.json') | ConvertFrom-Json
    $trial = Get-Content -Raw -Encoding UTF8 -LiteralPath (Join-Path $out 'experimental.json') | ConvertFrom-Json
    [pscustomobject]@{
        Folder = $out
        SameMask = $base.signature -eq $trial.signature
        BaselinePixels = $base.adapters.phlegonPixels
        ExperimentalPixels = $trial.adapters.phlegonPixels
    }
} finally {
    $env:OYSTER_PHLEGON_ADAPTER = $previous
}
```

`SameMask` 应为真，`BaselinePixels` 应为零。`ExperimentalPixels` 也可能是零。[regions.py](../regions.py) 仅在有足够室内设施、房间边界和语义置信度时调用。跳过人物、已有前景实例、窗户、可能的室外视野以及保护区边缘。校准结果写入单独的 `reliability` 数组，材质候选提示与后续指导可以据此降权。区域提取与材质编号继续使用原始分数。导出中的 `adapters.phlegonPixels` 表示确实更新了分数的像素数。

```python
from Apollo.phlegon import available, calibrate

# ids 为整型数组，0 代表待确认，1 至 46 为原材质。
# p 与 ids 同形，浮点值在 [0, 1]。zone 由调用方生成。
reliability = p.copy()
if zone is not None and available():
    reliability[zone] = calibrate(ids[zone], p[zone])
```

直接使用 `calibrate()` 做数值计算时不检查工作进程开关。接口不会从 ID 推断人物或室内外，调用者必须先选择合格区域。参数文件缺失、基础模型版本或标签表不符、参数格式不兼容时保留原分数。输入维度、类型或数值错误会直接报错。进程只读取一次参数，更新后重启工作进程。

## 本地复现

在仓库根目录执行。示例假设 `python` 指向具备依赖的 Python 3.12 环境。实测使用 NumPy 2.3.5、OpenCV 5.1.0 和 Pillow 13.0.0。可选的区域集成测试还要 Apollo 的 ONNX Runtime。已有缓存的校准无需载入 DMS46 权重。

```powershell
$root = Join-Path $env:LOCALAPPDATA 'OysterLightLab\Research\portrait-v1'
$archives = Join-Path $root 'realIllumination'
$cache = Join-Path $root 'dms-pixels'
python -B -X utf8 -m unittest -v Apollo.tests.test_phlegon
python -B -X utf8 Apollo/training/train_phlegon.py $cache $archives --check
```

单元测试不需要照片或训练归档。`--check` 需要原始 `train.zip`、`test.zip` 和对应缓存。它会完整重训，只读比对发布的权重和报告，当前环境已验证两者逐字节一致。不同平台的浮点库可能造成尾数差异，先核对报告中的内容哈希和依赖版本。权重 SHA-256 为 `6c77ba9e8dd540c9946b7209bf8479ad605d5513c0a87ffe8c507dc39cec2335`。

如需从原始归档构建独立缓存，先准备好 Apollo 的 PyTorch CPU 运行环境、Pillow 和已验证的 DMS46 权重，再指定空的新目录。原始照片、归档与逐像素缓存保留在本机。

```powershell
$fresh = Join-Path $root 'dms-pixels-rebuilt'
python -B -X utf8 Apollo/training/material_samples.py $archives $fresh --threads 2
python -B -X utf8 Apollo/training/train_phlegon.py $fresh $archives
```

不加参数时，脚本只把候选权重与报告写到缓存同级的 `phlegon-lab`。`--publish` 用于显式更新仓库报告，且只在预设验证标准通过时写入 [发布权重](../assets/phlegon-adapter.json)。校准脚本不改动缓存，不下载文件。

## 独立复核

这部分在候选锁定后完成。它检查数值复现、换建筑、换光向和面板实际启用范围。复核保留已部署的参数、版本和阈值。所有出现的“降幅”都按原分数的 Brier 作分母。

### 核对来源与拟合

- 照片与索引标注来自 [MIT Multi-Illumination](https://projects.csail.mit.edu/illumination/)。对照 [MIT 材质调色表](https://projects.csail.mit.edu/illumination/js/relight_viewer.js)、[Apple DMS46 模型说明](https://github.com/apple-aiml-research/ml-dms-dataset)、[类别顺序](https://github.com/apple-aiml-research/ml-dms-dataset/blob/main/inference.py)和[完整标签表](https://github.com/apple-aiml-research/ml-dms-dataset/blob/main/taxonomy.json)，共有 29 个映射。MIT 的层压板、油毡、海绵和泡沫没有直接映射。花岗岩或大理石与 DMS 的抛光石材、漆面与涂料或灰泥等对应存在语义差异。像素是否正确取决于这套对应关系。
- 先用原脚本只读重训，1,015 个场景的原标注及 2,030 个缓存光照视图全部通过核对。权重和原报告与仓库逐字节一致。
- [独立校准程序](phlegon_audit.py)沿用相同缓存和训练划分，另用 CUDA 双精度张量计算损失与自动微分梯度，在 CPU 上用 L-BFGS-B 更新参数。重新得到相同的 21 类。42 个参数最大绝对差为 1.52 × 10⁻⁷，训练样本校准分数最大绝对差为 1.73 × 10⁻⁸。完整数据见[独立复核汇总](phlegon_audit.json)。
- 逐次留出八栋训练建筑中的一栋，从其余七栋重新拟合。八次留出均改善。将每个原接纳像素仅计一次，合计 2,451,396 个像素，Brier 从 0.223171 降到 0.183192，降幅 17.91%。单栋降幅从 7.28% 到 21.75%。留出 summer 时，壁纸不满足最低支持条件，按原分数计算。原验证和测试建筑都没参加这八次训练。

### 阈值和误差分布

在同一套测试缓存中，30 个场景里 18 个改善、12 个退步。5、10、15、30、60 个等宽分箱下，验证与测试 ECE 均下降。测试 ECE 的校准后范围为 0.0271 至 0.0353。玻璃需要单独复查。测试集预测玻璃的 1,994 个像素来自 11 个场景，实际命中率为 77.18%，平均分从 69.73% 降至 35.26%，Brier 从 0.1388 升至 0.3238。验证集中同类命中率只有 40.97%，不宜把低分直接解读为现场材质错误。

下表按同一批 88,826 个测试像素做事后比较。“原分同覆盖”把原分最高的前 N 个像素留下，N 等于该行校准后保留的数量。实际面板还会考虑区域、材质占比及语义冲突。

| 像素分数阈值 | 原覆盖 | 校准后覆盖 | 原正确率 | 校准后正确率 | 原分同覆盖正确率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.57 | 83.14% | 57.81% | 72.99% | 84.65% | 83.87% |
| 0.70 | 72.64% | 44.93% | 77.20% | 90.74% | 90.33% |
| 0.80 | 64.14% | 35.46% | 80.99% | 94.23% | 94.41% |
| 0.90 | 53.06% | 23.23% | 86.27% | 96.45% | 97.04% |

线上先按原分 0.35 判断材质是否已知。通过语义检查后，保留材质像素需原分至少 0.43，进一步拆分材质子区需原分高于 0.61。区域提示对同一种材质的校准分取均值，均值低于 0.57、材质占比低于 22% 或与场景冲突时显示不确定。0.80 是离线比较用的分数阈值。[面板导出](../bridge.js)会过滤冲突和不确定的材质，用户手工修正的材质优先。

### 同一位置换光复核

[换光复核](phlegon_audit_lights.py)固定每个测试场景第一张缓存图的 1,536 个内部位置，在 25 个实拍光向分别运行 DMS46，单列原缓存没有使用的 23 个光向。每个场景的原光向由哈希选择，因此各光向进入复核的场景数不同。这是同一栋建筑、同一批场景和人工标注上的重复测量。此处评估 512 × 342 网格，尚未套用室内区域筛选。

- [690 张额外视图](phlegon_audit_lights.json)产生 1,059,840 次测量，其中 1,022,793 次通过原门槛。Brier 从 0.200207 降至 0.156773，降幅 21.69%。按 30 个场景配对重采样 2,000 次得到 95% 区间 10.36%–31.03%。19 个场景改善。按预测材质分开评估，纸板、混凝土、布料、玻璃、皮革、漆面、橡胶仍退步。
- 46,080 个固定位置中，33,051 个在 23 个光向下始终通过原门槛。其中 17,599 个位置的材质标签始终相同。这只度量原模型的跨光向稳定性，Phlegon 不会重判材质类别。
- 达到 0.80 的像素正确率从 81.37% 增至 94.93%，覆盖率从 65.68% 降至 36.06%。保持相同覆盖率，原分排名的正确率为 94.94%。参考光向行也使用相同的固定位置，因此与逐图重新抽样的主评估分母不同。

### 实际应用区域的表现

[实图回放](phlegon_audit_views.py)使用既定测试集的 30 个场景，每个场景取原缓存的两个光向。原图按 1,500 × 1,000 解码，原抽样点逐个对应回原始人工标签。场景、实例、人物、服饰、五官、材质使用 CUDA，定位器使用 CPU。逐次只装载一个大型模型。两次回放共用同一组预测和人物解析。回放脚本在自身进程内将 `OYSTER_PHLEGON_ADAPTER` 依次设为 `0` 和 `1`，其余适配器保持启用，不修改系统环境变量。

在 512 × 342 输出网格上，CUDA 重新推理与原半精度缓存的 92,160 个抽样点中，有 39 个最高分类不同，最高分平均绝对差为 0.000279。回到面板大小后，插值、实例遮挡、人物保护和室内筛选改变了评估范围。表中全图分母以插值后的原始 DMS 顶选类别为准，裁切细化的人物局部不作为新的材质测量。室内启用区按实际调用时保留的像素确定。

| 回放范围 | 场景数 | 抽样点 | 原 Brier | 校准后 Brier | 降幅及按场景重采样的 95% 区间 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 全图通过原门槛 | 30 | 88,840 | 0.201437 | 0.202280 | −0.42% [−7.38%, 5.10%] |
| 室内启用区通过原门槛 | 14 | 21,157 | 0.165734 | 0.169272 | −2.14% [−44.46%, 20.05%] |
| 室内启用区实际改分 | 14 | 21,102 | 0.165431 | 0.168979 | −2.14% [−44.67%, 20.11%] |

**实际启用区的误差略升，置信区间跨零。** 14 个启用场景中仅 6 个改善。离线网格的 18.78% 降幅不能直接作为应用收益。原网格、插值后的图像、经过室内语义筛选的子集分别回答不同问题。室内门槛会改变保留的材质和样本分布，其中的具体原因仍需在新建筑验证。

[回放汇总](phlegon_audit_views.json)中 60 张的对象、部位与材质遮罩及签名均与未校准版一致，人物、部位、前景实例和窗户节点保持原样。24 张启用校准，2,436 个区域中有 797 个的材质提示变化。3,318 项提示中 195 项转为不确定，0 项转为确定，13 个区域的首选提示改变。这个计数描述复核负担，不能证明提示更准确。下一轮宜在训练建筑内重放同样的启用流程，再在此前未用于选型的新建筑中检验预先固定的标准。

### 在本机复核

先按上文执行 `--check`。三项独立复核均只写入单独的本地工作目录，输出按场景、建筑、材质或光向汇总的 JSON。已有原始归档和缓存时无需联网。此次使用 Python 3.12、SciPy 1.18.1、PyTorch 2.10.0+cu128、ONNX Runtime GPU 1.24.4 与 GeForce RTX 5060 Ti。第二、第三项需要已通过 [Apollo 模型校验](../registry.py) 的权重。CUDA 运行环境由 Apollo 本机加速组件提供。

```powershell
$root = Join-Path $env:LOCALAPPDATA 'OysterLightLab\Research\portrait-v1'
$job = Join-Path $root ('phlegon-audit-' + [guid]::NewGuid())
$env:PYTHONPATH = "$root\learnTorch;$root\learn;$root\vision;$root\libs;$env:PYTHONPATH"
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OYSTER_APOLLO_DEVICE = 'cuda'
python -B -X utf8 Apollo/training/phlegon_audit.py $root $job --device cuda
python -B -X utf8 Apollo/training/phlegon_audit_views.py $root $job --require-cuda
python -B -X utf8 Apollo/training/phlegon_audit_lights.py $root $job --device cuda
python -B -X utf8 Apollo/training/phlegon_audit_check.py $job
```

只想核对随仓库附带的汇总文件时，执行 `python -B -X utf8 Apollo/training/phlegon_audit_check.py`，无需安装训练依赖。

`PYTHONPATH` 是本机已有的研究依赖。其他机器可直接使用装好依赖的环境。使用 CPU 复核时，设备环境变量与两个 `--device` 参数改为 `cpu`，去掉 `--require-cuda`。硬件和浮点库可能影响边缘像素，尤其是分数接近阈值或两个类别几乎并列时。检查报告中的适配器摘要、场景数和分母，再比较数值。
