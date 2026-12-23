# Phlegon 区域材质置信度实验

**2.0 至 2.4 均未接入面板。** 这里研究的是当 Apollo 把桌面看成木料时，能多大程度相信这条提示。既有分割网络、区域轮廓、材质类别和默认绘光行为保持不变。显示材质时先看实际反射、遮挡和灯位。不要把置信度当成反射率或灯光强度。

[实验汇总](phlegon_region_validation.json) · [无图检查](phlegon_region_check.py) · [原网格研究及默认行为](PHLEGON.md) · [区域特征](../phlegon_region.py)

## 哪些试验有效

| 候选 | 在哪里比较 | 相对原始分数的 Brier 误差下降 | 可信提示保留率 | 决定 |
| --- | --- | ---: | ---: | --- |
| 2.0.0-rc.3 | OpenSurfaces 留出的 232 位摄影师 | 15.23% | 89.65% | 进入跨数据集检查 |
| 同一权重 | MIT 原四栋楼，192 个有效场景 | 17.17% | 71.19% | 低于 74% |
| 2.1.0-rc.8 | 新留出的 main 楼 | 19.57% | 70.03% | 低于 74% |
| 同一权重 | 新留出的 elm 楼 | 23.11% | 72.96% | 低于 74% |
| 2.2.0 与 2.3.0 | 原开发集 | 未打开新测试集 | 两轮没有合格候选 | 停止 |
| 2.4.0-rc.5 | main 楼事后复查 | 16.47% | 77.62% | 比共享校准误差高 2.47% |
| 同一权重 | elm 楼事后复查 | 22.81% | 80.18% | 仅作诊断 |

2.0 使用 OpenSurfaces 的 14 种材质。确认集的 397 张照片中有 380 张能对照人工区域，合计 1,910 条判断。Brier 误差从 0.15305 降至 0.12975，相对改善的 95% 配对区间为 9.66% 至 20.90%。相对只拟合公共斜率与偏置的基准，误差下降 9.94%，区间为 4.33% 至 15.64%。加权命中率保持 72.78%，因为模型只调节可靠程度。进入可信档的提示命中率从 83.35% 升至 87.99%，覆盖权重从 75.35% 降至 67.55%。

2.1 将 OpenSurfaces 和 MIT 的训练部分各给一半权重。新增的 8 栋建筑共 1,644 张图，其中 5 栋参与拟合，kingston 用来选模型，main 与 elm 留到选定权重后才评分。12 个候选只有 1 个在两组开发集都过关。留出的两栋楼合计 740 帧，其中 733 帧、369 个场景、11,993 条判断有足够可用标注。两栋楼等权计算，原始误差 0.26767，公共校准 0.21662，候选 0.21066。相对原始误差下降 21.30%，区间为 19.34% 至 23.05%。可信提示的精度分别由 57.60% 提升到 66.63%、60.42% 提升到 71.21%，有效提示仍然减少太多。

为了减少漏掉的正确提示，2.2 限制高分区域的最大改动，2.3 收缩幅度不大的下调，2.4 在训练时提高正确材质的漏报代价。三轮分别评估 12、18、10 个候选，开发集保留率要求提高至 79%，正式复核仍要求 74%。2.4 选中的正例权重为 1.5，评分仍按原始分布。两栋楼在 2.1 已经看过，后面的复查无法提供独立通过的证据。

2.4 的 OpenSurfaces 检查独立按摄影师留出。先排除原清单全部摄影师，剩下 235 位中预先固定前 100 位，每人最多一张，与前一轮所有可用照片查重。要求其中至少 90 张可用，至少 60 位具有有效对照。实际有 98 张完成检查，其中 91 位摄影师各一张照片、380 条材质判断能对照人工标签。2.4.0-rc.5 在这次独立复核中通过预先规定的指标。相对原始误差下降 21.79%，95% 区间为 14.41% 至 29.01%。相对公共校准下降 23.58%，区间为 13.05% 至 34.03%。可信提示保留率 94.19%，加权可信命中率从 82.31% 到 87.36%。这批数据与首次拟合使用同一图库。仍需要新的室内环境进行独立复核。

本轮抽出的 100 张里，一张实际为多图像文件，另一张没有完整取得。未使用后续名单补位。上传的汇总不含这些图片与个人条目。

## 如何读指标

- 人工标注来自 [OpenSurfaces Release 0](https://opensurfaces.cs.cornell.edu/publications/opensurfaces/) 与 [MIT Multi-Illumination](https://projects.csail.mit.edu/illumination/)。OpenSurfaces 只选归档记录中允许衍生和商用的 CC 照片，署名和来源留在本机索引。MIT 同一机位的两种灯光始终放在同一组。建筑和摄影师均不跨开发、训练或对应测试边界。
- 先跑已有网络，再在可见区域对照标签。仅评估有对应材质且没有语义冲突的场景与实例。区域判断必须有至少 75 个有效参考像素，且达到候选区的 14%。跨数据集映射不等价的类别不参与。研究按 OpenSurfaces 最长边 704、MIT 1500 × 1000 进行，没有复现大图分块写入的全部误差。
- 每个摄影师或场景等权，组内每张图片等权，图内每条区域判断等权。设模型输出为 p，判断区域中人工标注一致的比例为 y，Brier 误差取 y(1−p)² + (1−y)p²。配对抽样以摄影师或场景为单位，共 2500 次。可信档要求分数至少 0.57 且区域占比至少 0.22。保留率是新旧可信档权重之比，成员可能变化。
- 完整筛选线与候选配置见 [2.1](phlegon_cross_plan.json)、[2.2](phlegon_bound_plan.json)、[2.3](phlegon_partial_plan.json)、[2.4](phlegon_cost_plan.json)。后续迭代已反复使用同一开发集，结果仅用于选择候选。

## 在本机复核

在仓库根目录运行。第一条只用 Python 标准库。单元测试需要 NumPy，网络与 GPU 测试需要 [Apollo 运行环境](../README.md)。完整拟合另需 PyTorch、Pillow、OpenCV 和相应的本地模型。GPU 训练测得最高张量分配约 94 MiB，另有框架、图像推理与驱动开销。

```powershell
python -B Apollo/training/phlegon_region_check.py
python -B -m unittest discover -s Apollo/tests -p 'test_phlegon*.py'
```

### 复现已有五轮

在 Git 目录外建立本机研究目录，把其路径赋给环境变量 `OYSTER_STUDY`。将 [Release 0 标注](https://labelmaterial.s3.amazonaws.com/release/opensurfaces-release-0.zip) 放在 `cs2013` 下，保留文件名。把 MIT 的 `train.zip` 和 `test.zip` 放在 `realIllumination` 下。下一段 `phlegon_photos.py` 会按来源索引下载数 GB 的 JPEG，首次执行前确认磁盘可用空间和网络。索引与图片属于本机研究材料，不要加入版本库。

```powershell
if (-not $env:OYSTER_STUDY) { throw '请先设置本机研究目录' }
$p = Join-Path $env:OYSTER_STUDY 'cs2013'
$m = Join-Path $env:OYSTER_STUDY 'realIllumination'
$a = 'Apollo/training'
$env:OYSTER_APOLLO_DEVICE = 'cuda'
python -B "$a/phlegon_opensurfaces.py" "$p/opensurfaces-release-0.zip" "$p/sources.ndjson"
python -B "$a/phlegon_photos.py" $p
python -B "$a/phlegon_measure.py" $p --edge 704
python -B "$a/phlegon_regions.py" $p --backend cpu
python -B "$a/phlegon_transfer.py" $m "$p/mit-1500" --edge 1500
python -B "$a/phlegon_transfer.py" $m "$p/extra-1500" --edge 1500 --additional
```

记录中的 1340 张候选有 1322 张通过图片检查，去除一张相似图后训练、开发、确认各为 689、235、397 张。为适应显存，DMS 在 CUDA 推理，部分 CPU 区域任务拆为 `--stage scene`、`--stage objects`、`--stage combine`。直接运行与三段缓存使用同一套区域汇总。不同下载可用性、硬件和依赖都会影响结果，先比较清单与有效数。

```powershell
foreach ($action in 'fit', 'audit') {
  python -B "$a/phlegon_fit_regions.py" $action $p "$p/fit1" --device cuda
  if ($LASTEXITCODE) { throw '请核对 2.0 数据与开发结果' }
}
python -B "$a/phlegon_transfer_report.py" $m "$p/mit-1500" "$p/fit1" "$p/fit1/mit-1500.json"
foreach ($action in 'fit', 'audit') {
  python -B "$a/phlegon_cross.py" $action $p $m "$p/extra-1500" "$p/fit1" "$p/fit21" --device cuda
  if ($LASTEXITCODE) { throw '请核对 2.1 数据与开发结果' }
}
foreach ($trial in @(@('bound','fit22'), @('partial','fit23'), @('cost','fit24'))) {
  python -B "$a/phlegon_bound.py" fit $p $m "$p/extra-1500" "$p/fit1" "$p/$($trial[1])" --device cuda --policy $trial[0]
  if ($LASTEXITCODE) { throw '请核对拟合结果' }
}
python -B "$a/phlegon_bound.py" retrospective $p $m "$p/extra-1500" "$p/fit1" "$p/fit24"
python -B "$a/phlegon_region_check.py" --root $p
```

每一轮的候选、权重和版本都写在对应 `fit*` 目录。重跑请换一个空的输出目录。最后一条会严格比对公开结果与本机记录，只有相同输入和环境才预期完全一致。公开仓库只提供实验程序、判定规则和汇总结果。

### 独立作者复核

先确认 2.4 的 `lock.json` 显示 `locked`，对照策略摘要。在同一环境中运行下列命令。获取图片和特征可断点续跑，最后的评分只执行一次。使用新结果时将其写到研究目录下的新报告，避免覆盖原来记录。

```powershell
$f = Join-Path $env:OYSTER_STUDY 'fresh22'
if (-not (Test-Path "$f/sources.ndjson")) {
  python -B "$a/phlegon_fresh_index.py" $p $f
}
python -B "$a/phlegon_photos.py" $f --limit 100
python -B "$a/phlegon_measure.py" $f --edge 704
python -B "$a/phlegon_regions.py" $f --backend cpu
python -B "$a/phlegon_bound.py" fresh $p $m "$p/extra-1500" "$p/fit1" "$p/fit24" --fresh $f
if ($LASTEXITCODE -eq 0) {
  python -B "$a/phlegon_region_check.py" --root $p --output "$f/aggregate.json"
}
```
