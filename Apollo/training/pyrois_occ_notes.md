# Pyrois 1.2.0-occ.dev.4 · 用照片学习遮挡复核提示

[实验计划](pyrois_occ_plan.json) · [训练与选型](pyrois_occ_development.json) · [独立核验](pyrois_occ_confirmation.json) · [同图对照](pyrois_occ_paired.json) · [离线测试](../tests/test_pyrois_occ.py)

**本版未达到上线前的研究目标，应用继续关闭此功能。** 在新的 COS 样本里，有遮挡的 53 张检出 25 张，另有 28 张漏过。没有明显遮挡的 162 张中，18 张触发了提醒。按图检出率 47.2%，按账号 48.2%，均低于预设的 50%。按图与账号统计的误报率均为 11.1%，低于 15% 上限。

使用 [单图脚本](pyrois_occ_inspect.py) 时，研究者会看到一条简短提示或 `abstained`。提醒没有区域坐标和物品类别。工具不会自动发送到 Astra，不会改变 Apollo 的分区或 Photoshop 图层。没有触发时仍须目检脸部周围的物品和手指，尤其要先确定眼睛、唇部、面颊各自前方有无遮挡。

> 面部附近可能有遮挡。请放大原片，检查手、服饰或道具与眼睛、嘴唇和面颊的前后关系。未确认前保留现有分区与明暗，不依据此提示自动涂亮或加阴影。

## 独立结果

| COS 目检类别 | 提醒数 / 有效图 | 提醒比例 |
| --- | ---: | ---: |
| 手持物 | 9 / 17 | 52.9% |
| 佩戴物或固定遮挡 | 4 / 10 | 40.0% |
| 手、手指或手套 | 7 / 19 | 36.8% |
| 多种同时出现 | 5 / 7 | 71.4% |
| 正例合计 | 25 / 53 | 47.2% |
| 无明显遮挡的对照 | 18 / 162 | 11.1% |

正例来自 43 个发布账号，对照来自另 162 个账号。先按账号分别统计，再对账号等权平均。按图计算的 95% Wilson 区间为检出率 34.4% 至 60.3%、误报率 7.1% 至 16.9%。相同账号的图片可能相关，区间没有纳入这种相关或单次目检本身的误差。样本是有意增加正例的，不宜据此估计日常照片中一条提醒为真的比例。

| 资料分组 | 检出 | 误报 |
| --- | ---: | ---: |
| 抖音本机研究资料 | 18 / 36 | 15 / 116 |
| 小红书本机研究资料 | 7 / 17 | 3 / 46 |
| 同来源新测试组 | 228 / 254 | 3 / 219 |
| 独立口罩掩膜 | 167 / 199 | 无阴性对照 |

同来源测试的 123 张一般挡脸图中提醒了 97 张，另有 131 张戴口罩的照片全部触发。106 张可见脸误报 3 次，113 张胡须照误报 0 次。独立口罩掩膜也有 83.9% 的检出率。这些结果无法保证复杂妆面和手指遮挡有同样表现。开发图和独立图在姿势、材质和标注方式上均存在差异。

## 与旧提示的同图对照

[旧版 1.2.0-review.dev.3](pyrois_review_notes.md) 和本版分别运行，不合并两个提醒。旧版七模型流程有 1 张正例和 2 张阴性无法匹配，成对统计只包含双方都可用的其余 212 张，分母与上表不同。

| 同图统计 | 旧版 | 本版 | 差异 |
| --- | ---: | ---: | ---: |
| 明确遮挡检出 | 13 / 52，25.0% | 24 / 52，46.2% | +21.2 个百分点 |
| 无明显遮挡误报 | 3 / 160，1.9% | 17 / 160，10.6% | +8.8 个百分点 |

两版都提醒的遮挡有 7 张。只有新分类头发现 17 张，只有旧版发现 6 张，另有 22 张都漏过。新分类头在这批照片上多发现了 11 张遮挡，也多发出了 14 次误报。结果支持继续研究漏检和误报的取舍，不能据此自动改变面光范围。

## 数据选择与隔离

1. [Adsawe 分类照片](https://www.kaggle.com/datasets/adsawe/face-data-for-mask-classification) 的公开页面元数据标为 Apache 2.0。以发布者提供的图像分类为依据。手遮脸、物品挡脸和他人遮挡同属于 `face_blocked`，没有相互分开。没有证据表明每张图都经过多位人员复核。共 3,858 张，预先排除 767 张佩戴方式不正确的口罩图。3,091 张中有 166 张检测到多张脸、173 张没检出、63 张过小、76 张相同、231 张近似，几何检查另剔除 24 张。按各类固定顺序划为训练 1,413、验证 472、测试 473。
2. [Perke986 口罩分割资料](https://www.kaggle.com/datasets/perke986/face-mask-segmentation-dataset) 的公开页面元数据标为 CC BY 4.0，标有 222 张照片和配对的彩色掩膜。只用来测试。图中 7 张未检出人脸、11 张人脸过小、3 张彩色掩膜进入内脸椭圆的面积不足 1%、2 张经几何检查剔除。其余 199 张用作外部正例。掩膜只用来筛实际遮挡位置，不作为分类输入。
3. [第三轮](pyrois_review_notes.md) 已评估过的 136 张 COS 只参与开发阶段选阈值，不用于此版的独立结论。LaPa 同一幅原照可能有多个裁剪，按原照去重后没有可证明与既有试验完全隔离的新原照，因此未把剩余裁剪用于外测。
4. [新 COS 盲筛](pyrois_occ_cos.py) 使用早期本机资料库中未参加此前 Pyrois 遮挡研究的 908 张单幅照片，来自 316 个账号。按清单的裁剪和旋转恢复，预先排除旧米游社组、其他四批历史检查和三批保留实验的账号、作品、图像 ID、文件内容及近似图。独立性限于 Pyrois 遮挡实验，其他受光研究可能接触过部分照片。同一人物、摄影师或造型师可能出现在多个账号。
5. 以长边不超过 1,024 像素的概览定位主脸，164 张无可用检测，127 张人脸宽度不足 48 像素。617 张中有 68 张检测到多张脸，只评估主脸。Codex 只看 RGB 进行单次目检并在推理前冻结结果，106 张不确定或不适用，457 张未见清楚遮挡，54 张看到明确遮挡。按预设顺序抽取与正例不同账号的对照 162 张，每个对照账号一张。去掉 1 张近似脸部裁剪后共 215 张。最终推理全部匹配。
6. [对照脚本](pyrois_occ_baseline.py) 保留所有候选和同图验证所需的本地数据。[建组脚本](pyrois_occ_data.py) 对原图和脸部裁剪检查文件内容、正向和镜像 64 位差异哈希不超过 5 的近似图，再对亮度与 SIFT 候选做几何对齐。全图和裁剪分别发现 26 对、10 对同来源重复，合计剔除 26 张。额外与 4,132 张历史画面比较，1 对跨组候选未通过相似性确认。没有发布者资料的公开分类图与口罩图只能按图像隔离，无法证明人物或摄影者隔离。

数字反映成功定位、且有资格判定的照片。人脸没有被检出时，分类器也不会提醒。重遮挡可能让定位本身更难，这一漏检来源没有足够标注可量化。

## 模型与阈值

采用 [TorchVision MobileNetV3 Large](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_large.html) 的 ImageNet V2 权重，冻结特征网络。[双视野输入](pyrois_occ_model.py) 从 192 像素见方的脸部图取整图与中央 152 像素两种裁剪。每个视野缩放为 224 像素、与镜像分别提取特征，再平均。拟合用的均值和尺度只来自训练组。

[小型分类头](pyrois_occ_fit.py) 只使用 RGB 特征，不读取遮挡掩膜、肤色目标、账号、坐标或光位。输入视野三选一，分类方式有二分类和分别估计一般遮挡、口罩后取最大值两种，正则系数为 0.3、3、30，共 18 个候选。四种训练类别的总权重相同。验证组和旧 COS 开发组的误报率均不得超过 10%。在这一限制下，最大化一般遮挡、口罩、旧 COS 的三项平均检出率。先选出 `close/binary/30.0` 并锁定，再运行独立测试和 [核验程序](pyrois_occ_audit.py)。

最终分类分数只用中心特征的 960 个系数。私有存档同时保留另两列研究参数，总共 2,880 个系数。这个分数没有概率校准，不能用来确定遮挡边界、物品种类或前后深度。

在 RTX 5060 Ti 上，2,021 张开发图提取约 27.4 秒，18 个候选的拟合及比较约 3.8 秒，887 张独立测试和同来源留出图提取约 16.4 秒。张量峰值 71.23 MiB，拟合阶段 29.92 MiB。显卡总占用抽样增量最高约 255 MiB，可能受其他进程影响。每批另用 CPU 抽查 18 帧，描述特征最大差约 1.05 × 10⁻⁵，拟合参数最大差约 2.12 × 10⁻¹³。这里没有计入解码、去重或上一版七模型基线的时间。

## 复核与单图命令

公开的合成测试和汇总复算依赖 Python、NumPy 和 OpenCV，无须照片、私有权重和显卡。

```powershell
python -B -X utf8 Apollo/tests/test_pyrois_occ.py
```

在保有原始本机资料和私有分类头的环境中，可用以下命令。脚本校验权重和冻结摘要。若只下载公开仓库，无法直接复原选中的分类头或原始逐图研究数据。

```powershell
$research = Join-Path $env:LOCALAPPDATA 'OysterLightLab\Research\portrait-v1'
$work = Join-Path $research 'pyrois-lab\occlusion-learning-4'
$apollo = Join-Path $env:LOCALAPPDATA 'OysterLightLab\Apollo'
$env:PYTHONPATH = "$research\gpu-1223\torch;$research\learnTorch;$research\learn;$apollo\runtime-3.12;$PWD\Apollo;$PWD\Apollo\training"
$env:OYSTER_APOLLO_DEVICE = 'cpu'
python -B -X utf8 Apollo/training/pyrois_occ_inspect.py $work $photo --experiment 1.2.0-occ.dev.4
```

完整重放需相同私有原始清单、标注和早期基线缓存。不要覆盖锁定的旧目录。在独立研究副本准备 `adsawe.zip`、`perke986-face-mask-segmentation-dataset.zip`、[原始 ImageNet 权重](https://download.pytorch.org/models/mobilenet_v3_large-5c1a4163.pth)，先让 Python 使用 Apollo CPU 运行库，再按顺序执行以下操作。拟合和特征提取单独使用 PyTorch 2.10、TorchVision 0.25、OpenCV 5.1 环境，CLI 可传 `--cpu`。七模型回放沿用上次冻结的 Apollo 快照及两份 OpenCV Zoo 手部权重。

```powershell
python -B -X utf8 Apollo/training/pyrois_occ_cos.py $research
# 从本机备份还原已冻结的 blind/labels.json
python -B -X utf8 Apollo/training/pyrois_occ_data.py $research collect
python -B -X utf8 Apollo/training/pyrois_occ_data.py $research groups
python -B -X utf8 Apollo/training/pyrois_occ_fit.py $research dev
python -B -X utf8 Apollo/training/pyrois_occ_fit.py $research fit
python -B -X utf8 Apollo/training/pyrois_occ_fit.py $research held
python -B -X utf8 Apollo/training/pyrois_occ_audit.py $research confirm
python -B -X utf8 Apollo/training/pyrois_occ_baseline.py $research
python -B -X utf8 Apollo/training/pyrois_occ_audit.py $research paired
```

公开文件仅保留检查方法、固定协议、无个人标识的汇总与验证摘要。所有照片、单张判定、账号信息和已拟合权重保存在本机。
