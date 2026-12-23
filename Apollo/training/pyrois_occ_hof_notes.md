# Pyrois 1.2.0-hand.dev.5 · 手部遮脸检查

[预先固定的方案](pyrois_occ_hof_plan.json) · [训练与选型](pyrois_occ_hof_development.json) · [首次确认](pyrois_occ_hof_confirm.json) · [CPU 复算](pyrois_occ_hof_audit_confirm.json) · [饰品对照](pyrois_occ_hof_atr_validation.json)

**仅供本机研究。Apollo 不会自动启用，也不会把提醒传给绘光工具。** [上一版](pyrois_occ_notes.md) 用多种遮挡照片共同训练，在 19 张手、手指或手套挡脸的 COS 照片中只提醒了 7 张。这批图不再用作本版的新测试。这里改用逐像素手部标注来判断手是否进入脸部中央，单独研究手指和脸肤色接近的问题。

**未达到误报门槛。** 在 5 位未参与开发的志愿者中，新分类头把明确手遮挡的检出率从 40.0% 提高到 83.5%，但对照误报率也从 0% 增至 22.6%。逐人平均误报率为 29.3%，同样超过预设的 15%。因此，不能根据该信号自动改变人脸遮罩、涂亮脸颊或给手指添加阴影。

| 首次确认 | 上一版多种遮挡 | 本次只看手部 |
| --- | ---: | ---: |
| 手与内脸重合至少 5% | 138 / 345，40.0% | 288 / 345，83.5% |
| 手与内脸重合低于 0.5% | 0 / 106，0.0% | 24 / 106，22.6% |
| 先按人平均的检出率 | 40.8% | 82.3% |
| 先按人平均的误报率 | 0.0% | 29.3% |

**需要区分靠近面部的手和真正覆盖面部的手。** 这里的对照帧允许画面中有手，手只需避开脸部中央。另一个限制是验证组四人中，只有一人贡献了 11 帧合格对照。仅凭这一人的误报情况选阈值，不能保证其他人的结果。新版本的训练和核验应分开估计小面积遮挡、手靠近但没有重合、手套与肤色相近等情形。

## 挡住的范围怎样影响提示

| 手部标注占内脸的比例 | 旧版检出 | 本版检出 | 本版先按人平均 |
| --- | ---: | ---: | ---: |
| 5% 至不足 10% | 7 / 44 | 22 / 44，50.0% | 34.6% |
| 10% 至不足 20% | 25 / 71 | 51 / 71，71.8% | 68.8% |
| 20% 至不足 40% | 53 / 135 | 123 / 135，91.1% | 90.1% |
| 40% 及以上 | 53 / 95 | 92 / 95，96.8% | 96.7% |

同一组正例上，两版共同检出 129 帧，只有本版检出 159 帧，只有旧版检出 9 帧，共同漏掉 48 帧。每次去掉 1 位志愿者，检出提升仍在 36.9 至 47.0 个百分点之间，误报升幅为 15.0 至 24.0 个百分点。该范围仅反映对单个人的敏感程度。5 人不足以估计更广泛人群的表现。

最小面积一档按人平均只检出约三分之一。即使模型没有给出提醒，也要在原图上查看眼缘、鼻翼、唇缘是否有手指交叠。小面积重合本身并不能证明具体哪根手指挡住了哪个部位。

### 误报与手的位置

在看过确认结果后，另做[手与脸距离复算](pyrois_occ_hof_distance_validation.json)。将内脸椭圆两条半轴都扩大 25%，重看同一批 106 帧对照。手进入扩大区的 46 帧触发 18 次，手仍在外侧的 60 帧触发 6 次。两组都涉及 4 人。按帧算分别是 39.1% 和 10.0%，按人等权后分别是 21.2% 和 27.3%，方向相反。少数人的重复动作会显著影响按帧统计，现有结果不足以证明越靠近就越容易误报。这个分析使用原阈值，没有产生新的独立测试组。

## 额外 22 人确认

[额外确认明细](pyrois_occ_hof_extension.json) · [独立 CPU 复算](pyrois_occ_hof_audit_extension.json)

额外 22 位志愿者的 44 段录制共 2,203 帧，未参与训练或阈值选择。使用首次确认时锁定的 1.2.0-hand.dev.5 分类头，保持权重和阈值不变。按人计算时，正例涉及 21 人，对照涉及 18 人。原有的 5 人首次确认结果单独保留，两组没有混合计算。

| 扩展确认 | 上一版多种遮挡 | 本次只看手部 |
| --- | ---: | ---: |
| 手与内脸重合至少 5% | 521 / 804，64.8% | 679 / 804，84.5% |
| 手与内脸重合低于 0.5% | 13 / 113，11.5% | 17 / 113，15.044% |
| 先按人平均的检出率 | 69.3% | 86.2% |
| 先按人平均的误报率 | 12.8% | 16.2% |

扩展组的误报率为 17 / 113，按帧计算约 15.044%，按人平均约 16.22%。两者都超过 15% 上限。按一位小数显示时会掩盖按帧超标，判断时始终使用未舍入的数值。两次确认都只覆盖能定位人脸的受控录像。继续保持关闭，不用于自动修正面光。全部 917 帧在 CPU 上单独复算，两版的各项汇总分别与 CUDA 相同。额外志愿者没有用来测试或选择 [后续的内部开发候选](pyrois_occ_cv_notes.md)。

扩展组中，两个版本都检出 453 个正例，仅本版检出 226 个，仅旧版检出 68 个，另有 57 个共同漏过。另有 1,286 帧由于脸过小、未检出、多人或重合面积不确定而未纳入指标。常见问题是人脸太小，单这一项就排除了 1,147 帧。

## 手部标注和数据隔离

研究引用 Sakher Ghanem、Ashiq Imran、Vassilis Athitsos 在 PETRA 2019 发表的 [Analysis of Hand Segmentation on Challenging Hand Over Face Scenario](https://crystal.uta.edu/~athitsos/publications/ghanem_petra2019.pdf)。[原作者的 VLM-HandOverFace 说明](https://sites.google.com/view/sghanem/vlm-handoverface) 记载 42 位志愿者，每人分别在两种背景下录制，抽帧后人工勾画手部。原说明为 4,384 帧。本机取得的 [Kaggle 镜像](https://www.kaggle.com/datasets/jvite0/handoverface) 目录有 4,385 对 RGB 与手部掩膜，镜像使用彩色掩膜。不能认定它与原始发布完全一致。镜像未明确列出许可。本次按作者研究用途保留在本机，不公开个人编号、任何图像、单图分数或训练权重。

[输入检查](pyrois_occ_hof_data.py) 锁定目录内容摘要、每个已读文件的 CRC、配对名称与 1,920 × 1,080 原始尺寸。训练组另目检了 12 组叠图，核对非零区域与手部重合。一次抽查无法保证每帧标注可靠，尤其是手指边缘、运动模糊和未被标出的手。

- 主试验取镜像编号前 20 位，共 2,182 帧，按预先固定的种子对志愿者排序。11 人训练、4 人验证、5 人确认。某人两个背景下的全部画面只会属于一组。另 22 人事先完整保留，仅作额外确认，权重和阈值不变。完全相同的图像按原始字节去重。额外对主试验 1,300 个合格人脸裁剪和上一版 2,908 个裁剪查重。正向及镜像的 64 位差值散列相差不超过 5 位时做几何复核，跨主试验分组的 280 对候选及与旧版对照的 25 对均未确认重复。该检查不能证明所有相似画面都已排除。
- 画面缩小为 1,024 × 576，用 Apollo 的 YuNet 定位人脸。只保留恰好一张脸、检测框宽至少 48 像素的帧。在脸中心向下移动框高的 4%，画出横半轴为框宽 39%、纵半轴为框高 42% 的椭圆。原手部掩膜按最近邻映射至同一画面。
- 手标注覆盖椭圆的比例至少 5% 计入正例，低于 0.5% 计入对照。中间范围、空掩膜、未检出、多脸和小脸均排除。这里的比例衡量二维重合，不测量深度、皮肤接触、眼睛或嘴角具体被遮住了多少。
- 手挡住脸时，检测器本身可能失效。下表单独列出定位和标注失败，随后的检出率只覆盖合格画面。多帧来自同一人，因此按帧和按人平均分别计算。同一类别中先对每位志愿者求提醒比例，再对该类有合格样本的志愿者平均。

| 用途 | 人数 | 总帧 | 重合 | 对照 | 过小 | 未检出 | 多人脸 | 面积不确定 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 训练 | 11 | 1,104 | 609 | 71 | 338 | 33 | 1 | 52 |
| 验证 | 4 | 402 | 158 | 11 | 208 | 9 | 0 | 16 |
| 首次确认 | 5 | 676 | 345 | 106 | 158 | 9 | 2 | 56 |
| 扩展确认 | 22 | 2,203 | 804 | 113 | 1,147 | 50 | 3 | 86 |

## 如何训练与判断

固定 [MobileNetV3 Large](pyrois_occ_model.py) 的 ImageNet V2 权重，输入 192 像素见方的人脸裁剪。两个视野分别使用整幅裁剪和中央 152 像素。缩放到 224 像素后，原图和水平镜像各自提取特征并平均。特征中没有手部掩膜、定位分数、编号、时间或录制背景标记。

[训练脚本](pyrois_occ_hof_fit.py) 分别在整幅、中央和两者拼接的特征上拟合二分类岭回归，正则系数各取 0.3、3、30，共九个候选。训练按正负类分配相同总权重，再在每一类内给各位志愿者分配相同总权重。均值和缩放尺度只从训练帧取得。

选阈值时要求四项提醒率分别不超过 10%。这四项是验证组对照按帧和按人统计的误报率、早先已用作开发资料的 102 张 COS 对照与 131 张医用口罩照的触发率。口罩图可能同时出现手，仅用于约束干扰。合格者按验证正例的帧平均和人平均检出率的均值排序，得分相同时优先选择四项误报率之和较低者。先锁定选型结果和参数，再首次读取确认组的特征。两个版本各自打分，不把它们的提醒合并。

预设条件要求正负例分别达到 35 帧，且各至少有 4 名志愿者。按帧和按人的检出率均须达到 50%，两种误报率均须低于或等于 15%。本实验即使通过，也仍需新的独立 COS 照片才能判断妆面、手套、假发、道具和自然光下的表现。

选中的 `context/0.3` 使用整幅人脸裁剪，分类头有 960 个系数，分数未经概率校准。验证组 158 个正例触发 132 次，11 个对照触发 1 次，旧 COS 对照触发 3/102，口罩照触发 9/131。正式确认前已将阈值、程序、输入清单和权重摘要锁定。

RTX 5060 Ti 上用 CUDA 提取 849 帧开发特征约 9.93 秒、拟合和选择约 1.18 秒、451 帧确认特征约 7.65 秒。张量峰值约 71.23 MiB，采样时整卡占用增量峰值约 261 MiB。两个阶段分别抽查 15 帧，特征与 CPU 最大差约 7.16 × 10⁻⁶，候选参数与 CPU 最大差约 5.55 × 10⁻¹⁴。另用 CPU 对确认组全部 451 帧重跑，两版的各类检出和误报汇总均与 CUDA 一致。以上耗时不含下载、图像解码建组和人脸定位。

## 帽饰和眼镜会误触发吗

[饰品检查方案](pyrois_occ_hof_atr_plan.json) 单独冻结。用 [ATR 的首份训练分片](https://huggingface.co/datasets/ckotait/ATRDataset/blob/main/data/train-00000-of-00002.parquet) 和 [Aethon 1.2 已有划分](AETHON-V12.md)。训练分片做过类别和大小可行性检查。实际评估只读 Aethon 的 7,178 张拟合图，不在其校准、开发或审核标签上选照片或调参。独立性仅针对本次手部分类头，作者和人物没有统一的跨库编号。这批图已经参与服饰模型训练。

[检查脚本](pyrois_occ_hof_atr.py) 先用同样的 48 像素检测宽度要求。排除小脸 4,507 张、未检出 109 张、多人脸 71 张、脸部覆盖不足 129 张、手臂或包袋围巾靠近脸的 366 张、饰品证据不足的 41 张。其余 1,955 张按标签分成未标眼镜和帽饰、眼镜、帽饰、两者兼有四类。眼镜至少覆盖内脸椭圆 1%，帽饰在头部附近至少有 64 个标注像素。

每类按原清单顺序最多取 72 张。脸部裁剪核对完全相同与水平镜像近似，64 位灰度差值哈希的汉明距离不超过 5 即剔除。与旧版全库及本组先前入选裁剪比较后，先剔除 6 张近似图，其余 1,661 张超出分组上限。模型只看 RGB 图复核 288 张，排除明显类别不符的 6 张、难以判断的 2 张。已见指尖在帽沿或手放在头发后的画面，只要未遮住内脸仍保留。检查在分类打分前完成，封存后再与主试验裁剪查重，不递补。

ATR 提供服装与部位标签，不提供逐像素“没有手遮脸”的标注。这里的阴性由部位筛选和一次模型目检推断，可能有误，不能等同多人独立复核。某组达到 35 张且提醒率超过 15% 就记录警示。结果只描述这批可能误报的情况，不能估计手部检出率，也不能说明日常照片中有多少比例存在这类问题。

最后一次跨库查重又去掉 1 张相近裁剪。CPU 对剩下的 279 张独立打分。四个分组均未超过警示线，仍有 11 次疑似误报。饰品照片中出现手靠近脸的频率和受控手势录像不同，不能用这批结果抵消主试验的超标误报。

| 对照分组 | 触发 / 保留数量 | 比例 |
| --- | ---: | ---: |
| 无眼镜、无帽饰 | 0 / 68 | 0.0% |
| 眼镜 | 6 / 69 | 8.7% |
| 帽饰 | 1 / 70 | 1.4% |
| 两者兼有 | 4 / 72 | 5.6% |
| 含任一饰品合计 | 11 / 211 | 5.2% |

## 验证与重放

公开仓库可以只用 Python、NumPy 和 OpenCV 复核阈值选择、汇总分母、对应关系和关闭状态。测试不会下载图像，也不要求显卡。

```powershell
python -B -X utf8 -m unittest discover -s Apollo/tests -p "test_pyrois_occ_hof*.py"
```

完整重放需要本机的私有标注、上次固定的 [分类头及特征缓存](pyrois_occ_notes.md)、[Aethon 旧排除清单和原分片](AETHON-V12.md)、Apollo 人脸定位权重以及手部数据。请在研究目录的独立副本运行。先将镜像归档放到 `$work\vlm\archive.zip`。脚本也支持已按 24 MiB 切分的同一归档。首次阶段需要编号前 20 人全部画面和归档末端目录，扩展阶段需要其余 22 人的完整文件。程序检查版本与摘要，不会覆盖已做过的确认。

```powershell
$research = Join-Path $env:LOCALAPPDATA 'OysterLightLab\Research\portrait-v1'
$work = Join-Path $research 'pyrois-lab\occlusion-learning-4'
$apollo = Join-Path $env:LOCALAPPDATA 'OysterLightLab\Apollo'
$cpu = "$apollo\runtime-3.12;$research\atrLib;$PWD\Apollo;$PWD\Apollo\training"
$learn = "$research\gpu-1223\torch;$research\learnTorch;$research\learn;$research\vision;$research\libs;$PWD\Apollo;$PWD\Apollo\training"
$env:PYTHONPATH = $cpu
$env:OYSTER_APOLLO_DEVICE = 'cpu'
python -B -X utf8 Apollo/training/pyrois_occ_hof_data.py $research prepare
python -B -X utf8 Apollo/training/pyrois_occ_hof_data.py $research pilot
python -B -X utf8 Apollo/training/aethon_v12_data.py inventory "$research\ATR" "$work\atr-partition" --old "$research\gear-pixels"
python -B -X utf8 Apollo/training/pyrois_occ_hof_atr.py $research build
# 从原实验备份恢复 $work\atr-controls\blind-review.json
python -B -X utf8 Apollo/training/pyrois_occ_hof_atr.py $research freeze
$env:PYTHONPATH = $learn
python -B -X utf8 Apollo/training/pyrois_occ_hof_fit.py $research develop
python -B -X utf8 Apollo/training/pyrois_occ_hof_fit.py $research confirm
python -B -X utf8 Apollo/training/pyrois_occ_hof_audit.py $research confirm
python -B -X utf8 Apollo/training/pyrois_occ_hof_atr.py $research evaluate --cpu
$env:PYTHONPATH = $cpu
python -B -X utf8 Apollo/training/pyrois_occ_hof_distance.py $research prepare
$env:PYTHONPATH = $learn
python -B -X utf8 Apollo/training/pyrois_occ_hof_distance.py $research replay
```

扩展组资料全部到齐后需要先重新执行 `prepare` 补齐缓存。随后依次运行以下三条命令，沿用同一分类头和阈值。

```powershell
$env:PYTHONPATH = $cpu
python -B -X utf8 Apollo/training/pyrois_occ_hof_data.py $research extension
$env:PYTHONPATH = $learn
python -B -X utf8 Apollo/training/pyrois_occ_hof_fit.py $research extension
python -B -X utf8 Apollo/training/pyrois_occ_hof_audit.py $research extension
```

完整研究使用 Python 3.12、Pillow 13、PyArrow 27、PyTorch 2.10、TorchVision 0.25 和 Apollo 的本地运行库。拟合与核验都能传 `--cpu` 关闭 CUDA。[按面积和录制场次的复核](pyrois_occ_hof_audit.py) 固定使用 CPU。只有汇总结果与源程序进入仓库。盲看记录、裁剪、VLM 索引、个人资料、特征和研究权重均留在本机。
