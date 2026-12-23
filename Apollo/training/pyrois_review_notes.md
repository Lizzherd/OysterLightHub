# Pyrois 1.2.0-review.dev.3 · 让 Astra 复核遮挡

[事先约定](pyrois_review_plan.json) · [数据核查](pyrois_review_disjoint.json) · [开发记录](pyrois_review_development.json) · [独立结果](pyrois_review_confirmation.json) · [离线测试](../tests/test_pyrois_review.py)

**仅限本机实验，默认关闭。** 本次复核提醒的检出率为 26.5%，低于预设的 50%。对照组未观察到误报。这一轮没有拟合新权重，也没有修改 Apollo 分区、AgPicasso 画笔或 Astra 的默认提示。前两轮像素建议的结论和门槛均保持原样。

## 看到提示时如何处理

[单图工具](pyrois_review_inspect.py)只返回 `review` 或 `abstained`。如果有提醒，Astra 可以阅读下列文字。

> 面部附近可能有手指、手套或道具与受光范围交叠。先放大原图，核对面颊、眼睛与嘴唇前方的轮廓和遮挡层次。未确认前保留原有明暗，不据此修改分区、自动加亮或添加阴影。

`abstained` 既可能源于线索不足，也可能源于检测失败。此时仍要检查人脸前方是否有东西。工具不会给出遮挡物类别、坐标、分割图、曝光补偿值或绘画指令。没有请求发送到 Astra、Photoshop 或外部服务。

## 独立核查

独立核查中有 34 张明确遮挡可计分，收到提醒 9 张，未收到提醒 25 张。102 张无明显遮挡的对照中有 0 张误报。样本按正例与对照 1 比 3 选取，提醒在日常照片中的命中比例仍未知。

| RGB 目检分类 | 选入 | 可核对 | 发出提醒 | 未提醒 | 提醒比例 | 95% 区间 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 明确遮挡合计 | 34 | 34 | 9 | 25 | 26.5% | 14.6% 至 43.1% |
| 无明显遮挡的对照 | 102 | 102 | 0 | 102 | 0.0% | 0.0% 至 3.6% |
| 手持物 | 11 | 11 | 2 | 9 | 18.2% | 5.1% 至 47.7% |
| 佩戴或固定遮挡 | 5 | 5 | 0 | 5 | 0.0% | 0.0% 至 43.4% |
| 手、手指或手套 | 14 | 14 | 4 | 10 | 28.6% | 11.7% 至 54.6% |
| 多种同时出现 | 4 | 4 | 3 | 1 | 75.0% | 30.1% 至 95.4% |

正例的提醒比例表示检出率，对照的提醒比例表示误报率。每个发布账号仅入选一张，所以这次按账号和按图统计的数值相同。没有匹配人脸的条目不计入提醒比例，也不会算作正确放行。区间用逐图 Wilson 方法，仅反映样本量造成的不确定性。目检偏差和多个账号共用同一拍摄团队带来的关联不在区间内。

[预先固定的门槛](pyrois_review_plan.json)要求可核对的遮挡组至少 18 张、15 个账号，对照至少 45 张、30 个账号。两组中未成功匹配的比例分别不能超过 5%。按图与按账号两种算法都要求检出率至少 50%，误报率不高于 15%。通过这些条件只能支持继续研究。

这一批没有复现开发阶段约一半的检出率。只用手部线索的规则尤其容易漏掉独立道具和面具。更宽松的规则在旧开发资料的渲染组就曾触发 11/24 次，无法简单放宽。后续优先研究与手部无关的道具前景轮廓、细小手指和贴脸物体，另找独立来源验证。此处每个细类的数量都很少，不适合按细类排名。

## 数据和隔离

- 沿用[上一轮公开 COS 资料的筛选方式](pyrois_prop_plan.json)。来源为米游社已收录的独立照片，至少 200 次浏览与 18 个赞。按原来的作者、作品、图片 ID、文件内容和含镜像的图像差异检查，排除四组历史资料和另三组保留资料。本轮不读取个人相册或用户测试照。
- 从原先的 6,241 个候选中去掉已筛过的 3,052 张和这批发布账号的所有其他照片，剩余 627 张，来自 479 个账号。长边至多 1,024 像素，先用 YuNet 定位主脸。92 张没有检出，59 张宽度低于 48 像素，剩下 476 张。定位失败的照片缺少外部真值，本轮无法判断其中有多少是重遮挡。
- 在提取分割预测前，Codex 只看 RGB 裁剪，逐张判断是否有清楚可见的手或不透明物体横在脸前。单独发丝、透明镜片、阴影和靠近但未重叠的物体不算遮挡。无法确认、非真人或细节不足的 52 张剔除。其余 34 张正例全部保留。按[固定顺序](pyrois_review_capture.py)从 390 张阴性照片中每个账号最多抽一张，排除正例作者，选 102 张。目检结果来自一次模型观察，没有第二位标注者和真实像素边界。
- [独立几何检查](pyrois_review_disjoint.py)对照先前的 1,080 张、已筛过的 3,052 张和本次 136 张。先用 SIFT 与亮度结构找到疑似相似图，再检查镜像、几何对齐和重叠区域。跨组有 1 对候选，经几何复核没有确认重复。组内没有候选。发布账号隔离无法保证拍摄对象、摄影师或后期人员也不同。所有原图、圈点、图像标签、发布账号和逐张缓存均留在本机。

## 如何选出提示规则

本轮把曾经看过结果的 56、59、64 张 COS 照片仅作为开发资料。三批分别使用 18、18、42 张圈过手或手持物的正例，最后一批有 1 张无法匹配。没有对应圈点的照片没有作为阴性。另用 36 张 LaPa 和 24 张 FaceSynthetics 全像素参考，观察不同规则在这些样本上的提醒频率。参考标签没有专门标出所有遮挡物，所以这里只将提醒频率当作误报的粗略替代。

[候选逻辑](pyrois_review_alert.py)沿用同一套七个 Apollo 模型、Aethon 1.2.0 以及两个本地手部模型。先根据脸框、眼线、嘴角估计内部采样区域。手部规则看手或手臂轮廓是否进入该区域，也接受手指关节点与近旁肢体预测互相支持的情况。物品规则检查人体和服饰对非脸区域是否有一致依据，排除单独头发和镜片。服饰分析依赖人体结果，因此两者可能一起出错。

| 候选 | 大致判断依据 | 三批正例平均检出率 | 两组参考中偏高的提醒比例 | 选择分 |
| --- | --- | ---: | ---: | ---: |
| `hand` | 手臂或手指有相互支持的线索 | 50.2% | 5.6% | 0.391 |
| `contact` | 加入从外部进入脸部采样区的物体线索 | 75.8% | 45.8% | -0.158 |
| `convergent` | 加入旧保护器信号或覆盖脸部的手指投影 | 75.8% | 45.8% | -0.158 |
| `broad` | 继续放宽对中心区物品和手指相交的要求 | 76.7% | 45.8% | -0.150 |
| `guard` | 单用第一轮保护器，统计落在脸部内侧的信号 | 29.6% | 2.8% | 0.241 |
| `linked` | 第一轮保护器加第二轮连通物品线索 | 51.0% | 11.1% | 0.287 |

[计分程序](pyrois_review_audit.py)按发布账号先求每批检出率，再对三个批次等权平均，减去参考组中较大提醒比例的两倍。依候选表顺序打破平局。留出 56 张所在组时选中 `hand`，该组检出 12/18。留出 59 张所在组时选中 `hand`，该组检出 7/18。留出 64 张所在组时选中 `hand`，该组检出 20/41。全部开发资料合并后固定为 `hand`。在独立组上没有重新选择，未根据结果调整阈值。

## 本机试验

公开仓库包含代码和匿名汇总，合成测试不需要研究照片。若要检查一张获得授权的 RGB 照片，先照[Pyrois 教程](PYROIS.md)准备 Apollo 的本地运行库和七个模型。两个 OpenCV Zoo 模型放到 `pyrois-lab/handpose`，[读取代码](pyrois_guard_hands.py)会核对文件摘要。以下示例从仓库根目录运行，`$photo` 指向要检查的照片。

```powershell
$python = 'python'
$research = Join-Path $env:LOCALAPPDATA 'OysterLightLab\Research\portrait-v1'
$apollo = Join-Path $env:LOCALAPPDATA 'OysterLightLab\Apollo'
$env:PYTHONPATH = "$apollo\runtime-3.12;$PWD\Apollo;$PWD\Apollo\training"
$env:OYSTER_APOLLO_DEVICE = 'cpu'
& $python -B -X utf8 Apollo/tests/test_pyrois_review.py
if ($LASTEXITCODE) { throw 'Check the frozen reports' }
& $python -B -X utf8 Apollo/training/pyrois_review_inspect.py $photo --experiment 1.2.0-review.dev.3 --hands "$research/pyrois-lab/handpose"
```

复核整批需保留[旧轮次](PYROIS.md)相同的私有输入、标记、缓存以及冻结时的 Apollo 依赖，不能只用公开汇总重建。独立性只针对本次遮挡研究，早期光照研究可能使用过同一照片。整批模型推理和核查均用 CPU。先对照旧开发样本逐值核验低内存模式的输出。以下为首次完整实验顺序，已有锁的目录不重复选型或评分。

```powershell
& $python -B -X utf8 Apollo/training/pyrois_review_data.py $research
if ($LASTEXITCODE) { throw 'Check the RGB screen' }
# 使用从 RGB 观察得到、原始顺序固定的私有 labels.json
& $python -B -X utf8 Apollo/training/pyrois_review_capture.py $research
if ($LASTEXITCODE) { throw 'Check the capture' }
& $python -B -X utf8 Apollo/training/pyrois_review_disjoint.py $research
if ($LASTEXITCODE) { throw 'Check sample isolation' }
& $python -B -X utf8 Apollo/training/pyrois_review_audit.py $research develop
if ($LASTEXITCODE) { throw 'Check the development lock' }
& $python -B -X utf8 Apollo/training/pyrois_review_audit.py $research confirm
```

[输入脚本](pyrois_review_data.py)锁定裁剪和清单顺序。[采集脚本](pyrois_review_capture.py)对照 RGB 标注摘要及候选像素，再保存本机中间结果。无原始目检记录时只能重新开展独立研究。公开[测试](../tests/test_pyrois_review.py)核查合成输入的行为、摘要、判定式、分母和逐轮留出选择。
