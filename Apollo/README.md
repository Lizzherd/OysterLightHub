# Apollo · 区域、部位与材质

Apollo 在本机分析一张照片，把可见物体、人体部位和材质候选放回同一张画布。Ag*Picasso* 可以把任何光层约束在所选区域内。比如在人像侧面补暖光时只选头发和外套，把贴着头发的手、眼睛和前景纱帘设成保护区。

[![四路视觉模型识别并融合区域](../docs/architecture/04-apollo.png)](../docs/architecture/04-apollo.svg)

## 第一次安装

1. 使用 Windows 64 位。安装脚本默认使用 Python 3.12 和 pip，可以使用现有的 Codex Python 环境。没有 Python 时先安装 Python 3.12 并启用 Python 启动器。
2. 双击 [Install.cmd](Install.cmd)。安装器将运行依赖和七个基础模型写入当前账号的 `%LOCALAPPDATA%\OysterLightLab\Apollo`。模型由 [models.json](models.json) 记录地址、版本、长度和 SHA-256。首次下载需要网络和额外的包安装空间。再次安装会复用校验通过的模型。
3. 看到七个模型通过校验后启动 [AgPicasso](../LightPaint/README.md)，已打开时刷新页面。在右侧「区域标注」确认 Apollo 可用。只测试分割可以直接用下面的命令行，无需 Photoshop 或 Astra 账号。
4. 需要显卡时，先完成上面的基础安装，再在项目根目录运行适合本机的一条加速命令。每个加速环境单独安装，可继续使用 CPU。具体版本、实测和显存不足的做法见[加速与复现](../LightPaint/training/ACCELERATION.md)。

```powershell
py -3.12 -B -X utf8 Apollo/install.py --verify
py -3.12 -B -X utf8 Apollo/install_accelerator.py cuda
# 使用 DirectML 的设备只需安装对应后端
py -3.12 -B -X utf8 Apollo/install_accelerator.py directml
```

当 Photoshop 已打开大文件、系统内存紧张时，可先在 PowerShell 中运行 `$env:OYSTER_APOLLO_LOW_MEMORY = "1"`，再从同一窗口启动服务。此模式在 CPU 推理结束后释放中间缓存，适合多模型长时间驻留。禁用缓存可能增加反复分配时间。设为 `"0"` 后重启服务可恢复原有策略。

从 PowerShell 启动时，可在当前窗口设置 `$env:OYSTER_PYTHON` 指定 Python 可执行文件的绝对路径。安装、校验和运行必须指向同一套 Python 和模型目录。通过 `OYSTER_APOLLO_HOME` 修改模型目录后，需要在新位置重新校验。已装好依赖的环境可用 `install.py --models-only` 单独下载模型。

## 如何检查一张照片

1. 从 Photoshop 读取 RGB 照片，或在 Ag*Picasso* 打开一张本机照片。后者只供预览。启用「区域标注」，首次加载较慢时先等到显示区域数。
2. 选择分割精度。**自动**为默认，原图长边超过 1,800 像素时读取本机原图分块。**全图精细**也会对小图执行精细检查。**快速预览**只给长边最多 1,800 像素的全图。大图先用快速预览试光，需要发丝、细框或远处小物体时再选精细。已有图层或撤销记录依赖当前编号时，切换将推迟到下一张照片。
3. 点开「区域标注」。点击物体、部位、材质三种视图中的区域。先确认主要人物，再看眼睛、唇、头发、手和遮挡物，最后核对背景的窗框、地面和反光物。区域名或材质有误时，修改并点「确认标注」。改名只修正语义，边界仍由蒙版决定。
4. 选择光层，用「仅绘制」选择受光面。「绘制区内羽化」向所选区域内部柔化轮廓。用「保护」选中遮挡光线的物体，「保护区羽化」只向外过渡。两者分别设置，保护优先。短边 4000 像素时，5‰ 约为 20 像素。细小首饰和眼睑可从更小的值开始。
   - 若已选部位内部有小块漏标，可试「补齐部位内的小空洞」。它只影响当前层，对同一物体、同一材质、被一个选中部位完全包围的未标注小区域生效。默认关闭。检查 100% 蒙版，尤其是眼周与发丝间隙。
5. 在 Ag*Picasso* 查看当前蒙版，打开「精修」检查局部原像素。缺失的轮廓需要小范围扣回或画入。确认前先做全图校样。将需要保留图层的文件另存为 PSD。

[![全图先确定物体归属，再通过原像素分块检查细节](../docs/architecture/06-apollo-detail.png)](../docs/architecture/06-apollo-detail.svg)

### 四组七个基础模型

| 组件 | 模型与来源 | 能判断什么 | 注意事项 |
| --- | --- | --- | --- |
| Eous | [SegFormer-B2 ADE20K](https://huggingface.co/Xenova/segformer-b2-finetuned-ade-512-512) 和 [RF-DETR Seg Nano](https://huggingface.co/imagingforgood/rfdetr-seg-nano-coco-onnx) | 场景表面、人物与常见物体实例 | 小道具、特殊武器、镜中倒影可能合并 |
| Aethon | [FASHN Human Parser](https://huggingface.co/faisal-shohag/fashn-human-parser-onnx) 和 [SegFormer Clothes](https://huggingface.co/Xenova/segformer_b2_clothes) | 服饰、头发、肢体、手足、鞋与配饰 | 手足来自人体解析，手指和珠饰没有逐件识别保证 |
| Pyrois | [YuNet 定位](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) 和 [BiSeNet 人脸解析](https://github.com/yakhyo/face-parsing) | 面部、眼眉、唇鼻、耳部等可见范围 | 眼镜、面纱、浓妆和面部遮挡需重点看 |
| Phlegon | [Apple DMS46](https://github.com/apple-aiml-research/ml-dms-dataset) | 候选材质与区域份额，提示玻璃、金属、布料等可能的反射差异 | 材质分类不测粗糙度、折射率或真实光源方向 |

以上组件提供二维候选区域。前后遮挡、真实几何、同色边界和投影归属仍需结合原片判断。没有证据的像素可保持未标注。模型来源各自规定许可范围，本项目不随仓库分发七套第三方权重。例如 [FASHN 模型卡的使用条件](https://huggingface.co/faisal-shohag/fashn-human-parser-onnx#license)包含非商业限制。[Apple DMS 的说明](https://github.com/apple-aiml-research/ml-dms-dataset#data-license)分别列出数据、原始图片和模型的使用条款。

## 命令行与输出

在项目根目录执行。示例使用仓库内的练习图，结果放在本机临时目录。命令行接受 OpenCV 能解码的照片，建议先提供已按正常方向保存的 sRGB 图像。

```powershell
py -3.12 -B -X utf8 Apollo/segment.py --verify
py -3.12 -B -X utf8 Apollo/segment.py LightPaint/assets/studio.png "$env:TEMP\apollo-demo.json" --full
```

默认与自动模式一致。只解析缩小图加 `--overview-only`。要求纯基础模型加 `--no-adapters`。输入与输出须分开，目标 JSON 已存在时会被新结果覆盖。

| 字段 | 对调用方的意义 |
| --- | --- |
| `format` | `OysterLightLab/Apollo/1` |
| `width`、`height`、`mask` | 全图预览尺寸和 Base64 编码的 RGB PNG。红、绿、蓝分别表示物体编号、部位或子区域编号、材质编号。0 表示未指定。OpenCV 默认读取 BGR，需转换为 RGB |
| `native` | 仅精细模式。含实际尺寸及同通道定义的原图标签 PNG，坐标与预览不同 |
| `nodes` | 每个区域的 `id`、`parent`、名称、种类、包围盒、内部锚点、覆盖率、亮度分位数、候选材质及复核标记 |
| `materials` | 稳定的材质编号和键。面板可能隐藏与部位冲突或可信度低的建议 |
| `refinement` | 模式、分块数量、辅助视野、并发数、重叠面积、分歧像素、改动和局部候选。覆盖像素数表示处理范围，不能作为准确率 |
| `adapters`、`devices` | 本次启用的修正模块和实际推理设备。不同任务可以用不同设备 |
| `signature` | 本轮标签与编号的绑定信息。桥接后还会绑定照片摘要。换照片、缩放、编辑、模型或精度变化时请重新核对 |

区域框和锚点使用左上角为原点的 0–1,000 坐标，横纵分别按图宽图高换算。只在同一份标注内引用编号。不要把编号当跨照片的人物标识，也不要用平滑插值缩放类别图。

### 本地数据、模型请求和快照

[bridge.js](bridge.js) 通过本机进程的标准输入传递预览和必要的原图像素。Apollo 分割不需要云端请求。常规绘光请求包含预览与最多 96 个区域的摘要，不发送整个原图标签 PNG 或 Sif 定位点。用户单独发起局部精修时，界面另行说明发送的局部原片、合成和蒙版。主动发起全图复核时，发送原片预览和当前 Photoshop 校样。

普通方案适合继续使用同一解析结果。需要跨机器回放时，在「方案」中导出带分割快照的版本，保留原片和分层 PSD。快照含类别轮廓、材质候选、亮度等内容，可以泄露构图，请按照片资料保管。快照不带原图 RGB，不能代替照片或 PSD。重新载入时，[atlas.js](atlas.js) 会检查当前照片、尺寸和类别图。不匹配时不应用原编号。完整方案和快照请求上限 32 MB，快照部分另有大小限制。

## 给下一位开发者

- [segment.py](segment.py) 提供文件入口和常驻进程。[inference.py](inference.py) 载入基础模型，[regions.py](regions.py) 建立统一编号与父子关系。
- [tile_inference.py](tile_inference.py) 生成重叠窗口。大图默认单块 1,024 像素，相邻窗口至少重叠 256 像素。同一模型会话加锁，不同处理阶段可流水执行。输出按网格顺序消费，避免并发调度改变投票次序。
- [tile_votes.py](tile_votes.py) 让相同类别的证据累加，边缘权重较低。相邻编号永远不会通过求均值合成一个新编号。
- [tile_fusion.py](tile_fusion.py) 根据位置、父级归属、邻域和原像素颜色处理边界。长边超过 2,650 像素时加用较大视野。新候选保留复核标志。[face_views.py](face_views.py) 的居中人脸实验仅在 `OYSTER_APOLLO_FACE_VIEWS=1` 时启用。
- [panel.js](panel.js) 管理可视化与人工修正。[AgPicasso 原图渲染模块](../LightPaint/lib/native.js) 在每个输出块外保留羽化所需的邻域，边界只裁一次。
- 一次只比较一个实验开关。基础对照用 `OYSTER_APOLLO_BASELINE=1` 关闭适配器，居中人脸实验也应保持关闭。更改环境变量后重新启动服务。恢复默认用 `Remove-Item Env:变量名`。

| 研究方向 | 开关与默认行为 | 数据与报告 |
| --- | --- | --- |
| Eous | `OYSTER_EOUS_ADAPTER=1` 只用于经核验的小尺寸全图。默认关闭 | [Eous](training/EOUS.md) |
| Aethon | 支持的环境默认尝试 1.2.0，缺少有效资产时回退。可选 `OYSTER_AETHON_VERSION=1.0.0` | [融合](training/AETHON.md) · [1.2.0](training/AETHON-V12.md) |
| Pyrois | `OYSTER_PYROIS_VERSION=1.1.0-rc.1` 显式试验。因遮挡误分风险默认关闭 | [真实脸、渲染图和遮挡](training/PYROIS.md) |
| Phlegon | DMS46 始终执行。旧可信度校准器仅在 `OYSTER_PHLEGON_ADAPTER=1` 时执行 | [材质校准](training/PHLEGON.md) |

安装后运行离线单元测试的 PowerShell 示例。只在当前窗口设置模块搜索路径。

```powershell
$env:PYTHONPATH = "$env:LOCALAPPDATA\OysterLightLab\Apollo\runtime-3.12;Apollo"
$env:OYSTER_APOLLO_DEVICE = 'cpu'
py -3.12 -B -X utf8 -m unittest discover -s Apollo/tests
```
