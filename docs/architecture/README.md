# OysterLightLab 技术路线图

[返回安装教程](../../README.md) · [三维打光](../../3DLight/README.md) · [语义绘光](../../LightPaint/README.md) · [复现训练](../../LightPaint/training/README.md)

## 一张照片如何得到可修改的光层

[![OysterLightLab 标志关系图](01-logo-relations-a5ba2eb8.png)](01-logo-relations.svg)

假设人物站在冷色街道上，身后有暖色橱窗。你希望金发边缘吃到一点暖光，手指仍然压在地面上。可以用[阴天外景示例](../../LightPaint/examples/studies/01-overcast-rim.3dlight.json)起步，再按实际光源调整方位。

1. **LuminPlanet 定义光。** 选灯，给出水平角、垂直角、距离、强度与发光面。导出的 `OysterLightLab/3DLight/1` 还包括灯具的光照效果描述、光质、场景效果及可选电影光感。它描述摄影意图，仍需要结合照片确定具体受光位置。
2. **Ag*Picasso* 读取画面。** 用户选择 Photoshop 文档，面板通过本机 MCP 得到合并预览，长边最多 1,800 像素。选区参与本地范围限制。文档身份和历史状态用于写入前确认。完整 PSD 留在本机。
3. **Yggdrasil 提供检查依据。** 匹配人像模式时，本地模型读取画面分布，给出可参考的区间和注意事项。经验库另行提供已验证的问题与改法。有效建议随生成请求发送。面板标注 **Guided by Yggdrasil** 时，说明当前生成已获得本地模型参考。
4. **Astra 规划图层与笔触。** 模型根据原片、指令和可选布光安排图层。比如让橱窗反光落在朝向窗户的一侧发束，遇到遮挡就停。它按画面选择调整工具、填充色、混合模式、区域、渐变或笔触，并给出取样点。相机视角的左上角为原点，坐标 0–1,000 对应画面宽高，半径与羽化按短边计算。
5. **本机检查并由用户决定是否写入。** [paint.js](../../LightPaint/paint.js) 把笔触转为蒙版。用 [review.js](../../LightPaint/review.js) 比较绘制前后相同位置，按住分隔线观察。打开眼睛开关逐层看效果。用户确认后，本机再次检查文档，根据方案在新组里创建调整层、填充层和蒙版。另存为保留图层的 PSD 或 PSB 后即可继续编辑。

## Apollo 的四匹日马

[![Apollo 四匹日马各自的任务、模型和输出](04-apollo.png)](04-apollo.svg)

四个名字来自[奥维德《变形记》第二卷](https://www.theoi.com/Text/OvidMetamorphoses2.html)中太阳神的车马。四组共享同一张照片的坐标，七个基础模型各司其职。

| 任务组 | 在图中找什么 | 画光时怎样使用 |
| --- | --- | --- |
| [Eous](../../Apollo/assets/eous.svg) · 场景与物体 | 人物、地面、天空、窗户和物体实例 | 为不同物体分配编号，让窗外的光停在窗框边缘 |
| [Aethon](../../Apollo/assets/aethon.svg) · 人体与服饰 | 头发、手脚、上衣、裙裤、鞋和配饰 | 给发梢加边光时排除手和衣物 |
| [Pyrois](../../Apollo/assets/pyrois.svg) · 面部与五官 | 可见脸部、眼眉、鼻、嘴唇和皮肤 | 在面颊加光时保留眼窝阴影与唇色 |
| [Phlegon](../../Apollo/assets/phlegon.svg) · 表面材质 | 物体内的布料、玻璃、金属等候选材质 | 检查反射范围和亮度，先核对不确定的材质 |

人物和五官分析会按画面内容启用。图片看不见的表面、深度和实际灯位仍需要结合原片判断。四组的品牌名、标志和基础模型对应关系保存在 [families.json](../../Apollo/families.json)。

## 全图分割与局部细化

[![全图识别保持物体归属，重叠分块补充细节，最后核对蒙版](06-apollo-detail.png)](06-apollo-detail.svg)

1. 在「区域标注」里选择分割精度。**自动**在原图大于预览时读取本机原像素。**全图精细**对整幅图使用重叠分块。**快速预览**适合先尝试构图和灯位。
2. 先看全图。Apollo 给人、衣物、前景和背景物体分配编号。随后按原图坐标切出重叠区域，分别检查物体轮廓、人物部位与表面材质。大图还会用较宽的视野检查跨块对象。
3. 同一像素可能被多块覆盖。融合时中心区域的判断权重较高，局部类别与全图归属一起决定如何修正。局部检出的新对象可能误判，要在绘制前核对。分块覆盖整张图，网格线只用于示意。
4. 选择受光区与保护区，放大检查发丝交叠、皮肤和首饰的交界、窗框、布料与玻璃。Ag*Picasso* 在本机按原图坐标生成蒙版，限制每一层的绘光范围。预览或单块判断有误时，请先修正区域或局部擦回，再写入 Photoshop。

原像素用于本机分割和蒙版。请求 Astra 规划图层时使用预览和区域摘要。主动请求局部精修时，还会发送对应范围的原片、试画和蒙版小图。图中人物为流程示意。

## 从灯位到可编辑图层

[![用左侧窗光解释方向、色调、原图蒙版、校样和复核](07-editable-light.png)](07-editable-light.svg)

试着给平光人像补一扇左上方的窗。先看鼻影、眼神光和下巴投影，判断原来的光是否允许这个方向。导入大柔光箱灯位时，Astra 会同时参考照片、文字和启用的区域信息。一个光源可以拆成多个图层，多盏灯也可以共用一次调整。

1. **调明暗。** 让朝窗的颧骨略亮，靠耳侧逐渐暗下来。先用曲线轻抬中间调，保留眼白、鼻尖、白色衣料的高光。需要加强立体感时，另建一层压暗背光侧。分别开关两层，检查面部轮廓。
2. **调颜色。** 只有朝窗的一面需要偏暖时，把色彩平衡限制到受光区。唇色变淡先看局部蒙版。出现偏色时先关掉颜色层，对比明度层是否已经足够。
3. **定范围。** 用渐变控制大面积衰减，叠加局部笔触画出曲面的起伏。把遮挡物从蒙版中擦回。放大到 100% 检查眼睫、额发和手指边缘，查看有无亮边或涂抹。
4. **看实际合成。** 点「PS 全图校样」，在临时副本上按原尺寸生成图层和蒙版。面板收到原尺寸扫描结果和缩小的 Photoshop 合成图。单独检查边缘时用「精修」查看原图局部。调整参数后，重新校样再比较。
5. **决定是否写入。** 你可以直接手调，也可以点「Astra 复核」提交原片和校样概览、原尺寸读数与图层信息。复核可返回零到五项建议，新增层最多两层且复用现有蒙版。采纳建议后仍可撤销。确认最终方案再写入，另存 PSD 或 PSB。

[跟练阴天人像](../../LightPaint/guide/lighting-workflow.md) · [笔触和渐变](../../LightPaint/precision.js) · [调整层参数](../../LightPaint/adjustments.js) · [Photoshop 执行端](../../LightPaint/lib/adjustments.jsx) · [复核范围](../../LightPaint/lib/critique.js)

## 原尺寸测量与逐层复核

[![原尺寸读数与合成概览的用途和限制](08-native-proof.png)](08-native-proof.svg)

1. **从副本读取。** Photoshop 先后提供相同构图的原片与绘光合成。按原尺寸逐行比较，最后才缩小。面板「复盘与经验」显示测量宽高。16 位文档仍用 16 位蒙版，测量使用 8 位 RGB。亮端触顶、暗端归零各自按像素计数。读数受颜色配置与量化影响。
2. **找出改变太大的位置。** 例如皮肤变平时，除了检查近白，还要检查脸颊取样的明暗起伏。缩放可能移走细亮线，也可能产生过冲。一轮人像试验里，缩小后测到 1179 个像素新增通道归零、36 个新增通道触顶。按 2350 × 3525 原尺寸核对时，两项都是 0。两种尺寸的像素计数不可直接换算。
3. **定位图层。** 本地保持笔触、蒙版与顺序不变，每次在预览中暂去一层，估计取样点的变化。整组预览和 PS 对不上时会放弃相关推断。用眼睛图标关开图层可以核对。取样范围足够且只有局部变差时，优先修改蒙版。
4. **有选择地复核。** 发送给 Astra 的是合成概览和测量摘要。默认锁定明度窗口。单独允许后，只有符合条件的图层能微调四个端点和高光保护，每个端点最多挪动 18 级，高光保护最多改 20 个百分点。改后再校样，确认后写入。

[原尺寸读取](../../LightPaint/lib/png.js) · [测量](../../LightPaint/review.js) · [逐层估计](../../LightPaint/lib/layer-impact.js) · [边界测试](../../LightPaint/tests/native-review.test.js)

## Yggdrasil 的四个分支

[![世界树的四个分支及实拍光位对照](05-light-study.png)](05-light-study.svg)

图上只计入拟合用的照片、区域或场景。Sif 使用了 4,213 张 COS 照片中的面部测量，另有 72 张艺术人像补充。Thor 按背景区域计数，一张照片可提供多种物体。Loki 使用 822 个训练场景，另留出 163 个验证场景和 30 个测试场景。

下方示例取自 [MIT Multi-Illumination Dataset](https://projects.csail.mit.edu/illumination/)，作者为 Lukas Murmann、Michael Gharbi、Miika Aittala 和 Fredo Durand，ICCV 2019，CC BY。我们裁切了 `elm_1floor_bathroom6` 的第 08、22 号灯位，并把原材质标注重绘为金色的织物和蓝色的金属。算法对每个采样点先扣除该灯位的场景中位亮度，再计算 25 个灯位的第 90 与第 10 百分位之差，最后取同类材质所有采样点的中位数。图中的数字只描述这间房的这次测量。

| 标志 | 工作 | 设计取意 |
| --- | --- | --- |
| [Odin](../../LightPaint/assets/yggdrasil/odin.svg) · 奥丁 | 全图光感 | 靛蓝的长矛穿过眼睛。汇总画面各处的明暗、反差和冷暖。 |
| [Sif](../../LightPaint/assets/yggdrasil/sif.svg) · 希芙 | 人像受光 | 金发化为剑锋，衬出侧脸。关注亮面、眼窝与颈侧的过渡。 |
| [Thor](../../LightPaint/assets/yggdrasil/thor.svg) · 索尔 | 背景物体 | 红色战锤里有山脊和电蓝光点。观察地面、墙体、天空等与主体的层次。 |
| [Loki](../../LightPaint/assets/yggdrasil/loki.svg) · 洛基 | 材质响应 | 翡翠绿的曲刃与切面晶体。关注光位改变时亮斑的范围与变化。 |

这些是项目对世界树的四个分支命名。[《散文埃达》](https://en.wikisource.org/wiki/The_Prose_Edda_%281916_translation_by_Arthur_Gilchrist_Brodeur%29/Gylfaginning)和[《格里姆尼尔之歌》](https://www.voluspa.org/literal/grimnismal.htm)中没有找到四条主枝的一组固定名称。

[《诗语法》](https://en.wikisource.org/wiki/The_Prose_Edda_%281916_translation_by_Arthur_Gilchrist_Brodeur%29/Sk%C3%A1ldskaparm%C3%A1l)记述了奥丁的长矛 Gungnir、索尔的战锤 Mjölnir 和希芙的金发。希芙在[《洛基的争辩》](https://www.voluspa.org/literal/lokasenna.htm)中举杯调解。希芙的剑是本项目设计的金发意象。洛基的曲刃从[《菲约尔斯维之歌》第 25、26 节](https://ora.ox.ac.uk/objects/uuid%3A0dba033f-529a-4d94-a57b-07169380deca/files/dws859g355#page=96)所述的 Lævateinn 取意，形状与配色均为项目设计。

## 模型和个人复盘各自保存什么

[![训练流程](02-training.png)](02-training.svg)

训练图上的箭头分成两路。同一张照片能测到全图明暗，却可能因为头盔、遮脸或多人构图而缺少可用面部位置。图中面部样本包含在训练样本里，两组数量不能相加。

| 数据 | 在哪一刻变化 | 换机要带的文件 |
| --- | --- | --- |
| Yggdrasil 的统计参考 | 在本地重跑拟合、验证通过并替换模型后变化 | 完整保留 [assets](../../LightPaint/assets) 中各分支的数值文件，以及同一版本的 [lib](../../LightPaint/lib) |
| 自己保存的经验、自动复测计数和开关 | 点击保存或完成满足条件的下一轮复测 | 在「复盘与经验」中导出与导入经验 JSON |
| 某一张照片的图层和蒙版参数 | 生成、调整后手动导出 | AgPicasso 方案 JSON 和同一构图的原图，或已经写入的 PSD |
| 三维灯位 | 在 LuminPlanet 里调整并导出 | 3D 场景 JSON |

**如何判断复测可信。** 同一面部高度对着一盏灯，换个姿势就可能被刘海挡住。复测要保持原片、灯位、选区和指令一致，先核对取样点再改一次性反馈。对局部火光，近端地面、稍远地面和被遮挡处要分别看。只读火心或一个远端区域容易误判。自动比较只给出风险变化，最终要看原尺寸结果。

## 首轮如何筛选全图与面部模型

[![最初的候选模型比较](03-validation.png)](03-validation.svg)

这张图固定展示首批 **2,701 张**数据的实验。在同一作者划分下尝试随机森林、岭回归、冻结的视觉特征配合岭回归、极端随机树、多层感知机、LightGBM 和直方图梯度提升。全图参考采用梯度提升树，面部继续使用多输出随机森林。可查看[原始对照](../../LightPaint/training/benchmark-v1.json)和[首轮外部检查](../../LightPaint/training/validation-v11.json)。

后续扩样增加了镜像和裁切近重复检查，并统一浏览器与 Python 的取样位置。新一轮报告单独记录[当前版本](../../LightPaint/training/portrait-validation.json)。同一批测试图被反复检查，不能当成每次都重新盲测。全图输入和目标还来自同一张照片，统计误差下降无法证明绘光更自然。尤其是脸、玻璃和盔甲，需要看不同照片下的原片对照。

## 给接手的开发者

- 改光照参数，先查 [light.js](../../3DLight/light.js) 与 [optics.js](../../3DLight/optics.js)。导出字段必须在导入后仍能解释。
- 改笔触、混合模式或保护范围，优先使用 [precision.js](../../LightPaint/precision.js)、[paint.js](../../LightPaint/paint.js) 和 [Photoshop 写入端](../../LightPaint/lib/photoshop.jsx) 的同一套坐标约定。生成结果只作为数据处理。
- 改复盘规则时，同步检查 [experience.js](../../LightPaint/lib/experience.js)、[取样测试](../../LightPaint/tests/review.test.js) 以及[无账号浏览器测试](../../LightPaint/tests/browser.js)。
- 发布模型时，检查模型、向量测试、验证报告的版本一致，核对第二张图的训练、验证和测试数。首轮对照图保留历史数字。图片不应包含真实用户的照片或本机路径。

## 图标和出处

[LuminPlanet](../../3DLight/luminplanet.svg) 让三颗光源环绕同一个球体。[Ag*Picasso*](../../LightPaint/assets/agpicasso.svg) 用一笔线描表现人像，灵感来自 [Gjon Mili 拍摄的光绘](https://artsandculture.google.com/story/PgXRm8J028B8KQ)。[Yggdrasil](../../LightPaint/assets/yggdrasil.svg) 取意于[北欧神话的世界树](https://www.getty.edu/cona/CONAIconographyRecord.aspx?iconid=901000103)。项目小牡蛎沿用原有标志。

流程图使用独立绘制的节点与连线。图形组织参考 [Exposure 的照片处理流程](https://people.csail.mit.edu/hehaodele/projects/TOG18-exposure/paper.pdf#page=4)和 [MapReduce 的分工示意](https://www.usenix.org/legacy/events/osdi04/tech/full_papers/dean/dean.pdf#page=3)。总图使用 [OpenAI 官方 Blossom 标志](https://openai.com/brand/)指明 [GPT-6.3 Astra](https://developers.openai.com/api/docs/models/gpt-6.3-astra) 的提供方。训练图中的 scikit-learn 标志仅用于说明对应组件。
