# OysterLightLab · Ag*Picasso* 语义绘光

[AgPicasso.cmd](../AgPicasso.cmd) 与本目录的 `Start.cmd` 进入同一面板。源目录、接口与文件格式继续使用 `LightPaint`。

在 Photoshop 打开照片，用中文描述光线，或带入 [LuminPlanet 灯位](../3DLight/README.md)。GPT-6.3 Astra 根据照片和布光要求给出图层方案。先在左侧检查效果和蒙版，最后通过 Photoshop MCP 把可编辑图层写进目标文档。

[安装与启动](#安装与启动) · [跟练七层绘光](#跟练七层绘光) · [用自己的照片](#用自己的照片) · [接入三维灯位](#接入三维灯位) · [微调蒙版](#微调蒙版) · [方案与导出](#方案与导出) · [给接手的-agent](#给接手的-agent)

第一次用自己的照片，可以跟着 [人像绘光完整教程](guide/lighting-workflow.md) 练习。教程从检查原图光向开始，逐步演示分割、选层、曲线、取色、局部精修与 Photoshop 校样。

## 安装与启动

1. **保留完整目录。** 解压项目，保留并排的 `LightPaint`、`3DLight`、`Apollo`。布光导出来自 LuminPlanet。Apollo 目录提供面板与解析接口，若想进行本地分割，再按 [Apollo 安装与校验](../Apollo/README.md) 准备模型。
2. **在 Windows 双击 [Start.cmd](Start.cmd)。** 启动器会优先查找 Codex 桌面运行环境，也可使用本机 [Node.js](https://nodejs.org/zh-cn/download) 22.15 或更新版本。运行面板无需安装 npm 依赖。使用期间保留启动窗口。浏览器未自动打开时访问[本机面板](http://127.0.0.1:18464/)。不要直接双击 `index.html`。
3. **先看内置练习图。** 练习、手绘、导入方案和查看蒙版都可以离线进行。调用 Photoshop 还需要 [Python](https://www.python.org/downloads/windows/) 3.10+、Windows PowerShell 和支持 COM 的桌面版 Photoshop。启动器会优先查找本机 Codex 自带的 Python。
4. **连接 Photoshop。** 启动 Photoshop，在绘光面板点右上角设置，选择「测试 Photoshop 连接」。看到版本和文档数量即可。MCP 已随项目附带，无需编辑 Codex 或 ChatGPT 的全局 MCP 设置。
5. **生成自己的新方案。** 登录有 `gpt-6.3-astra` 权限的 Codex，点「GPT-6.3 Astra」查看连接方式。检测到程序还需要通过实际生成确认模型权限。生成需联网，可能消耗账号额度。使用 API 的方式见[模型与环境](#模型与环境)。

在 Photoshop 内也可以通过「文件 → 脚本 → 浏览」选择 [Open LightPaint.jsx](Open%20LightPaint.jsx) 打开同一启动器。用完先导出要保留的绘光方案，再在启动窗口按 `Ctrl+C` 停止。若已经有一个窗口在运行，重复启动会复用该服务。

## 跟练七层绘光

![绘光主界面，左侧对比原图和结果，右侧设置灯位与光层](guide/01-workspace.webp)

1. 打开后左上角应为「小牡蛎 · 练习图」，右边共 7 层。这里载入的是项目样片与一次实际生成的方案，每次打开都能复现。
2. 把中间白线从右拖到左。留意左侧壳沿的暖光、右侧细窄的蓝光和脚下投影。点上方「效果」可查看完整合成。
3. 点右边「左脸暖柔光」旁边的眼睛，比较开关效果。再点亮眼睛，点图层名，把不透明度从 32% 调到 20%，看受光面怎样变化。按 `Ctrl+Z` 撤销，也可点上方「还原当前方案」。
4. 点「写入 Photoshop」。确认出现的是「新建练习并写入」。它会新建独立文档，保留其他已打开的照片。等待进度结束，再切回 Photoshop。
5. 按 `F7` 打开「图层」，展开 `OysterLight · 绘光` 组。左边的纯色缩略图双击可改色，右边的蒙版缩略图可用黑白画笔修正。隐藏整个组即可与原图对比。刚写完时，在 Photoshop 中按一次 `Ctrl+Z` 可撤销整个写入。
6. 想保留所有图层时，使用「文件 → 另存为」保存 PSD。当前练习到这里为止，不需要重新请求模型。

![左侧为原始练习图，右侧为 Photoshop 实际渲染的七层合成](guide/02-comparison.webp)

## 用自己的照片

**先选对目标。** 在 Photoshop 把目标照片切到最前面，建议先用副本试一次。支持 RGB 每通道 8 位或 16 位。需要只照亮人物或产品时，在 Photoshop 先创建选区，再点击面板右上角「读取 Photoshop」。确认左上角的文件名、尺寸和画面。面板显示的是当前可见图层的合成结果，原来的图层仍在 Photoshop。

**把要求说具体。** 写清光源方向、色温倾向、发光面大小、照到哪里、避开哪里。可以点击「指令示例」选一条再编辑。

> 从左前上方模拟一扇大窗，暖白色柔光落在脸颊和肩上，鼻翼下方保留阴影。右后方只勾亮头发外缘。不要提亮黑色衣服、眼白和背景，保留桌面接触影。

**生成预览。** 点蓝色「生成绘光预览」或按 `Ctrl+Enter`。模型会收到长边最多 1800 像素的合成预览、文档尺寸、要求和选定的布光数据。原始 PSD、文件路径、分层数据和选区蒙版本身不会作为模型输入。即使勾选「仅在 Photoshop 选区内绘制」，模型看到的依然是整幅缩小的合成图，选区负责在本机限制实际范围。敏感照片可直接用「＋」手绘，或载入已有方案。

**检查光向。** 点击「方案说明」，核对每层照到哪里，逐层开关眼睛，优先检查遮挡边缘、五官、反射和接触影。点「取消」可停止等待本次生成。生成或取消期间原照片保持不变。改动指令或灯位后，已有图层仍显示之前的结果，需要再次生成才会更新。

**确认并写入。** 检查底部「整体强度」及选区开关，点「写入 Photoshop」，再次核对目标、层数与范围。完成后返回 Photoshop 检查高光有无剪裁、蒙版边缘是否合适。满意后自行保存。若在 Photoshop 改过画面、切换文档或改变选区，先导出绘光方案，再重新读取，以免写错位置。

## 复盘与经验

面板里的 **Yggdrasil** 是随项目安装的本地光照参考模型。当本轮生成实际采用模型建议时，按钮下方会出现 **Guided by Yggdrasil**。仅载入旧方案或跳过模型时不会显示。

想测试一张 COS 正片，建议从[阴天外景与暖轮廓](examples/studies/01-overcast-rim.3dlight.json)开始。需要更多光位时查看[八份灯位练习](examples/studies/README.md)。

1. **准备同一张原片。** 在 Photoshop 打开照片的副本，点「读取 Photoshop」。把练习 JSON 拖入画面。打开「复盘与经验 → 本轮检查」，在「下轮参考」选「人像」。自动选项根据指令、启用的灯名和已有面部取样点判断，只写灯位有时会进入通用模式。
2. **说清该保住什么。** 例如“右后暖光只落在发梢和肩甲上，刘海挡住的地方留暗，草地只给颈侧很轻的反光”。点「生成绘光预览」。进入复盘查看当前画面的测量值。全图统计来自当前预览，面部参考区间来自训练样本。取样点由 Astra 随方案提供，可能偏离目标，先看点的位置。
3. **按光路检查。** 比较受光处、被遮挡处和同材质较远处。检查皮肤与颈侧、发梢与窗框、手指与地面。面板会提示可能的过曝、肤色偏移、纹理损失、空蒙版、接触影压到物体或反射异常等。没有可信取样点时，相关检查会跳过。蒙版保护要在同一层擦除，单建一个擦除图层不会移除其他层的光。
4. **复测。** 保持同一份读取结果、原指令、灯位、选区开关、参考图开关和下轮参考。把“手指变灰，请只在地砖上压接触影”写入「下轮反馈」，回到画布再次生成。服务会在上一轮的同一组点上比较原始生成方案。若重新读取、重启或载入另一个方案，配对失效。手动微调可以看实时读数，自动复测计数针对生成时的预览。
5. **保留有用的修法。** 上轮风险消失且没有新增、残留或无法核验的风险，才累计一次改善。用过的修法仍然触发相同风险，累计一次未改善。改善多于未改善才会自动用于后续同类场景。你也可点「记为经验」保存问题、改法和验证结果，选择场景范围。主观效果要自己对照原片确认。最近记录最多显示 24 条。
6. **换机。** 用「导出经验」保存开关、个人经验和复测计数，到另一台电脑导入。导入会替换目标电脑上的设置与经验，建议先导出备份。模型随项目的 [portrait-model.json](assets/portrait-model.json) 一起复制，载入新版本后重启绘光服务。复测记录不会修改 Astra 的权重。一次绘光方案请另行导出，Photoshop 原尺寸结果请另存 PSD。

### 数据保存在什么地方

默认本机路径为 `%LOCALAPPDATA%\OysterLightLab\LightPaint`，可设置 `OYSTER_EXPERIENCE_DIR`。个人经验在 `experience.json`，逐轮摘要在 `trials.ndjson`。摘要不保存照片、文件名、原始指令、取样坐标或单次反馈。个人填写的验证备注会出现在经验导出文件里。绘光方案 JSON 另含原始要求、场景和笔触坐标。

生成时若开启经验，匹配的问题与改法、复测提示及启用的统计建议会发给模型。验证备注留在本机。一次性反馈即使关闭经验也会随下一次请求发送。「生成时参考经验」和「本机记录每轮指标与复测结果」分别控制引用和记录。关掉记录也会停止累积新计数。

[技术路线图](../docs/architecture/README.md) · [训练集、复现和误差解释](training/README.md)

## 接入三维灯位

### 用导出的 JSON 直接画光

1. 在 LuminPlanet 摆好灯，点蓝色「导出示意 JSON」，找到下载的 `OysterLightLab-3DLight.json`。第一次练习可直接使用[蓝调暮光三灯场景](../3DLight/examples/blue-hour.agent.json)。
2. 在 AgPicasso 读取 Photoshop 照片，或先用内置小牡蛎。把这个 JSON 拖进面板任意位置。也可以点「添加 3D 布光 → 导入场景 JSON」选择文件。
3. 右栏出现「JSON」和灯光列表。每行显示原编号、入射方向、灯色、设备、尺寸、软硬和亮度。点某行可进一步看水平角、垂直角、距离、覆盖范围和光照说明。亮度为零的光源会被忽略，其余灯保留原编号。
4. **不需要再粘贴提示词。** 文字框留空，点「按 3D 布光生成预览」即可。导入灯位时会清除初始练习指令，保留你写的要求。可以补充「只照产品，保护标签」等约束，明确的文字要求优先。
5. 检查生成结果。用灯旁的眼睛一次开关该光源的全部图层，或在下面单独微调。更改要求或切换灯位后，面板会提示重新生成。核对效果后再点「写入 Photoshop」。

![拖入三灯 JSON 后，显示主光尺寸、条形轮廓箱的两轴软硬和柔日光颜色，文字框可留空](guide/05-scene-input.webp)

电影光感只指导光线、色温、明暗和打光方式。默认只发送文字分析。安装[本地参考图库](../3DLight/README.md#本地参考图)后可选「同时发送 … 张本机电影光感参考图」。仅在确认可使用这些图片时勾选。导入的 JSON 不能指定外部参考图路径。

### 连续调整灯位

从绘光面板顶栏打开「3D 打光」，调好后点灯光页左下角「带回绘光」。若两个面板已分别启动，在绘光面板点「添加 3D 布光 → 读取 LuminPlanet 当前场景」，核对灯光页显示「已连接」。直接双击 `3DLight/index.html` 打开的离线版，使用上面的文件导入方式。

默认带回的是当时的灯位。需要边调边看参数时，勾选「跟随 3D 打光调整灯位」。此时会同步本机联动版的灯位与场景效果，回到绘光页后可以看到更新。**只有点生成才会调用模型，只有确认写入才会修改 Photoshop。** 取消勾选就固定当前参数。导入 JSON 或载入绘光方案也会退出跟随，防止本机灯位覆盖文件里的设置。

### 同一份三灯场景的两种用法

在小牡蛎练习图上拖入下列绘光方案，点「载入方案」就能复现结果，无需再次调用模型。一个光源可以照亮多个表面，图层数由实际绘制需求决定。

| 输入 | 这次实测的输出 |
|---|---|
| [只用三灯 JSON，文字留空](examples/blue-hour-json-only.lightpaint.json) | 8 层。主光分别照在正面、壳沿、壳内和台面。轮廓光分 2 层，日光补光分 2 层。点「光源1」的眼睛可同时对比 4 层 |
| [同一场景另加每灯一层的文字要求](examples/blue-hour.lightpaint.json) | 3 层。左前暖柔主光、右后壳缘亮带和右上冷日光各占一层 |

![载入八层方案后，三盏灯旁分别有眼睛开关，可逐灯比较](guide/06-scene-layers.webp)

<details>
<summary>查看额外指定每灯一层时的结果</summary>

![三盏灯分别对应三个柔光图层](guide/04-3dlight.webp)

</details>

## 分割与原尺寸精修

1. 读取原图前，启用「Apollo 区域标注」。分割精度默认「自动」，长边超过 1800 像素时会读取完整照片，先看整图，再分块细化人物和背景。「全图精细」要求原图，「快速预览」只在概览上解析。详见 [全图分割技术图](../docs/architecture/06-apollo-detail.png)。
2. 点区域标注，核对人物、背景和材质。逐层选择「仅绘制」和「保护」。绘制区向内羽化，保护区保持不画并向外过渡。补小空洞前，先放大确认它是漏标。透明物体、反光眼镜、手指和发丝需特别复核。
3. 生成后点「PS 全图校样」。AgPicasso 在副本中按原尺寸重放蒙版和原生图层，先统计原尺寸合成的通道触顶、归零、近白和取样变化，再返回概览。打开「复盘与经验」确认测量尺寸。读数统一使用 8 位 RGB。调整参数会使旧校样失效。需要复核肤色和遮挡时，点图层名后打开「精修」，选一个原片局部检查 100% 细节。
4. 局部可以手动试画，或点「让 Astra 精修此处」提供该局部的原片、合成和蒙版。点「采用到预览」才纳入方案。点「Astra 复核」则提供原片与 Photoshop 合成概览、原尺寸测量摘要和图层信息，模型可调整原层或借用相同蒙版增加最多两层。明度窗口的微调需另外勾选，默认关闭。建议可放弃、可采用、可撤销。
5. 仅在完成最终确认后「写入 Photoshop」。校样和复核不会替代这一步。

## 微调蒙版

![左脸暖柔光的蒙版，白色为受光区域，右侧调色和不透明度](guide/03-mask.webp)

| 操作 | 作用 |
|---|---|
| 点击图层名 | 展开用途、图层名、颜色、混合模式、明度范围和不透明度。上下箭头改变叠放顺序 |
| 「＋」或眼睛 | 新建一层手绘光，或暂时关闭一层。最多 12 层，隐藏和没有有效笔触的层不写入 |
| `M` 查看蒙版 | 白色表示作用强，黑色表示保护，灰色表示部分生效。再按一次返回 |
| `B` 画笔、`E` 橡皮 | 在选中图层增加或扣除范围。先调小「流量」反复叠加，避免突然出现光斑 |
| `G` 渐变 | 从作用最强处拖到消失处。可选线性、径向、对称或菱形。中点控制半强位置。切换画入和擦除可以叠加与扣回 |
| 蒙版精调 | 「原片」会把四段明度限制固定到蒙版。「下方合成」在 PS 用混合颜色带动态跟随下层。两项通道保护都从原片取值 |
| 实际生效范围 | 点「画面取点」，单击预览，查看笔触到整组强度的逐步衰减。数值表示当前层的估计权重 |
| `I` 原图取色 | 在选中层的「颜色范围」里限制或保护相似颜色。可采 6 色，调明度权重、色差容差和过渡 |
| `H` 或按住空格拖动 | 移动画面。滚轮或下方加减键缩放，双击复位。窄面板可使用 `Ctrl` 加滚轮 |
| `Ctrl+Z`、`Ctrl+Y` | 撤销、重做面板的图层调整。写入后回到 Photoshop 撤销真正的图层操作 |
| 仅在 Photoshop 选区内绘制 | 读取到选区后默认开启。保留选区原有羽化并为整个绘光组创建蒙版。取消勾选会允许在整张画布绘制 |

「绘制方式」可以选择纯色、明度与 RGB 曲线、色阶、曝光度、亮度/对比度、色彩平衡、色相/饱和度、自然饱和度、照片滤镜、分通道曲线、可选颜色、渐变映射。[工具与用法对照](guide/lighting-workflow.md) 里给出了实操建议。

「滤色」适合加亮，「正片叠底」适合投影，「柔光」适合保留纹理的明暗塑形，「线性减淡」适合细小高光。「亮部」「中间调」「暗部」按照原片的亮度限制蒙版，可以减少溢光。总强度控制整组，单层不透明度控制局部。

## 方案与导出

| 文件或操作 | 包含什么 | 如何恢复 |
|---|---|---|
| LuminPlanet「导出示意 JSON」 | `OysterLightLab/3DLight/1`，灯位、光学分析、环境和电影光感 | 直接拖入或点「添加 3D 布光 → 导入场景 JSON」，再生成 |
| AgPicasso「方案 → 导出绘光方案」 | `OysterLightLab/LightPaint/1`，尺寸、文字、灯位、图层和蒙版笔画。不含照片、参考图片或实际选区 | 在同一构图上「载入绘光方案」，不需要调用 Astra |
| 「方案 → 导出方案和分割快照」 | 额外附带区域轮廓与分割数据，可能较大，含敏感轮廓 | 在同一照片上恢复分割，校验签名后复用。普通导出没有该快照，需要兼容的标注 |
| 「方案 → 下载效果图」 | 当前效果的合成 PNG，最大长边 1800 像素 | 用于快速比较和交流 |
| 「写入 Photoshop」 | 原尺寸的组、填充层或原生调整层、独立图层蒙版及可选的组蒙版 | 在 Photoshop 另存 PSD。以后打开 PSD 即可修改 |

**注意配准。** 换构图、裁剪、移动主体或改变原片后，建议重新读取并生成。绑定 Apollo 的图层要求相同标注签名。浏览器使用快速预览。写入时按文档宽高分块重算蒙版，支持每通道 8 位及 16 位文档，最多 1.2 亿像素、最长边 30000 像素。蒙版精度与文档位深对应，原片的色域及明度采样来自 8 位合成图。预览、色彩配置与实际合成之间可能有偏差，请以 Photoshop 校样和最终图层为准。

## 模型与环境

默认优先从本机 [Codex 非交互模式](https://developers.openai.com/codex/noninteractive/) 调用 [GPT-6.3 Astra](https://developers.openai.com/api/docs/guides/latest-model/gpt-6.3-astra.md)，使用一次性任务、只读环境和结构化输出。模型仅需返回经过约束的图层数据。面板不会把模型输出当脚本运行。

| 可选环境变量 | 用途 |
|---|---|
| `OYSTER_CODEX`、`OYSTER_PYTHON` | 指向可执行文件的完整路径。通常由启动器自动找到 |
| `OYSTER_ASTRA_PROVIDER=api` | 使用 OpenAI Responses API。需在本机配置 `OPENAI_API_KEY`，不要写进项目、网页或方案 JSON |
| `OYSTER_PAINT_PORT`、`OYSTER_LIGHT_PORT` | 本机绘光与布光端口，默认分别为 `18464` 和 `18463`。调整后请重启相关面板 |
| `OYSTER_HEADLESS=1` | 启动服务时不自动打开浏览器 |

可在项目根目录运行 `node LightPaint/server.js --open`。仅绑定本机回环地址。项目在临时目录处理预览和蒙版，在操作结束后清理。当前预览保留在内存供调整使用，成功写入、回到练习图或关闭服务会释放它。切换照片前先导出想保留的方案。

### 可选的 Photoshop 停靠面板

在支持面板 WebView 的 Photoshop 环境中，先启动本机服务，再在 Adobe UXP Developer Tool 用「Add Plugin」添加 [uxp/manifest.json](uxp/manifest.json)，点「Load」，在 Photoshop 的插件菜单打开「OysterLightLab · 语义绘光」。开发版面板仅加载 `http://127.0.0.1:18464`，不需要额外文件权限。修改端口时需同步更新清单与 [panel.js](uxp/panel.js)。详见 [Adobe WebView 文档](https://developer.adobe.com/photoshop/uxp/2022/uxp-api/reference-js/global-members/html-elements/html-web-view-element)。此入口仍需在安装开发工具的环境验证。浏览器版已经可以直接控制 Photoshop。

### 常见问题

| 现象 | 处理方式 |
|---|---|
| 页面提示连接已过期 | 保留必要方案。先启动服务，再刷新面板。若换了本机端口，按启动窗口给出的地址访问 |
| 找不到 Photoshop 或无法响应 | 打开 Photoshop 并关闭「另存为」等对话框。在设置里测试连接，确认 Python 可用。写入超时后先检查图层组，再决定是否重试 |
| 生成报模型权限或登录问题 | 检查本机 Codex 登录、CLI 版本和 Astra 访问权限。备用 API 使用独立的账号配置 |
| 写入按钮是灰色 | 需要至少一层可见、非空、强度大于零且与选区相交的图层。写入成功后要重新读取，避免写重 |
| 提示文档或选区改变 | 保留方案，重新读取 Photoshop，再核对构图并载入。多个窗口共用当前文档预览，后一次读取会让旧预览过期 |
| 想保留原图 | 写入时新建独立绘光组，源文件不会自动保存。隐藏组可比较，撤销或删除该组可恢复原图 |

## 给接手的 Agent

优先阅读 [LuminPlanet 的输入与导出说明](../3DLight/README.md#给接手的-agent)、[三灯绘光方案](examples/blue-hour.lightpaint.json)、[图层模型与蒙版渲染](paint.js)。原片是空间和材质依据，灯位定义照明意图。只把光照信息应用到原片，保留其内容、背景与固有色。

| 阶段 | 代码 | 约定 |
|---|---|---|
| 本机 UI 和会话 | [app.js](app.js)、[server.js](server.js) | 本机页面通过 `GET /api/init` 获取本次连接信息。写操作仅接受本机同源 JSON 和 `X-Oyster-Paint` 请求头 |
| 读图 | [lib/photoshop.js](lib/photoshop.js)、[lib/png.js](lib/png.js) | `POST /api/capture` 返回文档描述、快照标识、去除附带元数据的合成预览及可选的选区。单次服务仅保存最新快照 |
| 读灯 | [3DLight/optics.js](../3DLight/optics.js) | `POST /api/scene` 传入 `scene` 或读取联动服务。可传 `since` 复用未变化的场景。根据本地目录重建光学描述，过滤关闭的灯，保留原光源编号 |
| 模型 | [lib/astra.js](lib/astra.js) | `POST /api/generate` 使用 `token`、`id`、`message`、可选 `scene`、`clip`、`useReferences`。取消时向 `/api/cancel` 传相同的 `id`。模型不接收 Photoshop 执行接口 |
| 图层 | [paint.js](paint.js) | `schema` 约束模型输出，`validate` 检查枚举、尺寸、笔画复杂度和颜色。预览及写入共享 `mask`。仅当图层与有效范围重叠时才写入 |
| 复盘 | [review.js](review.js)、[lib/experience.js](lib/experience.js)、[lib/portrait.js](lib/portrait.js) | 生成时可传 `scope`、`feedback`、同快照的 `previousTrial`。生成结果附 `trial`、`recorded`、`warning`、`portraitStudy`。`POST /api/experience` 读取本机经验，`POST /api/experience/save` 需携带读取的 `revision` 和待保存的 `profile`。两者都需 `X-Oyster-Paint` 请求头 |
| 原尺寸蒙版 | [precision.js](precision.js)、[lib/native.js](lib/native.js)、[adjustments.js](adjustments.js) | 在同一个文档坐标系分块计算笔触、曝光保护、色域、局部补画和 Apollo 限制。选区独立用作组蒙版 |
| 区域标注 | [Apollo/bridge.js](../Apollo/bridge.js)、[Apollo/atlas.js](../Apollo/atlas.js) | `POST /api/segment` 接收快照与精度。归档与还原使用 `/api/archive` 和 `/api/restore` |
| 取样与逐层分析 | [review.js](review.js)、[lib/png.js](lib/png.js)、[lib/layer-impact.js](lib/layer-impact.js) | 原尺寸统计由 PS 合成计算。单独去掉一层的影响由快速预览估计，只在取样与 PS 足够接近时提供参考 |
| 灯位解读 | [lib/light-response.js](lib/light-response.js) | 结合相机方向核对受光、遮挡和材料反应 |
| 校样与复核 | [lib/proof.js](lib/proof.js)、[lib/critique.js](lib/critique.js)、[lib/techniques.js](lib/techniques.js) | `/api/proof` 局部校样，`/api/overview` 整图校样。模型请求使用 `/api/refine` 和 `/api/critique`，都需要明确确认 |
| 写入 | [lib/ps-client.js](lib/ps-client.js)、[lib/photoshop.jsx](lib/photoshop.jsx) | 由用户明确确认后，`POST /api/apply` 携带 `confirm`、`token`、`plan`、`gain`、`clip`。核对文档 ID、历史记录、尺寸、位深和选区。整组共用一条历史操作，中途失败尝试回滚 |

- 传入灯位时，`message` 可以为空。Astra 会收到归一化后的设备设置、灯位、光距与单位、光源尺寸、软硬、光照效果描述、开启的环境参数和电影光感。照片用于定位实际场景。参考图默认不随 JSON 发送。
- `plan.layers` 从底到顶排列。UI 列表把最上方图层放在第一行。`source` 按原场景从 1 编号，0 表示独立效果。写入 Photoshop 时带编号的图层名称会加上「光源N · 」前缀。`selected` 只是 LuminPlanet 的当前编辑索引，从 0 开始。
- `plan.probes` 是可选圆形取样点。每个 `role` 最多一个，位置与半径同笔触单位。可见接触处保留主体表面，近、远反射点只在同一朝向和材质的漫反射面上比较。取样点只作检查，不写入图片。旧版方案没有此字段仍可载入。
- 每层的 `purpose` 描述受光范围或保护目的。`color` 为 `#RRGGBB`。`opacity`、`gain` 和区域 `flow` 都是百分数。`blend` 和 `tones` 使用 [paint.js](paint.js) 枚举。`pendingInput` 为真时说明最近修改的指令尚未用于当前预览。
- `regions` 按顺序累积。`paint` 添加，`erase` 扣除。`ellipse` 用包围盒两角，`polygon` 用闭合轮廓，`stroke` 用连续笔触。`x`、`y` 分别按宽、高归一到 0 至 1000，原点为左上角。`radius`、`feather` 为图像短边的千分数。
- `brush` 逐点给 `radius`、`flow`、右侧 `feather` 和左侧 `featherLeft`。局部修正记录在 `patches`，`box` 是原图窗口，笔触坐标相对该窗口，`after` 是在第几条整图笔触之后插入。旧存档省略时排在当时所有常规笔触之后。
- `gradient` 仅有两个端点和 `style`、`flow`、`midpoint`、`smoothness`。可选 `colorRange` 将原片色差转成选色或保护系数。所有限制只能收窄已画蒙版。
- `finish` 定义曲线、亮度范围、沿边收敛和亮部保护。`rangeSource` 省略时为 `original`，设成 `underlying` 仅让四个端点动态跟随下层。`clipGuard` 和 `shadowGuard` 为可选布尔值。`areas` 里的 `targetFeather` 与 `fillGaps` 控制绘制区内羽化和小空洞。`adjustment` 定义额外原生调整工具，同一层不能同时有非空曲线和第二种调整。图层的 `supports` 可列出共同参与照明的其他有效光源。
- 写入前按文档原始像素尺寸重新计算蒙版。图层可以在 Photoshop 里继续调节。选区保持原尺寸并用作组蒙版，只应用一次。
- 本机的 Photoshop MCP 是 [kiki348/photoshop-beta-control](https://github.com/kiki348/photoshop-beta-control)，固定版本和 MIT 许可见[上游记录](vendor/photoshop-beta-control/UPSTREAM.md)。通过 stdio 调用 `photoshop_run_jsx`，只执行项目内固定模板。与负责摆灯的 [LuminPlanet MCP](../3DLight/mcp.js) 各自独立。

### 双人取样

复核合照时，可把两个面颊取样点分别放在两位主角脸上。Apollo 能在至少 90% 的圆形取样范围确认归属且两个取样点属于不同人物时，面板会用本轮临时编号区分人物。过亮检查采用两个取样中较大的提亮量，颈部只和同一个人的面颊比较。这些编号只在本次读数中有效。遇到多人交叠、手挡脸或区域识别有误，请先放大检查。取样位置不够明确时沿用原来的统计方法。

### 验证

以下命令在项目根目录运行。前五条使用本地测试数据和模拟服务。浏览器测试需要 Playwright 与 Chromium，可用 `OYSTER_CHROME` 指定浏览器路径。

```sh
node --test LightPaint/tests/*.test.js Apollo/tests/*.test.js 3DLight/tests/*.test.js
node LightPaint/tests/browser.js
node LightPaint/tests/masks-browser.js
node LightPaint/tests/proof-browser.js
node LightPaint/tests/critique-browser.js
```

`node LightPaint/tests/ps-live.js` 是可选实机测试，会打开 Photoshop 并新建临时练习文档，覆盖 8 位整图、三灯八层方案、16 位选区、缩放、历史冲突和中途错误回滚。完成后关闭测试文档并恢复原来的活动文档。运行时请暂时不要切换文档。

还可单独运行 `node LightPaint/tests/ps-adjustments.js`。它在 Photoshop 临时色卡上比较灰阶、彩色、8 位与 16 位的混合颜色带和十二层合成，完成后关闭测试文档。彩色区的十二层平均绝对误差本轮分别为 0.672 和 0.708 个 8 位通道等级。这个误差只检验指定色卡和参数。人物五官、阴影方向、材质和边缘仍需在原图上检查。