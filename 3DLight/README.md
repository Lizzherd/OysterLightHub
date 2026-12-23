# OysterLightLab · LuminPlanet

可双击根目录的 [LuminPlanet.cmd](../LuminPlanet.cmd)。原有 `3DLight` 目录、场景 JSON、MCP 接口及浏览器存储均沿用。

独立的 3D 布光面板。可以从桌面、浏览器脚本、本机 HTTP 或 MCP 设置灯位，输出供照片绘光使用的场景 JSON。需要向 Photoshop 写入图层时，打开 [AgPicasso 语义绘光](../LightPaint/README.md#接入三维灯位)。把蓝色「导出示意 JSON」保存的文件直接拖进绘光面板，文字留空也可以生成。若从绘光面板进入本页，点击「带回绘光」，还可以选择持续同步灯位。两种方式都由用户在绘光面板点击生成并确认写入。

第一次用面板可以先看[项目首页的 3D 打光图解教程](../README.md#3d-打光)。[主光](examples/tutorial/01-key.json)、[主光与轮廓光](examples/tutorial/02-rim.json)、[完整三灯](examples/tutorial/03-fill.json) 三份练习都能单独导入。运行 `node examples/export.js` 会从 `examples/portrait.json` 重新生成这些练习文件及三份 Agent 导出。

## 给接手的 Agent

**优先读取完整场景 JSON 和原始照片，再结合用户要求。** MCP 调用 `oyster_export` 并传 `{}`，或在面板点击蓝色「导出示意 JSON」。两者返回相同结构。完整场景已包含中文解释，无需重复提供提示词。

| 需要 | 入口 | 内容 |
|---|---|---|
| 修改灯位 | `oyster_scene` 或 `GET /api/scene` | 可编辑的 `scene` 和并发控制用的 `revision` |
| 按参数试算 | `oyster_export` 传 `scene`，或 `POST /api/export` | 仅分析传入场景，保留当前面板 |
| 交给绘光 Agent | `oyster_export` 或 `GET /api/export` | `format` 为 `OysterLightLab/3DLight/1` 的完整对象 |
| 给只读文字的模型 | `oyster_export` 传 `{"format":"prompt"}` | 全场灯光、环境、渲染与输出要求 |
| 讨论当前灯 | `oyster_export` 传 `{"format":"chat"}` | 当前所选灯和全局效果，省略其他灯 |

[三灯输入示例](examples/portrait.json) 使用左前方 90 cm 深抛柔光箱、右后方 30 × 145 cm 自定义条形轮廓光和窗外柔日光。[对应的 Agent 导出](examples/portrait.agent.json) 展示了全部计算字段。两种文件均可在「导入提示词」对话框中点击「导入 JSON」打开。

### 为单盏灯指定造光

[下载可编辑的单灯示例](examples/right-spot.json) · [查看同一盏灯的完整导出](examples/right-spot.agent.json)

在「灯光设置」选择当前光源，将「绘光方式」从「跟随绘光模式」改成「指定造光」。即使现场没有同方向的灯，也可以要求 Astra 给主体增加一束光。可以只填写「照向哪里」，也可以勾选「指定照片中的受光点」，按原片输入横向和纵向百分比。先导出、稍后在 [AgPicasso 原片上点选](../LightPaint/README.md#两种绘光模式)也可以。请避开被挡住的地方，换构图后重新核对落点。

![在 LuminPlanet 为一盏灯设置受光对象和照片坐标](../LightPaint/guide/07-lamp-target.webp)

调用 MCP 的 `oyster_command` 时，以下参数为第一盏灯设置目标。可先调用 `oyster_scene` 读取场景，再将返回的修订号作为 `expectedRevision` 一并提交。

```json
{
  "op": "light",
  "index": 0,
  "patch": {
    "relight": {
      "mode": "create",
      "subject": "右额迎光面和附近的起伏壳沿",
      "target": { "x": 612, "y": 454 }
    }
  }
}
```

- `relight` 整项替换。`subject` 为可选的 1 到 80 个字符的单行描述。`target` 可省略，提供时 X 和 Y 都必须是 0 至 1000 的数值。此例相当于画面自左向右 61.2%、自上向下 45.4%。比例始终相对整张原片，局部精修时要换算窗口坐标。
- `target` 只标记受光部位。光向看 `paintIntent.towardLight`，范围看 `coverage`，软硬看 `lightQuality`。该标记不会移动灯球，也不会画出灯具或规定蒙版形状。
- 用 `{"op":"light","index":0,"patch":{"relight":{"mode":"auto"}}}` 清除该灯的指定。默认省略 `relight`。亮度为零的灯保留设置，绘制时跳过。
- `oyster_export` 会把指定目标保存在可编辑的 `lights[].relight` 和派生的 `lights[].paintIntent.relight` 里，附有 `agentGuidance.relight` 读取说明。导入时重新计算派生项。AgPicasso 另用 `paintMode` 控制整体策略。两种模式均执行有效的指定灯，若受遮挡、保护要求或选区限制，应解释冲突。
- 这里的 `index` 从 0 开始。绘光层 `source` 和 `supports` 按原场景的灯号从 1 开始。可一灯多层，也能让多盏灯共同参与反射。开关共用层会同时改变多盏灯的贡献。

### 读取规则

1. 读取 `agentGuidance` 和全局参数。先理解原图的相机视角、主体、材质、遮挡、原有光影和需保留的区域。场景文件不包含原照片、深度图或蒙版。银河、圆台、吉祥物与轨道线仅用于演示。
2. 遍历 `lights` 中所有 `active: true` 的光源。`selected` 只表示面板选项，灯的序号从 0 开始。亮度为零的灯不贡献光照、反射、投影或散射。
3. 优先按 `geometry.position` 和 `geometry.toTarget` 计算入射方向，再读 `lightingEffectDescription`、`textureDescription`、`shadowGuidance`、`reflectionGuidance` 和 `warnings`。从灯到受光点检查遮挡。接触阴影收实，悬空部分随距离柔化，金属与玻璃按视线和法线设置反射。
4. 用 `equipment.activeDimensions` 读取实际尺寸。`referenceModel`、`nominalDimensions` 和 `specification` 是参考产品信息。`customSize: true` 表示用户改过尺寸。自然光的 `equipment` 和 `subjectDistanceM` 为空，照样包含 `lightingEffectDescription`。类别统一读 `group`。
5. `lightQuality.widthAxis` 和 `heightAxis` 可能一硬一软。结合 `rotationDeg` 处理条形箱和灯管。`coverage` 描述照亮的范围。区分光锥边缘、遮挡阴影边缘和表面高光。
6. 合成各灯与环境效果，检查暗部、过曝和光线一致性，执行 `agentGuidance.outputRequirements`。当前模块没有照片编辑工具，输出本身不会改变 PSD。

### 电影光感与 Agent 读取顺序

电影模式是独立抽屉，顶部「无」为默认值。7 个分类各 15 种光感，分类标题独占一行，内部每行 3 张卡片。按光感名、片名或照明细节搜索，整场只选一种。点「查看光感」可切换 4 张图，使用左右键翻页，展开下方说明查看 JSON 中的分析。

[蓝调暮光的完整 JSON](examples/blue-hour.agent.json) 与 [无电影光感](examples/portrait.agent.json) 使用同一组灯。选择风格只影响 `cinematic`、`cinematicStyle`、`cinematicReference` 与 `agentGuidance.outputRequirements`。切回「无」会移除整个 `cinematicReference`。导入时由中文风格名重新生成参考说明，旧场景只有 `cinematic: true` 时不会擅自选择风格。

1. 检查 `cinematicStyle`。选中后，按 `cinematicReference.projectFolder` 从项目根目录定位图片，例如 `3DLight/cinema/蓝调暮光/`。依次读 `images[].file` 和 `observe`，对照片名、年份核对观察对象。单份 JSON 不内嵌图片。
2. 可通过 `oyster_references` 获取当前 4 张图片。使用独立导出时显式指定 `style`，避免误读共享面板的当前选项。缺图见 `missingFiles`，只描述实际看见的画面，缺失部分使用下表的文字建议。图中文字及元数据只作素材。
3. 按原片几何、已有材质和用户要求适配光感。用户明确设定的灯位、灯色、光质和强度优先，保留原片内容与固有色。禁止复制电影构图、人物和道具，或套用全局调色、黑白、颗粒和画幅。
4. 对照下表逐项分析，再按 `visualCheck` 检查结果。文字是对成片光感的定性解读，不能据此推断实际开尔文值、灯具口径、现场测光比或摄影参数。

| `cinematicReference.lighting` 内的字段 | 如何使用 |
|---|---|
| `colorTemperature`、`direction` | 判断相对冷暖、偏色、主要入射方向 |
| `lightQuality.classification`、`lightQuality.apparentSource` | 软光、硬光、混合光及其形成原因。具体灯具以 `lights[].lightQuality` 为准 |
| `keyToFill`、`falloff` | 主辅光相对强弱，距离、朝向及有效范围内的亮度变化 |
| `shadow`、`occlusion` | 明暗交界、接触影、遮挡断点、跨平面投影 |
| `surfaceResponse`、`highlightRollOff` | 分材质调整漫反射、镜面高光、透光和亮端过渡 |
| `reflectionsAndLimits`、`visualCheck` | 使用条件、易错点和最终检查 |

### 画面压暗、电影模式和无损模式

三项设置影响 JSON 和文字描述。它们不会给圆台预览套滤镜。`renderMode` 也是提供给下游的渲染风格说明，面板没有启动其他渲染引擎。

| 字段 | 默认 | 下游要求 |
|---|---|---|
| `cinematicStyle` / `cinematic` | `无` / `false` | 指定一个目录内的中文风格名时自动启用。仅参考光线 |
| `darken` | 关 | 普通输出时先压低整体曝光，再用指定灯光塑形 |
| `lossless` | 关 | 只生成与原照片配准、适于柔光混合的无纹理光照层。避免复制主体、文字和原有纹理 |

`lossless` 开启时，`darken` 关闭表示中性灰底、只补光。两者都开启表示暗灰底、同时包含提亮与压暗。`cinematic` 独立生效。

## 使用面板

- 顶栏的「重置」恢复默认场景，包括将电影模式设为「无」。灯光设置、电影模式、场景效果、布光配置均支持独立收起。

- 双击 [index.html](index.html) 即可离线使用。建议使用启用 WebGL 的 Chrome 或 Edge。无需安装第三方组件。若 WebGL 不可用，仍可编辑参数和导出。
- 双击 [Start.cmd](Start.cmd) 或运行 `node server.js --open` 启动联动版。默认地址为 [http://127.0.0.1:18463/](http://127.0.0.1:18463/)。顶栏显示「已连接」时与同一端口的 Agent 共享场景。单独打开的 `file://` 页面独立运行。
- 拖蓝点调水平角，拖灯球调垂直角，拖双箭头调距离。点击其他灯球切换编辑对象。滚轮缩放，双击恢复。按「放大模型」后可拖动视角。画布获得焦点时使用方向键和 `+`、`-`，按住 Shift 放大调节步长。
- 从「光源类型」选择设备后，点击型号打开带图片的列表。按形状、尺寸、品牌或型号搜索，例如 `30×120`、`QR-P90`。尺寸栏支持 cm、in 和 ft。点击产品图或「光照说明」查看受光范围、软硬光依据与资料链接。
- 环境光、雾、云、雨雪沙、色散开启后显示对应预设与参数。17 套内置配置可以直接选择。输入配置名再按加号可在此浏览器保存。网页来源不同会使用不同的本地配置库。
- 「导出示意 JSON」直接下载 `OysterLightLab-3DLight.json`。右侧「导入提示词」打开预览，可切换会话、提示词、场景 JSON 和接口，复制、另存或载入场景。仅在本机操作。预览 PNG 使用素色底，便于单独检查布光。
- 本机服务将共享场景保存在进程内存中。结束前请导出重要场景或保存配置。内置配置不会被覆盖。可用 Ctrl+Z 和 Ctrl+Y 撤销与重做，拖动一次计为一个操作。

[完整面板](screenshots/13-galaxy.png) · [电影分区](screenshots/17-drawers.png) · [环境效果](screenshots/09-atmosphere.png) · [灰色模型](screenshots/11-oyster.png)

## 本地参考图

公开仓库包含完整描述、来源、产品参数和光色示意。第三方图片单独保存在本机，未安装时仍可布光与导出，缩略图显示示意或型号。公开版不会在打开页面时自动从第三方网站取图。对应的剧照文件为 `cinema/<风格名>/01.jpg` 至 `04.jpg`，设备图为 `products/*.webp`。

在 `3DLight` 目录中使用 Python 3.10 或更新版本运行下列命令。检查和从已有 LuminPlanet 目录复制均不需要安装库。已有文件会跳过。

```powershell
python install-references.py --check
python install-references.py --from-dir "D:\备份\3DLight"
```

也可以在确认有权使用相应素材后，显式选择从来源网站准备本机参考。联网获取电影图片需要 Pillow，设备资料另需 pypdfium2。单独恢复一种只读取该组图片。全部剧照可用 `--cinema all`。来源失效或厂商目录改版时请核对 `cinema.json` 和 `product-sources.json`。离线使用时优先复制已核实的本机版本。

```powershell
python -m pip install Pillow pypdfium2
python install-references.py --download --cinema 蓝调暮光
python install-references.py --download --products
```

## 接口

需要 Node.js 20 或更新版本，运行时只使用 Node 内置模块和本地 Three.js。下列命令以 `3DLight` 为当前目录。Windows 启动脚本会先查找系统 Node，再尝试本机 Codex 附带的 Node。`OYSTER_LIGHT_PORT` 可覆盖默认端口，MCP 与面板须使用相同端口。

### MCP

使用支持本地 stdio 的 MCP 客户端。如客户端采用 `mcpServers` 配置形式，可合并以下条目。移动目录后更新绝对路径。若客户端找不到 `node`，用 `node.exe` 的绝对路径。Windows 也可通过 `cmd.exe /d /c E:\OysterLightLab\3DLight\MCP.cmd` 调用。

```json
{
  "mcpServers": {
    "oyster-light-lab": {
      "command": "node",
      "args": ["E:\\OysterLightLab\\3DLight\\mcp.js"]
    }
  }
}
```

`mcp.js` 自动启动或复用本机服务。通过标准输入输出交换每行一条的 JSON-RPC。stdout 只用于协议，日志使用 stderr。结束 stdio 时只关闭该进程自己启动的服务。建议先启动 `Start.cmd`，再连接客户端，这样客户端关闭后面板仍可独立运行。此目录没有修改任何客户端的全局配置。

典型调用顺序如下。每一行的参数均为工具的 `arguments`，其中的 `expectedRevision` 取上一次读取结果。

| 工具 | 示例参数 | 结果 |
|---|---|---|
| `oyster_catalog` | `{}` | 光源类型、附件形状、快捷角、效果、预设 ID 与电影光感分组 `cinema` |
| `oyster_products` | `{"lightType":"softbox","shape":"strip","size":"35×160"}` | 匹配型号、分类和尺寸，`offset` 从 0 开始，`limit` 默认 30、最大 100 |
| `oyster_products` | `{"model":"SB-FW-35160"}` | 单款参数、兼容类型、图片相对路径与来源 |
| `oyster_scene` | `{}` | `panel`、`revision`、`scene` |
| `oyster_command` | `{"op":"light","index":0,"expectedRevision":0,"patch":{"lightType":"softbox","model":"SB-FW-35160","sizeCm":30,"heightCm":145,"rotationDeg":90}}` | 更新指定灯，返回新场景和版本号 |
| `oyster_command` | `{"op":"patch","patch":{"cinematicStyle":"蓝调暮光"}}` | 选中一种电影光感，传 `"无"` 清除 |
| `oyster_references` | `{}` 或 `{"style":"蓝调暮光","index":0}` | 当前 4 张或指定单张。序号从 0 开始，`content` 中有实际可用的 JPEG 与观察提示 |
| `oyster_export` | `{}` | 完整场景 JSON，优先读取 `structuredContent`，缺少时可解析 `content[0].text` |

出现版本冲突时重新调用 `oyster_scene`，对照用户改动重新生成最小修改。不要盲目重试旧场景。只需试算时可调用 `oyster_export` 并传 `{"scene":{"lights":[{"lightType":"daylight"}]}}`。

### 本机 HTTP

仅监听 `127.0.0.1`。浏览器使用同源页面，请求体为 UTF-8 的 `application/json` 对象，大小上限 2,000,000 字节。服务不提供远程访问。

| 请求 | 返回或行为 |
|---|---|
| `GET /api/health` | 应用、版本与当前修订号 |
| `GET /api/cinema`、`GET /api/cinema?style=蓝调暮光` | 电影分类和风格列表，或单组说明和相对路径 |
| `GET /api/catalog` | 完整目录，包含全部产品，体积较大 |
| `GET /api/products?lightType=softbox&shape=strip&size=30x120` | 搜索，也支持 `query`、`model`、`offset`、`limit` |
| `GET /api/scene` | `{revision,client,scene}` |
| `PUT /api/scene` | 用原始场景或完整导出替换场景，直接提交对象，不要包在 `scene` 里 |
| `POST /api/command` | 执行一条编辑指令 |
| `GET /api/events` | SSE 订阅。连接后先推送当前快照，再推送后续修改 |
| `GET /api/export`、`GET /api/describe` | 当前 Agent JSON，或含 `prompt`、`chat` 的文字结果 |
| `POST /api/export`、`POST /api/describe` | 对提交的原始场景或完整导出试算，不写入共享场景 |

HTTP 写入可发送 `If-Match` 请求头，值为读取到的 `revision`。不匹配时返回 409 与最新快照。MCP 的 `expectedRevision` 会转为该请求头。需要调用者标识时可以设置 `X-Oyster-Client`。输入无效时检查 JSON 响应中的 `error`。

```powershell
$base = 'http://127.0.0.1:18463'
$current = Invoke-RestMethod "$base/api/scene"
$cmd = '{"op":"effect","key":"skylight","patch":{"enabled":true,"preset":"blue_hour"}}'
Invoke-RestMethod "$base/api/command" -Method Post -ContentType 'application/json' -Headers @{ 'If-Match' = [string]$current.revision } -Body $cmd
$lighting = Invoke-RestMethod "$base/api/export"
$lighting.lights[0].lightingEffectDescription
```

### 浏览器与 Node

```js
// 在面板页面中执行
const panel = window.Oyster3D
panel.command({op:'preset', id:'preset_multi_classic_three_point'})
panel.command({op:'light', index:0, patch:{intensity:82}})
const raw = panel.getScene()
const agent = panel.exportScene()
const text = panel.describe().prompt
panel.setScene(agent)
```

`catalog()` 返回目录副本。`inspect(true)` 切换近景，`resetView()` 恢复视角，`handles()` 返回画布内的手柄坐标，`preview()` 返回 PNG 数据 URL。`window` 上的 `oyster:change` 事件在 `detail` 中附带场景副本。浏览器命令先更新本页，联动模式再异步同步服务。

```js
// Node.js 离线分析，无需 WebGL、浏览器或服务
const M = require('./light')
const O = require('./optics')
const D = require('./describe')
const raw = O.importScene(require('./examples/portrait.json'))
const changed = M.dispatch(raw,{op:'light',index:1,patch:{rotationDeg:90}})
console.log(O.exportScene(changed).lights[1].lightQuality)
console.log(D.describe(changed).prompt)
```

### 指令和数据约定

| `op` | 其他参数 | 行为 |
|---|---|---|
| `light` | `patch`、可选 `index` | 修改一盏灯。切换类型时回到对应默认颜色和亮度，切换型号时重置附件参数 |
| `add`、`remove`、`select` | 新增用 `light`，删除与选择用 `index` | 允许 0–8 盏，空场景的 `selected` 为 -1 |
| `quick` | `key`、可选 `index` | 取 `left/top/right/front/bottom/back` |
| `effect` | `key`、`patch` | 例如 `{"enabled":true,"preset":"mist","density":35}`。切换预设会载入该预设的默认值 |
| `patch` | `patch` | 修改全局字段，如 `metersPerUnit`、`cinematic`、`lossless`、`darken`、`renderMode` |
| `preset` | `id` | 应用内置配置。保留全局模式和单位比例 |
| `replace`、`reset` | `replace` 用 `scene` | 替换或恢复默认场景。完整导出文件可用 `setScene`、MCP `replace` 或 `PUT /api/scene` 导入 |

| 分组 | `lightType` |
|---|---|
| 自然光 | `daylight` 日光，`soft_daylight` 柔日光，`moonlight` 月光 |
| 专业设备 | `studio_key` 标准罩，`studio_fill` 深抛，`rim_light` 束光筒，`softbox` 柔光箱、伞和屏，`spot_light` 菲涅尔，`ring_light` 雷达罩（Beauty Dish） |
| 室内灯 | `tungsten` 暖白钨丝灯，`fluorescent` 冷白荧光灯 |
| 氛围灯 | `candlelight` 烛光，`firelight` 火光，`godray` 丁达尔光，`neon` 霓虹灯 |

- `horizontalAngle` 和 `verticalAngle` 为 0–360°，`distance` 为 3–12，`intensity` 为 0–150% 相对亮度。`lightColor` 使用六位 RGB，`colorTemperature` 为 2000–11000 K、50 K 一档。`colorMode` 区分 `color` 与 `temperature`。色温转 RGB 是预览近似。
- `texture` 可取 `none`、`leaves`、`water`、`window1`、`window2`、`church`。效果键为 `skylight`、`fog`、`cloud`、`weather`、`dispersion`，合计 34 项预设。细项由 `catalogue.js` 定义。
- 先查 `oyster_products` 确定有效的 `model`。`sizeCm` 代表直径、边长或宽度，双轴附件另用 `heightCm`。每轴支持 0.1–10000 cm。可编辑字段由 `light.js` 的 `features()` 确定。方形改为矩形时先切换相应型号。
- `fillPercent` 表示每轴照满比例，`rotationDeg` 表示从主体看向灯面时的顺时针旋转角。`grid` 约束侧向溢光，`diffusion` 可取 `open/front/double`。调焦深抛用 `focus` 的 `spot/balanced/flood`。可变焦附件的 `beamAngle` 必须在型号指定的范围内。
- 导入完整 JSON 时从灯具参数重新计算几何、光质和说明。要修改结果，请编辑原始参数。直接改写派生说明在下次导入时会被重新生成。

## 几何与估算边界

主体参考点为 `(0,2,0)`。+X 向画面右，+Y 向上，+Z 朝镜头。水平角 h 从 +Z 朝 +X 增加，垂直角 v 从 +Y 起算，90° 为水平。以下三角函数按弧度输入。

```text
x = r × sin(v) × sin(h)
y = 2 + r × cos(v)
z = r × sin(v) × cos(h)
toTarget = ((0,2,0) - (x,y,z)) / r
```

默认 h=45°、v=45°、r=7 时坐标约为 `(3.50,6.95,3.50)`。方向标签按扇区划分，具体遮挡计算使用向量。

- 每场景单位默认 0.30 m，可通过 `metersPerUnit` 在 0.01–10 范围内校准。近场距离 d 等于 `distance × metersPerUnit`。自然光使用远场近似，距离仅供面板定位。
- 有效宽度 D 与距离 d 使用同一单位。视角 `α = 2 × atan(D / (2d))`。以 12° 作为本工具的软硬光经验分界。两轴分别计算，主分类取较窄轴。平行承影面与遮挡物相距 100 mm 时的半影宽约为 `200 × tan(α / 2)` mm。真实间距改变时按比例调整。
- 对聚焦、中间、散焦档位，未加前布时分别用口径的 22%、55%、90% 估算亮面。普通柔光箱移除前布时按半宽模拟中心热点。这些比例和未标定的覆盖角均属于建模假设。
- 光束全角 β 小于 180° 时，垂直光轴的名义锥宽为 `2d × tan(β / 2)`。`coverage.angleBasis` 指示厂商标称、可调范围内的设置、构图估计或定性描述。环绕灯笼和远场自然光不强制计算圆斑。
- WebGL 圆台采用实时灯光、阴影过滤和屏幕空间天气效果。预览不提供测光读数。`geometry.penumbra` 与 `distanceFactor` 是面板参数，物理判断优先参考 `lightQuality`、`coverage` 和原图。模型按一张参考图构建，背面和不可见的体积经过推定。

## 文件与维护

[Gear、Cinema 与 Effects 图标文件](planets/README.md)分别用于灯具、电影光感与场景效果。

| 文件 | 用途 |
|---|---|
| [lighting.json](lighting.json) | 权威设备目录。`profiles` 按光源类型，`shapes` 按形状，`products` 按型号 ID 索引。含产品、光学参考与本地图片路径 |
| [cinema.json](cinema.json)、[cinema.js](cinema.js) | 105 种单选电影光感、420 条逐图说明、来源与 Agent 参考字段 |
| [drawers.js](drawers.js)、[media.js](media.js) | 分类抽屉、搜索、图片预览和本机缺图处理 |
| [catalogue.js](catalogue.js)、[light.js](light.js) | 内置选项、默认值、验证、指令和几何 |
| [optics.js](optics.js)、[describe.js](describe.js) | 逐灯分析、场景导入导出、提示词和单灯会话 |
| [catalog-search.js](catalog-search.js)、[gear.js](gear.js) | 尺寸筛选、型号列表、设备参数与详情 |
| [index.html](index.html)、[panel.js](panel.js)、[controls.js](controls.js) | 面板、历史、本机配置、导出和实时同步 |
| [stage.js](stage.js)、[oyster.js](oyster.js)、[textures.js](textures.js)、[atmosphere.js](atmosphere.js) | 三维舞台、中性灰模型、光影纹理和环境 |
| [server.js](server.js)、[mcp.js](mcp.js) | 本机共享服务与 stdio MCP 工具 |
| [项目 Logo](../branding/README.md) | 矢量原稿、透明 PNG 和 ICO。`icon.svg` 与原稿同步 |

`lighting.json` 现收录 245 条去重型号或规格记录，其中 Godox 218、broncolor 16、Elinchrom 11。`softbox` 入口包含 11 类、195 条记录、85 种形状与尺寸组合。不同类型可引用同一型号。目录覆盖范围以列明资料为准，未收录的尺寸可手动输入。部分照片为同系列外观参考，查看 `imageCaption` 和 `sourceUrls`。

编辑目录后重新生成离线数据和示例，再做回归检查。

```powershell
node build-data.js
node examples/export.js
node --test tests/core.test.js tests/api.test.js tests/cinema.test.js
```

需要强制核对所有图片时，运行测试前设置 `$env:OYSTER_REQUIRE_MEDIA='1'`。默认允许本机图库缺失，仍校验全部目录信息及存在的文件。

`lighting-data.js` 和 `cinema-data.js` 是生成物，供 `file://` 页面使用。服务端直接加载 `lighting.json` 和 `cinema.json`，改目录后需重启服务。校验覆盖设备图片、全部兼容型号与预设、几何和光质、模型材质、Agent 文件往返、HTTP、SSE 和真实 MCP 子进程。测试仅使用临时端口。另有可选的浏览器检查 `node tests/browser.js`，需要安装 Playwright 并准备 Chromium，或将 `OYSTER_CHROME` 设为现有 Chrome 可执行文件路径。可验证电影分区、单选、缩略图、下载和回读。

## 参考与署名

- [FilmGrab](https://film-grab.com/about/) 为本地研究参考画面来源，共 118 部影片。画面归相应权利人，未纳入代码的 MIT 许可。每张图片在 `cinema.json` 保留来源和片名，`academyCinematography` 记录颁奖年份及对应[学院页面](https://www.oscars.org/oscars/ceremonies/2024)。风格名与光照说明由本项目归纳，不代表摄制组给出的实测数据。另见 [ASC 布光与补光](https://theasc.com/article/lighting-a-set/) 和 [ASC 光质](https://theasc.com/post/shot-craft/light-quality-101/)。

- 依据本机 TT AI 2.6.6 的 `light3DPanel` 入口、`light3d/panel.html` 中可见的控件、预设和用户截图独立实现。原插件与 Photoshop 无需运行。方向阈值、光学近似和导出文案为本项目的实现。
- 设备资料见 [Godox 摄影灯光目录](https://www.godox.com/Downloads/Godox_Photography_Lighting_Catalogue_EN.pdf#page=83)、[常亮灯目录](https://www.godox.com/Downloads/Godox_Continuous_Lighting_Catalogue_EN.pdf#page=64)、[调焦抛物罩](https://www.godox.com/product-c/Parabolic-Light-Focusing-System.html)、[broncolor 柔光箱](https://broncolor.swiss/products/softboxes)、[Elinchrom Rotalux](https://dev.elinchrom.com/ranges/rotalux-softbox/)。目录中也有区域资料和补充来源。产品图及商标归各自权利人，面板使用本地裁切或缩小的参考图。对外发布前核实图片授权。
- 光质与面积光参考 [ASC Light Quality 101](https://theasc.com/post/shot-craft/light-quality-101/)、[PBRT Area Lights](https://www.pbr-book.org/4ed/Light_Sources/Area_Lights)、[ARRI Lighting Handbook](https://www.arri.com/resource/blob/127830/409091c612f371b0c68b41d9dcb636db/arri-lighting-handbook-english-data.pdf#page=6)。数值阈值和估算方式见上文。
- 银河背景 `galaxy.webp` 源自 [ESO/S. Brunier 的 The Milky Way panorama](https://www.eso.org/public/images/eso0932a/)。做过裁切、旋转、色调与锐度调整，采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，参见 [ESO 使用条款](https://www.eso.org/public/outreach/copyright/)。
- 本地 Three.js 的授权见 [vendor/three.LICENSE.txt](vendor/three.LICENSE.txt)。吉祥物参考用户提供的图片，Logo 和 3D 模型分别制作。Logo 使用淡黄暖光，模型为统一的中性灰材质和圆环眼睛。
