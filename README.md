# OysterLightHub

OysterLightLab 是一个照片布光工具。你可以在 3D 场景中摆灯，预览光影，再把灯位、光质、遮挡和电影光感导出给绘光 Agent。当前版本支持布光与导出，尚未接入 Photoshop 图层写入。

## 安装和第一次使用

1. **下载并解压**　[下载最新版本 ZIP](https://github.com/Lizzherd/OysterLightHub/archive/refs/heads/main.zip)，解压整个文件夹，进入 `3DLight`。保留目录结构，也可以用 `git clone https://github.com/Lizzherd/OysterLightHub.git` 获取项目。
2. **打开面板**　用 Chrome 或 Edge 打开 [index.html](3DLight/index.html)。离线版无需安装依赖。要与本机 Agent 同步，请先安装 Node.js 20 或更新版本，Windows 双击 [Start.cmd](3DLight/Start.cmd)，也可在项目根目录运行 `node 3DLight/server.js --open`。使用顶栏显示「已连接」的 [本机面板](http://127.0.0.1:18463/)。
3. **试一次三灯布光**　展开「布光配置」，选择「多灯｜经典三点布光」。切换「当前光源」，拖动灯球，观察圆台上阴影和轮廓的变化。
4. **导出并验证**　点击蓝色「导出示意 JSON」，浏览器会下载 `OysterLightLab-3DLight.json`。点击顶栏「重置」，再用「导入提示词 → 导入 JSON」打开刚下载的文件。三盏灯和场景设置应恢复。

> **想看电影剧照和产品照片？** 公开版自带参数、光感分析和来源，缺图时显示光色示意或型号。按[本地参考图安装说明](3DLight/README.md#本地参考图)复制已有图库或按需获取参考图。无需图片也能布灯和导出。

![OysterLightLab 的 3D 布光面板](3DLight/screenshots/13-galaxy.png)

## 3D 打光

### 从摆灯到保存

| 步骤 | 在面板中操作 | 看什么 |
|---|---|---|
| 1. 选择光源 | 在「灯光设置」切换当前灯，用 ＋、− 增删，最多 8 盏。可从 17 套布光配置开始 | 先单独调主光，再加补光和轮廓光。亮度设为 0 可临时停用一盏灯 |
| 2. 调整灯位 | 拖蓝点改水平角、灯球改垂直角、双箭头改距离，也可输入数值。滚轮缩放，双击恢复视角 | 正前方朝向镜头。水平角从正前向右增加，垂直角从正上方起算。观察投影方向和遮挡 |
| 3. 设置光质 | 选择光源类型、设备与规格，调整亮度、颜色或色温。按设备选择尺寸、扩散、格栅、调焦、旋转和投影纹理 | 点「光照说明」查看软硬光判断、覆盖范围与估算依据。条形柔光箱的两个方向可有不同的软硬度 |
| 4. 选择电影光感 | 展开「电影模式」，可按片名搜索。7 类共 105 种，默认「无」，每次只选一种。点「查看光感」检查 4 张参考图和绘光细节 | 只借鉴光线。手动设置的灯位和灯色保持不变，电影模式不会对圆台套滤镜 |
| 5. 调整场景 | 在「场景效果」开启环境光、雾、云、雨雪沙或色散，再选择预设和强度 | 「画面压暗」要求先压低原图亮度。「无损模式」要求输出配准的无纹理光照层，关闭压暗时以中性灰为底，开启时以暗灰为底 |
| 6. 保存方案 | 在「布光配置」输入名称，按 ＋ 存到当前浏览器。顶栏可重置、撤销或重做 | 本机服务关闭后共享场景会丢失。换设备或交给 Agent 前导出 JSON |

### 导出逻辑

**交给 Agent 时，优先提供原照片、修改要求和完整场景 JSON。** 文件包含布光参数和中文分析，原照片与参考图需另行读取。无需重复粘贴整段提示词。

| 入口 | 输出 | 适用场景 |
|---|---|---|
| 蓝色「导出示意 JSON」或 `oyster_export` | 全部灯、环境、电影光感和绘光要求 | 交给 Agent、备份或重新导入 |
| 「导入提示词 → 场景 JSON」 | 同一份 JSON 的预览，可复制或另存 | 导出前检查内容 |
| 「导入提示词 → 提示词」 | 全场布光的自然语言描述 | 使用只接收文字的工具 |
| 「导入提示词 → AI 会话」 | 当前选中灯和全局效果 | 讨论单盏灯 |
| 「导入提示词 → 预览图」 | 圆台布光 PNG | 快速对照光向和阴影 |

导出时，面板先根据灯位、距离和有效发光面积计算逐灯说明，再附上场景要求。重新导入时会按参数重新生成说明。要改结果，请改灯光设置或风格名。

- **逐灯读取**　按 `lights[].active` 处理所有有效灯。`selected` 只表示正在编辑哪一盏。`geometry` 给出光向，`lightQuality` 说明软硬度，`coverage` 说明照射范围，`lightingEffectDescription` 汇总绘光建议。
- **按需读取电影参考**　选「自然天光 → 蓝调暮光」后，`cinematic` 变为 `true`，`cinematicStyle` 写入「蓝调暮光」，新增 `cinematicReference`，并更新 `agentGuidance.outputRequirements`。按 `projectFolder` 和 `images[].file` 找图，结合 `observe` 与 `lighting` 核对主辅光、衰减、遮挡、材质和高光。切回「无」会移除参考对象。
- **回到原片复核**　以用户要求、明确灯光参数和照片中的空间关系为准，保持构图、物体和固有色。依照 `agentGuidance` 确认输出类型，检查阴影是否穿透遮挡、高光是否丢失纹理。

用同一组三灯比较 [输入参数](3DLight/examples/portrait.json) · [未选择电影光感](3DLight/examples/portrait.agent.json) · [选择蓝调暮光后](3DLight/examples/blue-hour.agent.json)。

## 接入 Agent

在支持本机 stdio 的 MCP 客户端中，以 `node` 启动 [3DLight/mcp.js](3DLight/mcp.js)。Windows 也可使用 [MCP.cmd](3DLight/MCP.cmd)。按[接入示例](3DLight/README.md#mcp)填写本机绝对路径。

调用 `oyster_catalog` 和 `oyster_products` 查询可用选项，用 `oyster_scene` 读取场景与版本号，再用 `oyster_command` 修改。调用 `oyster_export` 获取结果。使用电影光感时，`oyster_references` 可直接返回对应的本机参考图与观察重点。

[完整字段与接口文档](3DLight/README.md) · [MIT 许可证](LICENSE) · [背景图署名与第三方资料](3DLight/README.md#参考与署名)
