# OysterLightHub

**OysterLightLab** 是本仓库的语义绘光项目。

<img src="branding/OysterLightLab.svg" alt="OysterLightLab 标志" width="88">

面向照片语义绘光的项目。目前可用的 [3DLight](3DLight/README.md) 模块用来布置光源、预览光影、输出可复现的场景，支持在本机用 MCP、HTTP 或浏览器脚本控制。

- **直接打开面板**　双击 [3DLight/index.html](3DLight/index.html)。底部蓝色的「导出示意 JSON」会下载当前布光。
- **与 Agent 联动**　查看 [接口和启动方式](3DLight/README.md#接口)，使用 `3DLight/mcp.js` 的 `oyster_export` 读取完整场景。
- **接手开发**　先读 [3DLight/README.md](3DLight/README.md) 和 [三灯示例](3DLight/examples/portrait.agent.json)。绘光时另需原照片、用户要求和实际图像编辑工具。本阶段尚未接入 Photoshop 图层写入。
- **项目 Logo**　[暖淡黄发光版 SVG 原稿](branding/OysterLightLab.svg) · [透明 PNG 与 Windows 图标](branding/README.md)。圆台上的模型保持中性灰，供观察不同光色。
- **电影光感**　7 类 × 15 种。默认「无」，单选后可读 4 张参考图的观察重点和 11 项照明说明。查看[蓝调暮光 JSON](3DLight/examples/blue-hour.agent.json)。
- **本地图片**　[参考图安装说明](3DLight/README.md#本地参考图) 提供离线复制和按需获取方式。公开仓库保留图片来源及分析，第三方剧照和器材照片在本机单独保存。

![OysterLightLab 灯光面板](3DLight/screenshots/13-galaxy.png)

银河背景由 [ESO/S. Brunier 的全景照片](https://www.eso.org/public/images/eso0932a/) 裁切、调整角度与色调，采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。
