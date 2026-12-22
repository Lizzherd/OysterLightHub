# LuminPlanet 功能图标

三个标志都沿用[主标志](../luminplanet.svg)的轨道圆心、径向高光与发光点方位。界面抽屉用纯图形，中文标题显示在右侧。介绍页和架构图可用英文名在下的组合版。

| 模块 | 对应功能 | 主色与元素 | 纯图形 | 带英文名 |
| --- | --- | --- | --- | --- |
| Gear | 灯具与附件 | 外圈琥珀黄 `#FFAF16`，八角柔光箱、支架和出射光 | [SVG](gear.svg) · [PNG](gear.png) | [SVG](gear-lockup.svg) · [PNG](gear-lockup.png) |
| Cinema | 电影光感 | 中圈青绿 `#00AFB7`，环绕星球的胶片和画幅里的光 | [SVG](cinema.svg) · [PNG](cinema.png) | [SVG](cinema-lockup.svg) · [PNG](cinema-lockup.png) |
| Effects | 场景效果 | 内圈紫色 `#6556DB`，云、日轮和云隙光 | [SVG](effects.svg) · [PNG](effects.png) | [SVG](effects-lockup.svg) · [PNG](effects-lockup.png) |

页面只引用三张纯图形 SVG。直接打开页面和通过联动服务打开时使用同一份资源。修改资源路径时一并更新 [index.html](../index.html)、[server.js](../server.js) 和[页面检查](../tests/browser.js)。
