# Photoshop MCP 来源与版本

LightPaint 内置 [kiki348/photoshop-beta-control](https://github.com/kiki348/photoshop-beta-control/tree/5e613bfce6cdaab30340c9e98beec2b08ce809d6) 的最小运行文件。上游服务自报版本为 `0.1.0`，代码固定在提交 `5e613bfce6cdaab30340c9e98beec2b08ce809d6`，保留上游的 [MIT 许可](LICENSE)。

| 上游原文件 | Git blob ID |
|---|---|
| [scripts/mcp_server.py](scripts/mcp_server.py) | `41042f69c7662d0d96977d6424f2ecd80656e633` |
| [scripts/photoshop_bridge.ps1](scripts/photoshop_bridge.ps1) | `e11973741fee0875a47ed1e57451641a3676737f` |
| [LICENSE](LICENSE) | `7001f6ffcb92fbd70d39a813fd3a00f90a05df5c` |

[LightPaint 客户端](../../lib/ps-client.js) 使用独立的本机 stdio 子进程，完成 MCP 握手和工具检查。调用的工具为 `photoshop_run_jsx`，脚本来自[本地固定模板](../../lib/photoshop.jsx)，由 LightPaint 填入经校验的参数。模型和网页都没有通用脚本执行入口。服务端通过 Windows PowerShell 与 Photoshop COM 通信。

仓库名中的 beta 不限制本项目必须使用测试版 Photoshop。本机已使用 `Photoshop.Application` 连接 Photoshop 2025 26.7.0。升级上游时请保留许可证、记录提交与文件版本，重新验证 [Photoshop 实机测试](../../tests/ps-live.js) 中的选区、位深、蒙版、撤销和失败还原。
