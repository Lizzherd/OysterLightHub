# OpenIllumination 单灯实拍的获取核对

**1.8.0 在这批物体上的独立检查尚未评分。** 下表描述文件是否齐全，不代表模型效果。[结构化记录](loki-olat-acquisition.json)列出每个机位两组灯位的缺失数和摘要。[原方案](loki-fresh-plan.json)与[高光单项方案](loki-highlight-plan.json)仍然有效。

| 项目 | 已齐备 | 计划 |
| --- | ---: | ---: |
| 原图 | 1,211 | 1,300 |
| 原生物体掩膜 | 24 | 26 |
| 每组 25 个互斥灯位且有掩膜 | 46 | 52 |
| 每个机位两组完整 | 22 | 26 |
| 每件实物两个机位均完整 | 10 | 13 |

每组 5 张只作输入，20 张只用于实测对照。缺少 17 张输入、72 张实测对照及 2 张原生掩膜。完整机位较多的物体和完整机位较少的物体必须按同样方法汇总，因此没有先拿部分实拍查看分数。

| 实物编号 | 缺失机位 | 缺失内容 |
| --- | --- | --- |
| 16 | A4 | 第一组缺 1 张对照 |
| 19 | A4、C1 | A4 第二组缺 11 张对照，C1 缺两组全部 50 张照片和掩膜 |
| 20 | A4 | 缺两组共 7 张输入、20 张对照和掩膜 |

## 为什么保留缺口

原始数据来自 Isabella Liu 等人的 [OpenIllumination](https://oppo-us-research.github.io/OpenIllumination/)，采用 [CC BY 4.0 许可的官方数据集](https://huggingface.co/datasets/OpenIllumination/OpenIllumination/blob/main/README.md)。[作者的下载程序](https://huggingface.co/datasets/OpenIllumination/OpenIllumination/blob/006beced878d3fb7187ded8e20ee63d9c5020fcb/open_illumination_v2.py)支持按物体、灯位、机位单独读取指定文件。研究程序只登记需要的 `raw_undistorted` 原片和 `obj_masks` 掩膜。文件位置由[作者材料表](https://oppo-us-research.github.io/OpenIllumination/data_olat.json)与固定灯位表决定。

本次补取缺失原图时，多次连接官方数据主机超时，官方 Hub 客户端匿名单张读取也未成功。[项目展示站](https://oppo-us-research.github.io/OpenIllumination/obj_olat.html?id=16)采用缩略图。实查第 16 件、128 号灯位的展示图只有 149 × 204 像素。原片为 3,000 × 4,096 像素，登记方案先在 750 × 1,024 的解码网格上定位，再按原生掩膜裁切。放大缩略图或用其他机位填补会改变高光边缘和遮挡关系。

## 在本地复查并恢复

按 [Loki 室内材质实验](LOKI-FRESH.md#复现)准备同一个 `$python` 和 `$work`。恢复命令会复用已有文件。使用新名字保存每次检查记录，便于区分不同时间的获取状态。

```powershell
& $python -B -X utf8 LightPaint/training/loki_fresh_data.py objects $work
$downloaded = $LASTEXITCODE -eq 0
$audit = Join-Path $work ("olat-audit-" + [guid]::NewGuid() + ".json")
& $python -B -X utf8 LightPaint/training/loki_olat_audit.py $work $audit
if ($LASTEXITCODE) { throw 'Acquisition check failed' }
$result = Get-Content -LiteralPath $audit -Raw -Encoding UTF8 | ConvertFrom-Json
if ($downloaded -and $result.incompleteAssets -eq 0) {
    & $python -B -X utf8 LightPaint/training/loki_fresh_external.py prepare $work
    if ($LASTEXITCODE) { throw 'Measurement failed' }
    if (-not (Test-Path -LiteralPath (Join-Path $work 'objects-report.json'))) {
        & $python -B -X utf8 LightPaint/training/loki_fresh_external.py objects $work
    }
}
```

检查程序只读取已登记文件及其头尾、尺寸和字节摘要，不调用模型。它无法判断所有 JPEG 像素能否成功解码。完整下载后还要按原定流程解码、测量、独立评分，最后重新生成含 `--objects --middlebury` 两项的汇总。若正式评分已封存，直接核对原有结果。
