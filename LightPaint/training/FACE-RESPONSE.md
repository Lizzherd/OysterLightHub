# 受光方向研究 · DirectionalFace 1.0.0-rc.4

[回到训练说明](README.md) · [实验脚本](face_response.py) · [汇总读数](face-response-validation.json) · [应用侧方向检查](../lib/light-response.js)

在同一个人、同一机位的照片里，改变主光方位后，哪些区域会稳定地相对变亮？这项研究用真实换灯对照检查左右关系。模型只以方位角和高度角为输入，估计 21 个面部区域相对正面照明的明暗变化。它没有人物身份输入，也不输出像素或 Photoshop 图层。

## 结论和适用范围

对接近正脸、前半球单灯主导的画面，优先比较两侧上颊相对原图的变化。近轴光不强求反差。逆光要先看轮廓与遮挡，高灯位要检查眉弓和下颌。鼻尖与鼻下亮度的次序容易受个人形状影响，不能由灯位高度直接确定。

应用侧只发送文字提醒和投影方向提示。它读取 LuminPlanet 的 `paintIntent.towardLight`，限定前向方位的绝对值 20° 至 70°、高度绝对值不超过 45° 才给面颊提醒。人脸转向、眼镜、刘海、遮挡、多个主灯或强反光都可能使条件失效。Astra 可依据原图放弃该提示。项目没有发布研究用的人脸系数，没有把它作为 Sif 权重加载，也没有微调 Astra 基础模型。

## 样本与读数

- [Extended Yale Face Database B 说明](https://vision.ucsd.edu/datasets/extended-yale-face-database-b-b)和[本次使用的正面裁剪存档镜像](https://github.com/codehxj/CroppedYale/tree/14d04b904ede67486d7ec50d0b7730932fbee5a7)包含原版 10 人和扩展 28 人的资料。原研究见 Georghiades、Belhumeur、Kriegman（2001）与 Lee、Ho、Kriegman（2005）。按原资料使用范围保留在本机研究环境。
- 共读到 2,414 张 P00 定向照片。截取方位绝对值不超过 70°、高度绝对值不超过 45° 的范围。剔除不可读和过暗取样后得到 1,584 组非零方向对照。角度统一到观察者视角，Yale 的水平角反号。八种绝对方位与高度组合连同水平镜像作为保留角度。
- 拟合为 20 人、27 个方向、533 对。开发选择为另 8 人、15 个保留方向、120 对。最后 10 人按已见和未见方向分开。开发阶段和测试阶段的未见方向相同，测试人物独立。其余交叉组合不用作拟合。
- [POLAR 作者项目页](https://rex0191.github.io/POLAR/)和[采集资料说明](https://github.com/Rex0191/POLARNet)提供单灯实拍与[灯位表](https://github.com/Rex0191/POLARNet/blob/9580844bf52cce3ddfa19200c3deec3358e8be7c/OLAT_data_processing/light/light_157.txt)。本机的 028、030、031、033 四个预览包仅用于迁移观察，未训练模型。固定 C11、每人四个表情、正面参考和 47 个照明方向。768 张图中得到 750 对有效读数。计数单位是 4 个独立人物，表情与灯位不能视作独立人物。
- 每张照片在双眼和嘴角对齐的坐标系内取 21 个椭圆区域的灰度中位数。以脸部区域的中位数消除整体曝光差，再做带暗部底值的对数变换。减去同一人的正面光响应，截断至 ±1.4。误差是归一化的对数亮度差，不能理解为照度、真实曝光挡数或色温。
- CUDA 求解 4 组带正则的回归方案，左右镜像只用于训练。以人物等权的平均绝对误差（MAE）计分。对照为最近 3 个训练方向上各区域的中位数按距离插值，精确匹配时直接沿用该方向的统计。置信区间按人物成组重采样 2,500 次。测试和迁移读数不参与选型。

| 数据 | 有效配对 | 邻近方向 MAE | 研究模型 MAE | 相对改善及 95% 区间 |
| --- | ---: | ---: | ---: | ---: |
| 新人物、保留方向 | 149 | 0.30343 | 0.26459 | +12.80% [8.52%, 16.63%] |
| 新人物、已见方向 | 269 | 0.18361 | 0.19278 | −4.99% [−9.10%, −1.32%] |
| POLAR 预览观察 | 750 | 0.33180 | 0.31716 | +4.41% [2.89%, 5.33%] |

同角度的统计参考仍更准。四个迁移对象也不足以判断复杂妆面、发饰、不同肤色和大角度转头。事后单独看真实读数，在方位绝对值至少 20° 的样本，上颊变化方向与主灯一致的计数为 Yale 278/278、POLAR 510/510。这个计数没有使用回归预测，不能当作预测准确率。高位灯下 Yale 鼻尖相对鼻下的变化只有 80/119 与简单假设一致。

## 本机复现

使用 Python 3.12、NumPy、OpenCV（含 FaceDetectorYN）和 PyTorch。原运行是 PyTorch 2.10.0+cu128、CUDA 张量峰值约 19.4 MiB。没有显卡时另开输出目录，显式传入 `--device cpu`。下面在项目根目录用 PowerShell 运行，先将 `$data` 指向自己的研究目录。Yale 输入是镜像在指定提交的 ZIP，脚本校验整个压缩包的 SHA-256。

```powershell
$program = 'LightPaint/training/face_response.py'
python $program yale "$data/cropped-yale.zip" "$data/yale.json"
python $program fit "$data/yale.json" "$data/fit1" --device cuda
python $program audit "$data/yale.json" "$data/fit1"
```

第一步只取匹配命名的 PGM。第二步写本地系数及锁定文件，已有同名锁会停止。第三步复核输入与权重指纹并写内部结果。具备对应研究资料时，可以在单独文件夹中仅放以上四份已获准使用的 ZIP，使用 Apollo 同类的 YuNet 正面定位器复核迁移读数。不同检测器可能改变可用样本。

```powershell
python $program polar "$data/polar-preview" "$data/light_157.txt" "$data/yunet.onnx" "$data/polar.json"
python $program audit "$data/yale.json" "$data/fit1" --external "$data/polar.json"
python -m unittest discover -s LightPaint/tests -p face_response_test.py
```

禁止把数据目录并入发布目录。分享结果只用汇总报告。对照时先核对 `rowHash`、`angleHash`、训练与有效测试数。硬件或浮点库不同会有舍入差异。
