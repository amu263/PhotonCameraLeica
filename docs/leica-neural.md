# 徕卡神经网络直出

「徕卡神经经典 / 徕卡神经生动」是内置观感里唯一**不是在设备上套 LUT** 的两支：
快门落下、标准显影落盘之后，同一帧会交给离线神经网络重新显影一遍。

## 与 LUT 观感的区别

LUT 是逐像素的点变换：同一个 RGB 在脸上和在墙上得到同一个答案。
这套模型先做**语义分析**——512×384 上估计空间色彩与影调意图，产出控制网格
（`fine` 23 通道、`prior` 13 通道、两组 8 层的 `grid1`/`grid2`），
再用 384px 的瓦片渲染器带着上下文晕圈逐块重新显影。于是人脸被单独提亮提干净、
绒面织物单独加实、白墙单独收敛，彼此不互相污染。

## 代码

| 位置 | 作用 |
|---|---|
| `leica/LeicaNeuralEngine.kt` | 代理分析 → 瓦片渲染 → M9 颗粒，全部在设备上完成 |
| `assets/leica-neural/{classic,vivid}/` | 两套风格的推理资源 |
| `CameraViewModel.saveImage` | 落盘后按 `lutId` 判定是否交给引擎重显影 |

两个内置预设 `builtin_leica_neural_classic` / `builtin_leica_neural_vivid` 的
`lutId` 指向 `leica_neural_identity`——一张恒等表，保证首次显影是中性标准渲染，
神经网络在它的结果上工作，不会出现二次调色。

## 资源与耗时

每套风格约 91 MB（`gallery.bin` / `paired.bin` 是外部权重，必须与 `.onnx` 同目录，
缺了会加载失败）。当前工作分辨率上限 1280px 长边，PC 上约 6 秒/张；
K20 Pro 这类机型需要十几到几十秒，因此这条链路是**快门之后**的显影，不是实时取景。
取景器仍然由 LUT 观感近似预览。

首次使用时会把资源从 assets 复制到 `filesDir/leica-neural/`，之后复用。

## 未接入的部分

原项目还有影调曲线（darkroom 的 ev/亮度/对比度/高光压缩/曲线）、彩噪抑制、
平坦区细化（`flat_refinement`）与生动版的空间细化（`vivid_refinement`）、
高光接管（`scene_highlights`）。当前版本做的是**核心显影 + M9 颗粒**，
其余留作后续参数化。

## 许可与署名

推理资源与算法来自 [Jiangtherapee-to-Leica](https://github.com/y-g-jiang/Jiangtherapee-To-Leica)，
该项目自有代码与文档按 **PolyForm Noncommercial License 1.0.0** 授权，
并附带署名条件：任何使用须在同一程序界面内显著标注名称 **Jiangtherapee-to-Leica**
并提供指向上述仓库的链接；**禁止商业用途**。
本仓库内其余代码仍为 Apache-2.0。
