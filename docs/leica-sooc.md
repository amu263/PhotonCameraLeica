# 徕卡直出（Leica SOOC）

内置的两支徕卡观感：**徕卡经典（leica_classic）**、**徕卡生动（leica_vivid）**。
它们不是滤镜参数，是编译好的 33³ 3D LUT，走的是应用原有的 LUT 链路——
取景器预览、快门成片、图库重编辑用同一份数据，所以取景器里看到的就是按下快门得到的。

## 数据

| 用途 | 路径 |
|---|---|
| 三维查找表 | `app/src/main/assets/luts/digital/leica_classic.plut`、`leica_vivid.plut` |
| 注册表 | `app/src/main/assets/luts/config.json` |
| 内置预设 | `CameraPreset.BUILT_IN_PRESETS` 中的 `builtin_leica_classic` / `builtin_leica_vivid` |
| 生成工具 | `tools/leica_sooc/` |

`.plut` 是应用自己的二进制格式：16 字节头（`PLUT`、版本、尺寸、数据类型）+
`size³ × RGB` 的 uint16 小端样本，索引顺序为 `((b * S + g) * S + r) * 3`。
两个文件都是 v1（输入曲线 sRGB、色域 sRGB）、33³、uint16，与其余内置 LUT 完全一致。

## 观感的来源

显影顺序沿用 Jiangtherapee-to-Leica 公开文档里的链路：

    exposure -> highlight shoulder -> brightness -> contrast about 18.42% mid grey
    -> saturation / vibrance -> master tone curve -> per channel curves -> colour model

JTL 的调色网络权重不在其公开仓库（`assets/**/*.onnx` 被 .gitignore），
其“按语义分别处理人脸、墙面、车漆”的神经网络层没有迁移条件；
迁移的是可复现的显影数学，加上一套自有的徕卡色彩科学。

## 为什么这样实现

* **影调只由控制点决定。** 单调三次插值穿过人工锚点，黑白端点被钉死，
  对比度不会把高光推爆、也不会让黑位漂移；18.42% 中灰就是枢轴。
* **颜色在 OkLab 改，亮度在外面管。** 饱和度、自然饱和度、八个色相带、
  肤色保护、分离色调都在 OkLab 完成，每一步都把亮度还原成影调目标值，
  于是色彩调整永远不会偷改曝光。
* **色域按保色相收缩。** 超色域时按“相对自身亮度的偏离量”等比收缩，
  不做通道裁剪——裁剪会把饱和红压成死红。
* **无色相像素色相带失效。** 色相带的偏移按彩度门控，纯中性像素不会被
  误判成某个色相，因此中性轴严格单调、纯白严格落在 1.0。
* **镜面白回中性。** 高光暖调在接近纯白时收干净，白墙与高光点不会发黄。

## 验收口径

`tools/leica_sooc/build_looks.py` 打印 14 个典型色块的 ΔL/ΔC/Δh 与中性轴单调性。
硬性要求只有两条：中性轴单调，黑白端点精确为 0 与 1。改参数后先跑它，再看对照图。

    python tools/leica_sooc/build_looks.py
    python tools/leica_sooc/evaluate.py <真实照片...>   # 输出 out/review.jpg

## 换观感 / 加观感

改 `tools/leica_sooc/build_looks.py` 里的 `Look` 参数后重跑，产物直接覆盖 assets，
再在 `config.json` 与 `BUILT_IN_PRESETS` 里按同样的方式注册即可。
新增预设记得同步 `PresetDial.presetDisplayName` 与各语言 `strings.xml`。
