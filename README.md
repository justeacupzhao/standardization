

# Cityscapes 图像预处理脚本

本脚本用于对输入图像进行亮度回调与 Cityscapes 标准化预处理，以便后续用于深度学习模型（如 U-Net、DeepLab 等）进行训练或推理。

支持批量处理图像文件，自动输出预处理后的图像文件。

---

## 功能简介

* **亮度回调（reduce_highlight）**
  对图像中过曝区域进行轻度亮度回调，改善曝光问题。

  * 默认回调比例为 `0.9`，适合大多数情况。
  * 若图像曝光正常，可设置为 `1.0`（即不调整亮度）。

* **Cityscapes 标准预处理（preprocess_image_for_cityscapes）**
  按 Cityscapes 数据集的标准执行：

  1. 调整尺寸为 `(2048, 1024)`
  2. 转换为 RGB 格式
  3. 按 ImageNet 均值和方差标准化
  4. 输出归一化后的图像与张量格式

* **批量处理与输出保存**
  自动读取输入文件夹中的所有图片并保存至输出目录。
  支持格式：`.jpg`, `.jpeg`, `.png`, `.bmp`, `.tif`, `.tiff`

---

## 环境依赖

请确保 Python 环境中已安装以下库：

```bash
pip install opencv-python numpy torch torchvision
```

---

## 文件结构

```
project/
├── preprocess_cityscapes.py    # 本脚本文件
├── README.md                   # 使用说明文档
├── input_images/               # 输入图像文件夹
└── output_images/              # 输出结果文件夹
```

---

## 参数说明（配置区）

在脚本顶部修改以下参数：

```python
INPUT_DIR = r""      # 输入图像所在文件夹路径
OUTPUT_DIR = r""     # 输出文件夹路径
IMG_SIZE = (2048, 1024)     # 目标尺寸（Cityscapes标准）
BRIGHTNESS_RECOVER_RATIO = 0.9   # 亮度回调比例 (0.8~0.9 推荐)
```

**示例：**

```python
INPUT_DIR = r"D:\BaiduStreetView\raw"
OUTPUT_DIR = r"D:\BaiduStreetView\preprocessed"
BRIGHTNESS_RECOVER_RATIO = 0.85
```

---

## 使用方法

1. 打开脚本并修改配置区中的 `INPUT_DIR` 与 `OUTPUT_DIR`。

2. 在命令行中运行脚本：

   ```bash
   python preprocess_cityscapes.py
   ```

3. 运行后程序会自动：

   * 扫描输入文件夹中的图像；
   * 执行亮度回调与 Cityscapes 标准化；
   * 将处理后的图像保存到输出路径；
   * 在控制台打印进度信息。

---

## 输出结果

输出图像会：

* 保持原文件名；
* 已进行亮度修正与归一化；
* 尺寸调整为 `(2048 × 1024)`；
* RGB 色彩空间。

示例输出路径：

```
所有结果已保存至: D:\BaiduStreetView\preprocessed
处理完成，共成功处理 120 张图像。
```

---

## 注意事项

* 若图像较暗或曝光正常，请将 `BRIGHTNESS_RECOVER_RATIO` 设置为 `1.0`，跳过亮度调整步骤。
* 输出图像仅用于模型输入或可视化检查，不建议直接用于展示。
* 如果图像数量较多，可考虑在命令行中使用 `nohup` 或 `screen` 等方式后台运行。

---

