import os
import cv2
import numpy as np
from torchvision import transforms

# ================= 配置区 =================
INPUT_DIR = r""                # 输入图像所在文件夹
OUTPUT_DIR = r""                   # 输出文件夹
IMG_SIZE = (2048, 1024)                                           # Cityscapes标准尺寸
BRIGHTNESS_RECOVER_RATIO = 0.9                                   # 亮度回调比例 ，图片曝光正常可不调整(0.8~0.9 推荐)
# ========================================


def reduce_highlight(img, ratio=0.9):
    """
    轻度拉回高亮区域的亮度。
    保持整体风格不变，仅降低过曝部分的亮度。图片曝光正常可不进行此操作
    """
    img_float = img.astype(np.float32) / 255.0
    mask = img_float > 0.9  # 高亮像素掩码
    img_float[mask] = img_float[mask] * ratio + (1 - ratio) * 0.8
    img_out = np.clip(img_float * 255, 0, 255).astype(np.uint8)
    return img_out


def preprocess_image_for_cityscapes(img):
    """根据Cityscapes标准进行图像预处理"""
    # 调整尺寸保留天空
    img_resized = cv2.resize(img, IMG_SIZE)
    # 转换为RGB
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    # 归一化
    img_normalized = img_rgb.astype(np.float32) / 255.0
    # 标准化（Cityscapes）
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])
    img_tensor = transform(img_normalized)
    return img_tensor, img_normalized


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 获取输入文件夹中的所有图像文件
    valid_exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
    image_files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(valid_exts)]
    print(f"共读取 {len(image_files)} 张图像，开始处理...\n")

    for idx, filename in enumerate(image_files):
        input_path = os.path.join(INPUT_DIR, filename)
        img = cv2.imread(input_path, cv2.IMREAD_COLOR)
        if img is None:
            print(f"[跳过] 无法读取图像: {input_path}")
            continue

        try:
            # 1. 轻度亮度回调
            img_fixed = reduce_highlight(img, BRIGHTNESS_RECOVER_RATIO)
            # 2. Cityscapes标准预处理
            _, img_normalized = preprocess_image_for_cityscapes(img_fixed)
            # 3. 保存结果（保持原文件名）
            output_path = os.path.join(OUTPUT_DIR, filename)
            img_to_save = (img_normalized * 255).astype(np.uint8)
            cv2.imwrite(output_path, cv2.cvtColor(img_to_save, cv2.COLOR_RGB2BGR))
            print(f"[进度] ({idx + 1}/{len(image_files)}) 已处理: {filename}")

        except Exception as e:
            print(f"[错误] 处理 {filename} 时出错: {str(e)}")

    print(f"\n✅ 处理完成，共成功处理 {len(image_files)} 张图像。")
    print(f"📂 所有结果已保存至: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
