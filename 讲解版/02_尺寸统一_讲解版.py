"""
CTCB 项目讲解版 02
主题：把图片补成正方形并统一到 150x150

原始对应文件：
codes/Preprocessing Phase #2 - Equalization of image sizes.ipynb
"""

import os
import cv2
import numpy as np
from PIL import Image


def calculate_background(img):
    """
    估算图片背景色。

    做法：
    取图片四条边上的像素，分别求 RGB 三个通道的平均值。
    这个平均值就作为后续补边时使用的背景色。
    """
    args_r = (img[:, 0][:, 0], img[:, -1][:, 0], img[0, :][:, 0], img[-1, :][:, 0])
    args_g = (img[:, 0][:, 1], img[:, -1][:, 1], img[0, :][:, 1], img[-1, :][:, 1])
    args_b = (img[:, 0][:, 2], img[:, -1][:, 2], img[0, :][:, 2], img[-1, :][:, 2])

    r = np.mean(np.concatenate(args_r), axis=None)
    g = np.mean(np.concatenate(args_g), axis=None)
    b = np.mean(np.concatenate(args_b), axis=None)

    return int(np.round(r)), int(np.round(g)), int(np.round(b))


def expand_to_square(img, background_color, target_size=150):
    """
    把任意尺寸图片变成 target_size x target_size。

    逻辑：
    1. 如果宽高不等，先补成正方形。
    2. 如果边长大于 target_size，就缩小。
    3. 如果边长小于 target_size，就继续补边。
    """
    pil_img = Image.fromarray(img)
    width, height = pil_img.size

    if width == height and width == target_size:
        return pil_img

    if width > height:
        result = Image.new(pil_img.mode, (width, width), background_color)
        result.paste(pil_img, (0, (width - height) // 2))
        height = width
    else:
        result = Image.new(pil_img.mode, (height, height), background_color)
        result.paste(pil_img, ((height - width) // 2, 0))
        width = height

    if width > target_size:
        resized = cv2.resize(np.array(result), (target_size, target_size), interpolation=cv2.INTER_AREA)
        return resized

    if width < target_size:
        resized = Image.new(result.mode, (target_size, target_size), background_color)
        resized.paste(result, ((target_size - width) // 2, (target_size - height) // 2))
        return resized

    return result


def process_split(split_name):
    """
    处理一个数据集分支。

    split_name 取值：
    - Train
    - Test
    """
    categories = list(os.listdir(f"../dataset/{split_name}"))

    images = {}
    image_paths = {}

    for cls in categories:
        directory = f"../dataset/{split_name}/{cls}"
        if os.path.isdir(directory):
            current_images = []
            current_paths = []

            for filename in os.listdir(directory):
                image_format = filename.split(".")[-1]
                if image_format in ("jpg", "png"):
                    addr = directory + "/" + filename
                    image = cv2.imread(addr)
                    current_images.append(image)
                    current_paths.append(addr)

            images[cls] = current_images
            image_paths[cls] = current_paths

    X = []
    y = []
    X_addr = []

    for cls in categories:
        for img in images[cls]:
            X.append(img)
            y.append(cls)

    for cls in categories:
        for img_path in image_paths[cls]:
            X_addr.append(img_path)

    X = np.array(X)
    y = np.array(y)
    X_addr = np.array(X_addr)

    for i, img in enumerate(X):
        try:
            os.mkdir(f"../dataset-processed/{split_name}/{y[i]}")
        except FileExistsError:
            pass

        filename = X_addr[i][17:].split("/")[1]
        address = f"../dataset-processed/{split_name}/{y[i]}/{filename}"
        new_img = expand_to_square(img, calculate_background(img))
        cv2.imwrite(address, np.array(new_img))


process_split("Train")
process_split("Test")


# 一句话理解这份脚本：
# 它负责把所有输入图片统一成模型能接受的固定大小。
