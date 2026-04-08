"""
CTCB 项目讲解版 01
主题：把原始数据拆成训练集和测试集

原始对应文件：
codes/Preprocessing Phase #1 - Split and Save training and test data to a directory.ipynb
"""

import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split


# 1. 先读取原始数据集有哪些类别。
# 这里假设 org_dataset 目录下面每个子文件夹就是一个类别。
categories = list(os.listdir("../org_dataset"))


# 2. 按类别把图片读进来。
# images 保存图片数据本身。
# images_directory 保存原图片路径，后面写回磁盘时还会用到。
images = {}
images_directory = {}

for cls in categories:
    directory = "../org_dataset/" + cls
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
        images_directory[cls] = current_paths


# 3. 把“按类别存的字典”展开成统一数组。
# 这样后面就能直接切分训练集和测试集。
X = []
y = []
X_addr = []

for cls in categories:
    for img in images[cls]:
        X.append(img)
        y.append(cls)

for cls in categories:
    for img_path in images_directory[cls]:
        X_addr.append(img_path)

X = np.array(X)
y = np.array(y)
X_addr = np.array(X_addr)


# 4. 把全量数据按 80% / 20% 切分成训练集和测试集。
# 这里切的是索引，再用索引去取图片、标签和路径。
X_train_ind, X_test_ind, y_train, y_test = train_test_split(
    list(range(y.shape[0])),
    y,
    test_size=0.2,
    random_state=1,
)

X_train_addr = X_addr[X_train_ind]
X_train = X[X_train_ind]

X_test_addr = X_addr[X_test_ind]
X_test = X[X_test_ind]


# 5. 把训练集重新按类别写入目录。
# 后续训练 Notebook 就直接按目录结构读取。
for i, img in enumerate(X_train):
    try:
        os.mkdir(f"../dataset/Train/{y_train[i]}")
    except FileExistsError:
        pass

    filename = X_train_addr[i][17:].split("/")[1]
    address = f"../dataset/Train/{y_train[i]}/{filename}"
    cv2.imwrite(address, np.array(img))


# 6. 把测试集重新按类别写入目录。
for i, img in enumerate(X_test):
    try:
        os.mkdir(f"../dataset/Test/{y_test[i]}")
    except FileExistsError:
        pass

    filename = X_test_addr[i][17:].split("/")[1]
    address = f"../dataset/Test/{y_test[i]}/{filename}"
    cv2.imwrite(address, np.array(img))


# 一句话理解这份脚本：
# 它的作用不是训练模型，而是把原始图片整理成标准的 Train / Test 目录结构。
