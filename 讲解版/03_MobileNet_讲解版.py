"""
CTCB 项目讲解版 03
主题：MobileNet 训练流程的核心逻辑说明

原始对应文件：
codes/Classification Phase - MobileNet (Model 1).ipynb
"""

import os
import cv2
import numpy as np
import collections
from random import choices
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.applications import MobileNet
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Flatten
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical
import tensorflow as tf


# 1. 读取已经处理好的训练集。
# 注意：这里读的是 dataset-processed，而不是最原始数据。
categories = list(os.listdir("../dataset-processed/Train"))

images = {}
images_directory = {}

for dirname in os.listdir("../dataset-processed/Train"):
    directory = "../dataset-processed/Train/" + dirname
    if os.path.isdir(directory):
        current_images = []
        current_paths = []

        for filename in os.listdir(directory):
            if "jpg" in filename or "png" in filename:
                addr = directory + "/" + filename
                image = cv2.imread(addr, 0)
                image = image / 255.0
                current_images.append(image)
                current_paths.append(addr)

        images[dirname] = current_images
        images_directory[dirname] = current_paths


# 2. 整理成统一数组。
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


# 3. 再从训练集中切一小部分做验证集。
X_train_ind, X_val_ind, y_train, y_val = train_test_split(
    list(range(y.shape[0])),
    y,
    test_size=0.01,
    random_state=1,
)

X_train_addr = X_addr[X_train_ind]
X_train = X[X_train_ind]
X_val = X[X_val_ind]


# 4. 数据增强器。
# 作用是人为制造更多变形后的样本。
demo_datagen = ImageDataGenerator(
    rotation_range=90,
    width_shift_range=0.2,
    height_shift_range=0.2,
    zoom_range=0.2,
    fill_mode="nearest",
    horizontal_flip=True,
    vertical_flip=True,
)


def generate_image(img, label, count):
    """
    基于一张图像生成若干增强图像。
    """
    new_X_train = []
    new_y_train = []
    i = 0
    label = np.array(label).reshape((1,))

    flow = demo_datagen.flow(img.reshape((1, img.shape[0], img.shape[1], 1)), label, batch_size=12)
    for batch, ind in flow:
        if i >= count:
            break
        new_X_train.append(batch.reshape((batch.shape[1], batch.shape[2])))
        new_y_train.append(ind[0])
        i += 1

    return np.array(new_X_train), np.array(new_y_train)


def rebalance_dataset(X_train, y_train):
    """
    解决类别不平衡：
    - 样本过多的类别：随机下采样
    - 样本过少的类别：数据增强上采样
    """
    new_X = []
    new_y = []
    new_X_addr = []
    counter = collections.Counter(y_train)
    target_count = np.round(np.mean(list(counter.values())))

    for cls in categories:
        if counter[cls] > target_count:
            select_prob = (target_count / counter[cls]) + 0.3
            for ind, x in enumerate(X_train):
                if y_train[ind] == cls:
                    if choices([1, 0], [select_prob, 1 - select_prob]) == [1]:
                        new_X.append(x)
                        new_y.append(cls)
                        new_X_addr.append(X_train_addr[ind])

        elif counter[cls] < target_count:
            generate_number = int(np.round(target_count / counter[cls]))
            for ind, x in enumerate(X_train):
                if y_train[ind] == cls:
                    n_x, _ = generate_image(x, y_train[ind], generate_number)
                    for xx in n_x:
                        new_X.append(xx)
                        new_y.append(cls)
                        new_X_addr.append(X_train_addr[ind])
                    new_X.append(x)
                    new_y.append(cls)
                    new_X_addr.append(X_train_addr[ind])

    return np.array(new_X), np.array(new_y), np.array(new_X_addr)


new_X_train, new_y_train, new_X_addr = rebalance_dataset(X_train, y_train)


def gray_to_3channel(X):
    """
    MobileNet 需要 3 通道输入。
    这里把灰度图复制三次，变成伪 RGB。
    """
    result = []
    for x in X:
        result.append(cv2.merge([x, x, x]))
    return np.array(result)


# 5. 标签编码。
encoder = LabelEncoder()
encoder.fit(new_y_train)

encoded_labels_train = encoder.transform(new_y_train)
encoded_labels_val = encoder.transform(y_val)

one_hot_labels_train = to_categorical(encoded_labels_train, num_classes=len(categories))
one_hot_labels_val = to_categorical(encoded_labels_val, num_classes=len(categories))


# 6. 构建 MobileNet 微调模型。
base_model = MobileNet(input_shape=(150, 150, 3), include_top=False, weights="imagenet")
output = GlobalAveragePooling2D()(base_model.output)
output = Dense(32, activation="relu")(output)
output = Dense(16, activation="relu")(output)
output = Dense(10, activation="softmax")(output)
model = Model(inputs=[base_model.input], outputs=output)


def scheduler(epoch, lr):
    if epoch < 5:
        return lr
    return lr * tf.math.exp(-0.1)


checkpoint = ModelCheckpoint(
    "../weights/Model1 - MobileNet/callback.h5",
    monitor="val_loss",
    save_best_only=True,
    verbose=1,
)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="binary_crossentropy",
    metrics=["accuracy"],
)

history = model.fit(
    gray_to_3channel(new_X_train),
    one_hot_labels_train,
    validation_data=(gray_to_3channel(X_val), one_hot_labels_val),
    epochs=40,
    callbacks=[tf.keras.callbacks.LearningRateScheduler(scheduler), checkpoint],
    verbose=1,
)


# 7. 如果不想自己训练，也可以直接加载项目给好的权重。
model.load_weights("../weights/Model1 - MobileNet/mobilenet.h5")


# 8. 原 Notebook 后面还有一部分：
# 从深度模型中间层提特征 -> PCA 降维 -> 用 XGBoost / RF / SVM 等传统分类器做对比实验。
# 这部分的意义是：验证“深度特征 + 传统分类器”是否也能取得较好效果。
