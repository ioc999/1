"""
CTCB 项目讲解版 04
主题：MobileNetV2 训练流程的核心逻辑说明

原始对应文件：
codes/Classification Phase - MobilenetV2 (Model 2).ipynb
"""

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import ModelCheckpoint


# 这个 Notebook 的整体思路和 MobileNet 版本基本一样。
# 最大区别只有两点：
# 1. 主干网络换成了 MobileNetV2
# 2. 作者额外冻结了前面大部分层，只训练靠后的层和新加的分类头


# 核心模型结构如下：
base_model = MobileNetV2(input_shape=(150, 150, 3), include_top=False, weights="imagenet")

# 冻结前面大多数层，减少需要更新的参数量。
for layer in base_model.layers[0 : len(base_model.layers) - 60]:
    layer.trainable = False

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
    "../weights/Model2 - MobileNetV2/callback.h5",
    monitor="val_loss",
    save_best_only=True,
    verbose=1,
)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="binary_crossentropy",
    metrics=["accuracy"],
)


# 训练时输入的数据准备，与 MobileNet 版本完全类似：
# 1. 从 dataset-processed/Train 读取灰度图
# 2. 再划分验证集
# 3. 做数据增强和类别均衡
# 4. 把灰度图复制成 3 通道
# 5. 把文本标签编码成 One-Hot
# 6. 调用 model.fit(...) 训练


# 同样，如果你不想重新训练，也可以直接加载现成权重。
model.load_weights("../weights/Model2 - MobileNetV2/mobilenetv2.h5")


# 原 Notebook 的后半部分同样做了：
# 深度特征提取 -> PCA -> 传统机器学习分类器对比实验
#
# 所以你可以把这个项目理解成“两层研究目标”：
# 1. 比较 MobileNet 和 MobileNetV2 作为主模型的效果
# 2. 比较深度特征能否支持传统分类器取得好结果
