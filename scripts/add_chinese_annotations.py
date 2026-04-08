import copy
import json
from pathlib import Path


ROOT = Path(r"C:\Users\17837\Desktop\CTCB-main")
CODES = ROOT / "codes"


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line if line.endswith("\n") else line + "\n" for line in text.strip().splitlines()],
    }


def set_code_prefix(cell: dict, comment: str) -> None:
    source = "".join(cell.get("source", []))
    prefix = "\n".join([f"# {line}" for line in comment.strip().splitlines()]) + "\n"
    if source.startswith(prefix):
        return
    cell["source"] = (prefix + source).splitlines(keepends=True)


def replace_code(cell: dict, new_source: str) -> None:
    cell["cell_type"] = "code"
    cell["execution_count"] = None
    cell["metadata"] = {}
    cell["outputs"] = []
    cell["source"] = new_source.splitlines(keepends=True)


def insert_markdown_before(nb: dict, cell_index: int, text: str) -> None:
    existing = nb["cells"][cell_index - 1] if cell_index > 0 else None
    if existing and existing.get("cell_type") == "markdown":
        existing_text = "".join(existing.get("source", []))
        if text.strip() in existing_text:
            return
    nb["cells"].insert(cell_index, md_cell(text))


def normalize_code_like_markdown(nb: dict) -> None:
    code_markers = (
        "import ",
        "from ",
        "def ",
        "for ",
        "while ",
        "if ",
        "elif ",
        "else:",
        "try:",
        "except",
        "return ",
        "plt.",
        "cv2.",
        "np.",
        "tf.",
        "keras.",
        "model.",
        "mobilenetmodel.",
        "encoder.",
        "disp.",
        "checkpoint",
        "filepath",
        "history =",
        "Categories =",
        "X =",
        "y =",
        "X_addr =",
        "images =",
        "images_directory =",
        "countofallimages =",
        "counter =",
        "new_X_train",
        "new_layer =",
        "pca =",
        "clf =",
        "neigh =",
        "xgb_cl =",
        "opt =",
    )

    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "markdown":
            continue
        text = "".join(cell.get("source", []))
        stripped = text.lstrip()
        if any(marker in text for marker in code_markers):
            cell["cell_type"] = "code"
            cell["execution_count"] = None
            cell["metadata"] = {}
            cell["outputs"] = []
            continue
        # 如果 markdown 单元只有 Python 注释行，也把它视为代码注释单元。
        lines = [line for line in text.splitlines() if line.strip()]
        if lines and all(line.lstrip().startswith("#") for line in lines):
            if any("中文说明" not in line for line in lines):
                cell["cell_type"] = "code"
                cell["execution_count"] = None
                cell["metadata"] = {}
                cell["outputs"] = []


def annotate_preprocessing_phase_1() -> None:
    path = CODES / "Preprocessing Phase #1 - Split and Save training and test data to a directory.ipynb"
    nb = json.loads(path.read_text(encoding="utf-8"))

    original = copy.deepcopy(nb)

    # 给关键代码加中文注释
    set_code_prefix(nb["cells"][10], "按类别遍历原始数据集，读取图片内容和原始文件路径。\n后面既要处理图片本身，也要把拆分后的图片重新保存到新目录。")
    set_code_prefix(nb["cells"][14], "把按类别存放的数据拍平成统一的样本数组。\nX 保存图片，y 保存类别名，X_addr 保存原图路径，便于后续切分和写回磁盘。")
    set_code_prefix(nb["cells"][18], "使用 8:2 的比例把整个数据集拆成训练集和测试集。\n这里保存的是索引，再用索引回取图片、标签和路径，保证三者一一对应。")
    replace_code(
        nb["cells"][25],
        """# 把训练集样本按类别写入 ../dataset/Train/ 目录。
# 每个类别一个文件夹，后续模型训练就直接按这个目录结构读取。
for i , img in enumerate(X_train):
    try:
        os.mkdir(f'../dataset/Train/{y_train[i]}')
    except:
        pass
    address = f'../dataset/Train/{y_train[i]}/{X_train_addr[i][17:].split("/")[1]}'
    cv2.imwrite(address, np.array(img))
""",
    )
    replace_code(
        nb["cells"][26],
        """# 把测试集样本按类别写入 ../dataset/Test/ 目录。
# 至此，项目完成了第一阶段的数据集拆分。
for i , img in enumerate(X_test):
    try:
        os.mkdir(f'../dataset/Test/{y_test[i]}')
    except:
        pass
    address = f'../dataset/Test/{y_test[i]}/{X_test_addr[i][17:].split("/")[1]}'
    cv2.imwrite(address, np.array(img))
""",
    )

    # 在关键节点前插入说明 markdown
    inserts = [
        (10, "## 中文说明：读取原始数据\n这里把 `../org_dataset` 下每个类别文件夹中的图片读入内存，并同时保存图片路径。"),
        (15, "## 中文说明：整理成模型可用的数组\n前面 `images` 是按类别存的字典，这里把它改造成统一的 `X / y / X_addr` 三个数组。"),
        (19, "## 中文说明：训练集 / 测试集切分\n这一步是整个项目的第一道正式预处理，生成后续目录版数据集。"),
        (26, "## 中文说明：把拆分结果落盘\n训练集和测试集会分别写到 `dataset/Train` 与 `dataset/Test` 中，供下一份 Notebook 继续处理。"),
    ]
    offset = 0
    for index, text in inserts:
        insert_markdown_before(nb, index + offset, text)
        offset += 1

    if nb != original:
        normalize_code_like_markdown(nb)
        path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")


def annotate_preprocessing_phase_2() -> None:
    path = CODES / "Preprocessing Phase #2 - Equalization of image sizes.ipynb"
    nb = json.loads(path.read_text(encoding="utf-8"))
    original = copy.deepcopy(nb)

    set_code_prefix(nb["cells"][8], "根据图片四周边缘像素的平均值，估算整张图的背景色。\n这样在补边时可以尽量保持原图风格，而不是直接补纯黑或纯白。")
    set_code_prefix(nb["cells"][10], "把任意长宽比的图片补成正方形，并统一成 150x150。\n如果原图太大就缩小，如果太小就补边，保证所有图片尺寸一致。")
    set_code_prefix(nb["cells"][16], "读取第一阶段生成的训练集目录。")
    set_code_prefix(nb["cells"][20], "再次拍平训练集，方便统一遍历并保存处理后的图片。")
    set_code_prefix(nb["cells"][21], "对训练集每张图片执行：估算背景色 -> 补成正方形 -> 统一到 150x150 -> 写入 dataset-processed/Train。")
    set_code_prefix(nb["cells"][24], "读取第一阶段生成的测试集目录。")
    set_code_prefix(nb["cells"][26], "拍平测试集，准备做与训练集相同的尺寸标准化处理。")
    set_code_prefix(nb["cells"][27], "对测试集执行与训练集相同的标准化流程，输出到 dataset-processed/Test。")

    inserts = [
        (8, "## 中文说明：定义尺寸统一函数\n这一部分是整个预处理阶段最核心的逻辑，负责解决原始显微图尺寸不一致的问题。"),
        (16, "## 中文说明：处理训练集\n从 `dataset/Train` 读取拆分好的训练图片，准备统一成固定大小。"),
        (24, "## 中文说明：处理测试集\n训练集和测试集使用完全相同的尺寸标准化方式，避免评估阶段分布不一致。"),
    ]
    offset = 0
    for index, text in inserts:
        insert_markdown_before(nb, index + offset, text)
        offset += 1

    if nb != original:
        normalize_code_like_markdown(nb)
        path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")


def annotate_mobilenet() -> None:
    path = CODES / "Classification Phase - MobileNet (Model 1).ipynb"
    nb = json.loads(path.read_text(encoding="utf-8"))
    original = copy.deepcopy(nb)

    targets = {
        13: "读取已经完成尺寸统一的训练集图片。\n这里按灰度图读取，并归一化到 0~1，方便后续神经网络训练。",
        18: "把训练集整理成 `X / y / X_addr` 三个数组，后面所有训练步骤都会基于这三个变量。",
        22: "从训练集中再划出一小部分验证集。\n训练时用训练集更新参数，用验证集观察是否过拟合。",
        27: "读取处理后的测试集，用于最终评估模型效果。",
        28: "将测试集也整理成统一数组结构。",
        34: "定义单张图片的数据增强函数。\n它会基于一张原图生成若干变形后的新图，用于补足样本较少的类别。",
        35: "按类别做样本均衡：\n样本过多的类别做随机下采样，样本过少的类别做数据增强上采样。",
        37: "这里定义具体的数据增强策略，例如旋转、平移、缩放、翻转。",
        42: "MobileNet 预训练权重要求 3 通道输入。\n原始数据是灰度图，所以这里把单通道复制成 3 通道。",
        45: "如果要给传统机器学习模型使用，也可以保留 1 通道格式。这里提供一个 reshape 工具函数。",
        47: "把字符串类别编码成整数，再转成 One-Hot。\n神经网络训练时不能直接使用文本标签。",
        51: "把模型输出的概率向量还原成类别下标。",
        53: "构建 MobileNet 微调模型：\n以 ImageNet 预训练 MobileNet 为特征提取器，再接上当前任务的分类头。",
        54: "定义学习率调度器。\n训练前 5 轮保持不变，之后逐步衰减学习率。",
        55: "编译并训练模型，同时保存验证集表现最好的权重。",
        59: "如果不重新训练，也可以直接加载作者已经训练好的 MobileNet 权重文件。",
        61: "在测试集上评估模型，并输出分类报告和混淆矩阵。",
        63: "提取深度模型中间层特征，把它当作传统机器学习模型的输入特征。",
        64: "用 PCA 降维，减少特征维度和噪声。",
        65: "使用 XGBoost 对深度特征做分类，对比纯神经网络方案。",
        66: "使用随机森林对深度特征做分类。",
        67: "使用 KNN 对深度特征做分类。",
        68: "使用朴素贝叶斯对深度特征做分类。",
        69: "使用 SVM 对深度特征做分类。",
        70: "使用多层感知机（MLP）对深度特征做分类。",
    }
    for index, comment in targets.items():
        set_code_prefix(nb["cells"][index], comment)

    replace_code(
        nb["cells"][11],
        """Categories = list(os.listdir("../dataset-processed/Train"))
Categories
""",
    )
    replace_code(
        nb["cells"][13],
        """# 读取已经完成尺寸统一的训练集图片。
# 这里按灰度图读取，并归一化到 0~1，方便后续神经网络训练。
images = {} # A dictionary with 10 keys includes the class names and each value is a list of images
images_directory = {} # like images, just save image address instead of image
for dirname in os.listdir("../dataset-processed/Train/"):
    dir = "../dataset-processed/Train/"+dirname
    if os.path.isdir(dir):
        imags = []
        imgs_directory = []
        for i, filename in enumerate(os.listdir(dir)):
          if 'jpg' in filename or 'png' in filename:
              addr = dir+"/"+filename
              image = cv2.imread(addr,0)
              image = image/255.0
              imags.append(image)
              imgs_directory.append(addr)
        images[dirname] = imags
        images_directory[dirname] = imgs_directory
""",
    )
    replace_code(
        nb["cells"][27],
        """# 读取处理后的测试集，用于最终评估模型效果。
images = {}
images_directory = {}
for dirname in os.listdir("../dataset-processed/Test"):
    dir = "../dataset-processed/Test/"+dirname
    if os.path.isdir(dir):
        imags = []
        imgs_directory = []
        for i, filename in enumerate(os.listdir(dir)):
          if 'jpg' in filename or 'png' in filename:
              addr = dir+"/"+filename
              image = cv2.imread(addr,0)
              image = image/255.0
              imags.append(image)
              imgs_directory.append(addr)
        images[dirname] = imags
        images_directory[dirname] = imgs_directory
""",
    )
    replace_code(
        nb["cells"][55],
        """# 编译并训练模型，同时保存验证集表现最好的权重。
opt = tf.keras.optimizers.Adam(learning_rate=0.001)

filepath = '../weights/Model1 - MobileNet/callback.h5'

checkpoint = ModelCheckpoint(filepath, 
                                monitor = 'val_loss', 
                                save_best_only=True, 
                                verbose = 1)

mobilenetmodel.compile(optimizer = opt,
                       loss = 'binary_crossentropy',
                       metrics = ['accuracy'])

history = mobilenetmodel.fit(Gray3channel(new_X_train),
                             OneHot_labels_train,
                             validation_data = (Gray3channel(X_val), OneHot_labels_val),
                             epochs = 40,callbacks=[callback,checkpoint],
                             verbose = 1)
""",
    )
    replace_code(
        nb["cells"][59],
        """# 如果不重新训练，也可以直接加载作者已经训练好的 MobileNet 权重文件。
mobilenetmodel.load_weights('../weights/Model1 - MobileNet/mobilenet.h5')
""",
    )
    replace_code(
        nb["cells"][61],
        """# 在测试集上评估模型，并输出分类报告和混淆矩阵。
test_Loss, test_Acc = mobilenetmodel.evaluate(Gray3channel(X_test),OneHot_labels_test)
print('Test Loss:', test_Loss)
print('Test Accuracy :', test_Acc)
Y_pred = mobilenetmodel.predict(Gray3channel(X_test))
Y_pred = encoder.inverse_transform(labelwithoutput(Y_pred))
print(classification_report(y_test, Y_pred,digits=4))
disp = ConfusionMatrixDisplay(confusion_matrix(y_test, Y_pred),display_labels=[cl[:3].upper() for cl in Categories])
fig, ax = plt.subplots(figsize=(10,10))

disp.plot(ax=ax,cmap='Blues')
plt.savefig("../weights/Model1 - MobileNet/MobileNet-Confusion.svg")
plt.show()
""",
    )

    inserts = [
        (13, "## 中文说明：加载处理后的训练数据\n这里读的是 `dataset-processed/Train`，也就是已经完成尺寸统一的数据。"),
        (34, "## 中文说明：类别均衡与数据增强\n这个部分的目标是缓解类别不平衡问题，让训练更稳定。"),
        (47, "## 中文说明：标签编码与输入格式转换\n这是进入深度学习模型之前的最后一步数据准备。"),
        (53, "## 中文说明：搭建并训练 MobileNet\n这里是 Model 1 的主体。"),
        (61, "## 中文说明：测试评估与传统机器学习对比\n先评估 MobileNet，再拿其中间层特征给传统分类器使用。"),
    ]
    offset = 0
    for index, text in inserts:
        insert_markdown_before(nb, index + offset, text)
        offset += 1

    if nb != original:
        normalize_code_like_markdown(nb)
        path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")


def annotate_mobilenetv2() -> None:
    path = CODES / "Classification Phase - MobilenetV2 (Model 2).ipynb"
    nb = json.loads(path.read_text(encoding="utf-8"))
    original = copy.deepcopy(nb)

    targets = {
        6: "读取处理后的训练集图片。\n这个 Notebook 原本是在 Google Colab + Google Drive 环境下运行的。",
        9: "把训练集转成统一数组格式，便于后续切分和训练。",
        12: "从训练集中再切出少量验证集，训练时用于监控泛化效果。",
        16: "读取处理后的测试集。",
        17: "把测试集转成统一数组格式。",
        22: "定义数据增强函数，为少样本类别生成新样本。",
        23: "执行类别均衡：多数类下采样，少数类上采样。",
        24: "定义图像增强参数，和 Model 1 基本一致。",
        29: "把灰度图复制成 3 通道，以适配 ImageNet 预训练的 MobileNetV2。",
        31: "提供 1 通道 reshape 工具函数。",
        33: "把类别文本标签编码成神经网络可使用的 One-Hot 标签。",
        37: "把模型输出概率向量转换回类别编号。",
        39: "构建 MobileNetV2 微调模型。\n这里额外冻结了前面大部分层，只训练后部与新分类头。",
        40: "定义学习率衰减策略。",
        41: "编译并训练 MobileNetV2，同时保存最佳权重。",
        43: "在测试集上评估 MobileNetV2，并输出分类报告。",
        44: "提取 MobileNetV2 中间层特征，供传统机器学习分类器使用。",
        45: "先用 PCA 对深度特征做降维。",
        46: "使用 XGBoost 做分类对比。",
        47: "使用随机森林做分类对比。",
        48: "使用 KNN 做分类对比。",
        49: "使用朴素贝叶斯做分类对比。",
        50: "使用 SVM 做分类对比。",
    }
    for index, comment in targets.items():
        set_code_prefix(nb["cells"][index], comment)

    replace_code(
        nb["cells"][0],
        """# 原始版本在 Google Colab 中挂载 Google Drive。
# 如果你在本地运行这个项目，这个单元可以直接跳过。
""",
    )
    replace_code(
        nb["cells"][5],
        """Categories = list(os.listdir("../dataset-processed/Train"))
Categories
""",
    )
    replace_code(
        nb["cells"][6],
        """# 读取处理后的训练集图片。
# 这个 Notebook 原本是在 Google Colab + Google Drive 环境下运行的。
images = {}
images_directory = {}
for dirname in os.listdir("../dataset-processed/Train"):
    dir = "../dataset-processed/Train/"+dirname
    if os.path.isdir(dir):
        imags = []
        imgs_directory = []
        for i, filename in enumerate(os.listdir(dir)):
          if 'jpg' in filename or 'png' in filename:
              addr = dir+"/"+filename
              image = cv2.imread(addr,0)
              image = image/255.0
              imags.append(image)
              imgs_directory.append(addr)
        images[dirname] = imags
        images_directory[dirname] = imgs_directory
""",
    )
    replace_code(
        nb["cells"][16],
        """# 读取处理后的测试集。
images = {}
images_directory = {}
for dirname in os.listdir("../dataset-processed/Test"):
    dir = "../dataset-processed/Test/"+dirname
    if os.path.isdir(dir):
        imags = []
        imgs_directory = []
        for i, filename in enumerate(os.listdir(dir)):
          if 'jpg' in filename or 'png' in filename:
              addr = dir+"/"+filename
              image = cv2.imread(addr,0)
              image = image/255.0
              imags.append(image)
              imgs_directory.append(addr)
        images[dirname] = imags
        images_directory[dirname] = imgs_directory
""",
    )
    replace_code(
        nb["cells"][41],
        """# 编译并训练 MobileNetV2，同时保存最佳权重。
opt = tf.keras.optimizers.Adam(learning_rate=0.001)
filepath = '../weights/Model2 - MobileNetV2/callback.h5'
checkpoint = ModelCheckpoint(filepath, 
                                monitor = 'val_loss', 
                                save_best_only=True, 
                                verbose = 1)
model.compile(optimizer = opt,
                       loss = 'binary_crossentropy',
                       metrics = ['accuracy'])

history = model.fit(Gray3channel(new_X_train),OneHot_labels_train, validation_data = (Gray3channel(X_val), OneHot_labels_val),epochs = 40,callbacks=[callback,checkpoint],verbose = 1)
""",
    )
    replace_code(
        nb["cells"][42],
        """# 如果不重新训练，也可以直接加载仓库中提供的 MobileNetV2 权重。
model.load_weights('../weights/Model2 - MobileNetV2/mobilenetv2.h5')
""",
    )
    replace_code(
        nb["cells"][43],
        """# 在测试集上评估 MobileNetV2，并输出分类报告。
test_Loss, test_Acc = model.evaluate(Gray3channel(X_test),OneHot_labels_test)
print('Test Loss:', test_Loss)
print('Test Accuracy :', test_Acc)
Y_pred = model.predict(Gray3channel(X_test))
Y_pred = encoder.inverse_transform(labelwithoutput(Y_pred))
print(classification_report(y_test, Y_pred))
disp = ConfusionMatrixDisplay(confusion_matrix(y_test, Y_pred))
disp.plot()
plt.savefig("../weights/Model2 - MobileNetV2/MobileNetV2-Confusion.svg")
plt.show()
""",
    )

    inserts = [
        (6, "## 中文说明：加载预处理后的数据\n这一版模型在整体流程上与 Model 1 相同，只是主干网络换成了 MobileNetV2。"),
        (22, "## 中文说明：数据增强与类别均衡\n逻辑和 MobileNet 版本基本一致。"),
        (39, "## 中文说明：搭建并训练 MobileNetV2\n这里是 Model 2 的主体。"),
        (43, "## 中文说明：测试评估与特征迁移\n除了直接评估深度模型，也会把深度特征拿给传统分类器做对比。"),
    ]
    offset = 0
    for index, text in inserts:
        insert_markdown_before(nb, index + offset, text)
        offset += 1

    if nb != original:
        normalize_code_like_markdown(nb)
        path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    annotate_preprocessing_phase_1()
    annotate_preprocessing_phase_2()
    annotate_mobilenet()
    annotate_mobilenetv2()
