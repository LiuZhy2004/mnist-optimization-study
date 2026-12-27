import gzip
import struct
from pathlib import Path
from sklearn.model_selection import train_test_split
import numpy as np


# 获取项目根目录
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# MNIST 数据集目录
DATA_DIR = PROJECT_ROOT / "data"


def load_images(path):
    """读取 MNIST 图像文件"""

    with gzip.open(path, "rb") as f:

        # 读取文件头
        magic, num_images, rows, cols = struct.unpack(
            ">IIII", f.read(16)
        )
        # 图片文件魔数固定是2051
        if magic != 2051:
            raise ValueError("Invalid MNIST image file")

        images = np.frombuffer(
            f.read(), dtype=np.uint8
        )
        # 把数组转化成图像
        images = images.reshape(num_images, rows * cols)
    # 归一化
    return images.astype(np.float32) / 255.0


def load_labels(path):
    """读取 MNIST 标签文件"""

    with gzip.open(path, "rb") as f:

        magic, num_labels = struct.unpack(
            ">II", f.read(8)
        )
        # 标签文件魔数固定是 2049
        if magic != 2049:
            raise ValueError("Invalid MNIST label file")

        labels = np.frombuffer(
            f.read(), dtype=np.uint8
        )

    if len(labels) != num_labels:
        raise ValueError("Label count mismatch")

    return labels


def load_mnist(
    data_dir=DATA_DIR,
    val_size=5000,
    split_seed=42
):
    """
    加载 MNIST 数据集

    返回：
        x_train, y_train: 训练集
        x_val, y_val: 验证集
        x_test, y_test: 测试集
    """

    data_dir = Path(data_dir)

    # 读取原始训练集
    x_train_all = load_images(
        data_dir / "train-images-idx3-ubyte.gz"
    )

    y_train_all = load_labels(
        data_dir / "train-labels-idx1-ubyte.gz"
    )

    # 读取官方测试集
    x_test = load_images(
        data_dir / "t10k-images-idx3-ubyte.gz"
    )

    y_test = load_labels(
        data_dir / "t10k-labels-idx1-ubyte.gz"
    )

    # 检查图像与标签数量
    if len(x_train_all) != len(y_train_all):
        raise ValueError("训练集数据错误")

    if len(x_test) != len(y_test):
        raise ValueError("测试集数据错误")

    if not 0 < val_size < len(x_train_all):
        raise ValueError("验证集数据错误")

    # 划分训练集和验证集
    x_train, x_val, y_train, y_val = train_test_split(
        x_train_all,
        y_train_all,
        test_size=val_size,
        random_state=split_seed,
        stratify=y_train_all
    )

    return x_train, y_train, x_val, y_val, x_test, y_test