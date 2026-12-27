import gzip
import struct
from pathlib import Path

import numpy as np


# 获取项目根目录
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# MNIST 数据集目录
DATA_DIR = PROJECT_ROOT / "data" / "mnist"


def load_images(path):
    """读取 MNIST 图像文件"""

    with gzip.open(path, "rb") as f:

        # 读取文件头
        magic, num_images, rows, cols = struct.unpack(
            ">IIII", f.read(16)
        )

        if magic != 2051:
            raise ValueError("Invalid MNIST image file")

        images = np.frombuffer(
            f.read(), dtype=np.uint8
        )

        images = images.reshape(num_images, rows * cols)

    return images.astype(np.float32) / 255.0


def load_labels(path):
    """读取 MNIST 标签文件"""

    with gzip.open(path, "rb") as f:

        magic, num_labels = struct.unpack(
            ">II", f.read(8)
        )

        if magic != 2049:
            raise ValueError("Invalid MNIST label file")

        labels = np.frombuffer(
            f.read(), dtype=np.uint8
        )

    if len(labels) != num_labels:
        raise ValueError("Label count mismatch")

    return labels


def load_mnist():
    """读取完整 MNIST 数据集"""

    x_train = load_images(
        DATA_DIR / "train-images-idx3-ubyte.gz"
    )

    y_train = load_labels(
        DATA_DIR / "train-labels-idx1-ubyte.gz"
    )

    x_test = load_images(
        DATA_DIR / "t10k-images-idx3-ubyte.gz"
    )

    y_test = load_labels(
        DATA_DIR / "t10k-labels-idx1-ubyte.gz"
    )

    return x_train, y_train, x_test, y_test