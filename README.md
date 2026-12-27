# MNIST Optimization Study

基于 NumPy 与 PyTorch 的手写数字分类模型优化及泛化能力研究。

## 1. Project Overview

本项目以 MNIST 手写数字数据集为研究对象，
通过从零实现经典机器学习模型以及设计对照实验，
研究不同优化策略、模型复杂度和正则化方法
对分类性能、训练效率及泛化能力的影响。

## 2. Research Questions

- 不同优化算法对模型收敛速度和训练稳定性有什么影响？
- 网络规模变化如何影响模型性能与计算成本？
- L2 正则化和 Dropout 能否改善模型泛化能力？
- 不同模型在哪些数字类别上容易产生误分类？

## 3. Planned Models

- Softmax Logistic Regression (NumPy)
- Multi-Layer Perceptron (NumPy)
- Multi-Layer Perceptron (PyTorch)

## 4. Planned Experiments

- Optimization Algorithm Comparison
- Network Capacity Analysis
- Regularization Analysis
- Classification Error Analysis

## 5. Technology Stack

- Python
- NumPy
- PyTorch
- Scikit-learn
- Matplotlib

## 6. Project Status

Currently under development.