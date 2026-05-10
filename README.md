# ADMM-Double-Sparse-PCA: 鲁棒特征筛选与图像降维

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python: 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)

本仓库提供了一种基于 **交替方向乘子法 (ADMM)** 的双稀疏主成分分析 (Double Sparse PCA) 实现。该算法通过结合 $\ell_{2,1}$ 范数（行稀疏）和 $\ell_{1,1}$ 范数（元素稀疏），在实现全局特征筛选的同时，提供了极致的局部去噪能力和物理可解释性。

## 🌟 核心特性

- **双稀疏约束**：
  - **$\ell_{2,1}$ 范数**：诱导载荷矩阵（Loading Matrix）产生一致稀疏模式，实现特征的全局剔除。
  - **$\ell_{1,1}$ 范数**：实现单主成分内部的精细化去噪。
- **自适应激进惩罚机制**：针对 MNIST 等具有明显前景/背景分布的数据，设计了基于能量分布的自适应惩罚权重，能够在极度稀疏的情况下保护核心语义特征。
- **高效优化框架**：采用外层块坐标下降 (BCD) 结合内层单步交替 ADMM 的混合优化策略，保证了非凸流形约束下的收敛稳定性。
- **极致可解释性**：提供了 90% 能量集中度、前景载荷占比、稀疏一致率等量化指标评估。

## 理论背景

### 优化目标
$$\min_{U,B,W} \|X - UB^T\|_F^2 + \alpha\|B\|_{2,1} + \beta\|W\|_{1,1} \quad \text{s.t.} \quad B = W, \ U^T U = I_q$$

该模型利用 ADMM 将相互耦合的非光滑正则项解耦到变量 $B$ 和 $W$ 上，通过引入对偶变量 $\Gamma$ 进行交替求解。

## 🚀 快速开始

### 环境依赖
```bash
pip install numpy matplotlib scikit-learn torchvision torch
