# ricky-ml 机器学习库

一个以传统机器学习算法为主体，同时规划包含基础神经网络和自动微分能力的 Rust 机器学习库。

## 实现状态

**已实现（含示例与测试）**

1. [朴素贝叶斯](docs/01_朴素贝叶斯.md)（Categorical Naive Bayes）
2. [最小二乘法](docs/02_最小二乘法.md)（截断 SVD，`ml-backend`）
3. [线性回归与多项式回归](docs/03_线性回归与多项式回归.md)（含 Ridge 正则化）
4. [二元逻辑回归](docs/04_二元逻辑回归.md)（全批量梯度下降）
5. [最大熵模型](docs/05_最大熵模型.md)（softmax 多分类）

**文档先行，实现待定**

6. [EM 算法与高斯混合模型](docs/06_EM算法与高斯混合模型.md)
7. [隐马尔可夫模型](docs/07_隐马尔可夫模型.md)
8. [自动微分与神经网络](docs/08_自动微分与神经网络.md)

**规划中（暂无文档）**

9. K 近邻算法与距离度量
10. 支持向量机
11. 决策树
12. 集成学习
13. 聚类算法
14. 主成分分析与降维

## 结构

- `crates/ml-core`：基础抽象层（`Matrix` / `Dataset` / `Scalar` / `Backend` / `Predictor` / 激活函数）
- `crates/ml-backend`：计算后端（当前为 nalgebra CPU 后端）
- `crates/ml-classical`：经典算法实现与示例
