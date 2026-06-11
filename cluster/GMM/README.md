# Gaussian Mixture Model Lab

这个 lab 用 NumPy 从零实现 Gaussian Mixture Model（GMM），重点是理解软聚类和 EM 算法。

## 模型解决什么问题

KMeans 给每个样本一个硬标签。GMM 假设数据由多个高斯分布混合生成，并给出每个样本属于每个组件的概率，也就是软标签或责任度。

## 数学目标

给定样本矩阵 `X`，GMM 最大化混合高斯的对数似然：

```text
L = sum_i log(sum_k pi_k * N(x_i | mu_k, Sigma_k))
```

参数含义：

- `pi_k`：第 k 个高斯组件的混合权重，所有权重和为 1。
- `mu_k`：第 k 个组件的均值向量。
- `Sigma_k`：第 k 个组件的协方差矩阵。

## EM 训练算法

直接最大化目标比较难，因为不知道每个样本来自哪个组件。EM 交替做两步：

E-step：用当前参数计算责任度。

```text
gamma[i, k] = pi_k N(x_i | mu_k, Sigma_k) / sum_j pi_j N(x_i | mu_j, Sigma_j)
```

M-step：把责任度当作软计数，重新估计参数。

```text
N_k = sum_i gamma[i, k]
pi_k = N_k / n
mu_k = sum_i gamma[i, k] x_i / N_k
Sigma_k = sum_i gamma[i, k](x_i - mu_k)(x_i - mu_k)^T / N_k + reg_covar I
```

`reg_covar I` 是数值稳定项，避免协方差矩阵奇异。

## 预测算法

- `predict_proba(X)`：返回责任度矩阵，形状是 `(n_samples, n_components)`。
- `predict(X)`：返回责任度最大的组件编号。
- `score_samples(X)`：返回每个样本的 log likelihood。

## 输入输出形状

- 输入 `X`: `(n_samples, n_features)`。
- `weights_`: `(n_components,)`。
- `means_`: `(n_components, n_features)`。
- `covariances_`: `(n_components, n_features, n_features)`。
- `predict_proba(X)`: `(n_samples, n_components)`。

## 运行

```bash
cd /home/neilresearch/workspace/ds_lab
python -B cluster/GMM/test_gmm.py
python -B cluster/GMM/lab.py
```

## 观察重点

1. 每个样本的责任度是否加和为 1。
2. 平均 log likelihood 是否随 EM 迭代不下降。
3. 均值是否靠近可视上明显的高斯团中心。
4. 协方差矩阵是否能表达椭圆形簇，而不是只表达球形簇。

## 和 KMeans 的关系

KMeans 可以看作一种更硬、更受限的聚类思想：每个样本只归一个簇，并且通常隐含各簇近似球形、方差相似。GMM 更灵活，但也更依赖初始化和数值稳定处理。
