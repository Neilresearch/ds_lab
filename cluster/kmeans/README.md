# KMeans Lab

这个 lab 用 NumPy 从零实现 KMeans，重点是理解硬聚类、簇中心更新和 inertia 目标。

## 模型解决什么问题

KMeans 把没有标签的数据分成 `K` 个簇。每个样本被分配到一个最近的簇中心，因此它是硬聚类模型。

## 数学目标

给定样本矩阵 `X`，KMeans 最小化簇内平方距离和：

```text
J = sum_i ||x_i - mu_{c_i}||^2
```

参数含义：

- `c_i`：样本 `x_i` 的簇编号。
- `mu_k`：第 k 个簇中心。
- `J`：inertia，越小表示样本越靠近自己的簇中心。

## 训练算法

KMeans 使用交替优化：

Assignment step：固定中心，把每个样本分到最近的中心。

```text
c_i = argmin_k ||x_i - mu_k||^2
```

Update step：固定簇标签，把每个中心更新为该簇样本均值。

```text
mu_k = mean({x_i : c_i = k})
```

这个过程重复到中心移动量小于 `tol`，或达到 `max_iter`。

## 预测算法

对新样本计算到所有中心的距离，选择最近中心：

```text
predict(x) = argmin_k ||x - mu_k||^2
```

## 输入输出形状

- 输入 `X`: `(n_samples, n_features)`。
- `cluster_centers_`: `(n_clusters, n_features)`。
- `labels_`: `(n_samples,)`。
- `transform(X)`: `(n_samples, n_clusters)`，表示样本到各中心的欧氏距离。

## 运行

```bash
cd /home/neilresearch/workspace/ds_lab
python -B cluster/kmeans/test_kmeans.py
python -B cluster/kmeans/lab.py
```

## 观察重点

1. 每轮 inertia 是否不增加。
2. 初始化中心不同，最终簇是否可能不同。
3. KMeans 对球形、大小相近的簇更适合，对椭圆形或密度差异大的簇更容易失败。
4. 与 GMM 相比，KMeans 给硬标签；GMM 给软责任度。


## 练习题

1. 把 `n_clusters` 从 2 改成 3 或 4，观察 inertia 一定会下降吗？这是否代表聚类更有意义？
2. 修改 `random_state`，观察初始化改变后最终中心是否变化。
3. 构造一个长条形或月牙形数据集，观察 KMeans 为什么会失败。
4. 对比 `cluster/GMM`，思考硬标签和软责任度分别适合什么场景。
