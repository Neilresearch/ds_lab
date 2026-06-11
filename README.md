# ds_lab

这个仓库用于按专题学习 data science 和机器学习模型。每个专题 lab 放在独立目录里，源码放在 `src/ds_lab/` 对应子包中。

## 当前 lab

- [tree_ensembles](tree_ensembles/README.md)：从零实现和对照学习决策树、AdaBoost、随机森林。
- [cluster/kmeans](cluster/kmeans/README.md)：从零实现 KMeans，学习硬聚类、中心更新和 inertia。
- [cluster/GMM](cluster/GMM/README.md)：从零实现 Gaussian Mixture Model，学习软聚类和 EM 算法。

## 结构约定

- `tree_ensembles/`：树模型专题的脚本、数据、输出和练习。
- `src/ds_lab/tree_ensembles/`：树模型专题的可复用源码。
- `cluster/kmeans/`：KMeans lab 的实现、测试和学习说明。
- `cluster/GMM/`：Gaussian Mixture Model lab 的实现、测试和学习说明。
- `src/ds_lab/metrics.py`：可跨专题复用的简单评估函数。
- `requirements.txt`：当前所有 lab 共用依赖。
