# 树模型与集成学习 Lab

目标不是只跑高准确率，而是观察这些分类器在不同数据性质下的典型优劣。

## 你会练到什么

- 手写一个简化 CART 决策树：Gini、最优切分、递归建树、预测。
- 用超参数做预剪枝：`max_depth`、`min_samples_leaf`。
- 用验证集做后剪枝：当子树没有带来验证集收益时，把子树替换成叶子。
- 手写 AdaBoost：用带权决策树桩逐轮关注难分样本。
- 手写随机森林：bootstrap 抽样、随机特征子集、多树投票。
- 用 sklearn 的 `DecisionTreeClassifier`、`AdaBoostClassifier`、`RandomForestClassifier` 重做同一批实验。

## 快速开始

```bash
cd /home/neilresearch/workspace/ds_lab
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python tree_ensembles/scripts/01_generate_datasets.py
python tree_ensembles/scripts/02_from_scratch_lab.py
python tree_ensembles/scripts/03_sklearn_lab.py
python tree_ensembles/scripts/04_plot_boundaries.py
```

如果你已经在一个装好 `numpy pandas scikit-learn matplotlib` 的环境里，可以跳过创建虚拟环境。

## 数据集设计

脚本会生成三份数据：

- `tree_ensembles/data/clean.csv`：标签噪声很低，复杂模型更容易获益。
- `tree_ensembles/data/medium_noise.csv`：适中噪声，适合观察泛化能力。
- `tree_ensembles/data/high_noise.csv`：标签噪声较高，深树和 Boosting 更容易追噪声。

特征包含：

- `x1`, `x2`：主要信号特征。
- `cat_A`, `cat_B`, `cat_C`：one-hot 类别特征。
- `noise1`, `noise2`：无关噪声特征，用来观察过拟合和特征随机化的影响。

## 建议实验顺序

1. 运行 `tree_ensembles/scripts/01_generate_datasets.py`，查看三份数据的标签分布。
2. 阅读 [src/ds_lab/tree_ensembles/models.py](/home/neilresearch/workspace/ds_lab/src/ds_lab/tree_ensembles/models.py)，重点看 `_gini`、`_best_split`、`_post_prune`、`AdaBoostScratch.fit`、`RandomForestScratch.fit`。
3. 运行 `tree_ensembles/scripts/02_from_scratch_lab.py`，比较训练集、验证集、测试集准确率。
4. 修改手写模型参数：
   - 深树：观察训练准确率是否接近 1，测试集是否下降。
   - 预剪枝：把 `max_depth` 从 1 改到 8。
   - 后剪枝：比较剪枝前后验证集和测试集表现。
   - AdaBoost：把 `n_estimators` 从 5 改到 100，特别看高噪声数据。
   - 随机森林：把 `n_estimators` 从 5 改到 200，看稳定性。
5. 运行 `tree_ensembles/scripts/03_sklearn_lab.py`，把 sklearn 结果和手写结果放在一起比较。
6. 运行 `tree_ensembles/scripts/04_plot_boundaries.py`，查看 `tree_ensembles/outputs/decision_boundaries.png` 中不同模型的决策边界。

## 观察重点

- 决策树：可解释、能处理非线性规则，但深树高方差，容易记住噪声。
- 预剪枝：训练前限制复杂度，简单直接，但参数太紧会欠拟合。
- 后剪枝：先长大再用验证集删掉无收益子树，通常比盲目限制深度更灵活。
- Boosting：逐步降低偏差，对清洁数据很强，但标签噪声高时会持续关注错标样本。
- 随机森林：通过抽样和随机特征降低方差，通常比单棵树稳定，但可解释性下降。

详细问题见 [exercises.md](/home/neilresearch/workspace/ds_lab/tree_ensembles/exercises.md)。
