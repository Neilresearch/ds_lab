# Lab 练习题

## A. 手写决策树

1. 在 `DecisionTreeScratch._best_split` 中打印每次选择的 `feature` 和 `threshold`。前 3 层最常用哪些特征？
2. 把 `max_depth=None` 改成 `max_depth=1,2,3,5,8`，记录 train/val/test accuracy。哪个深度开始明显过拟合？
3. 把 `min_samples_leaf` 改成 `1,3,8,20`。它和 `max_depth` 都是预剪枝，但约束方式有什么不同？

## B. 后剪枝

1. 在 `prune_with_validation` 前后分别计算测试集准确率。后剪枝是否总是提升测试集表现？
2. 把验证集比例从 20% 改成 10% 或 30%。后剪枝结果是否稳定？
3. 思考：为什么后剪枝不能直接用测试集做决策？

## C. Boosting

1. 对 `clean.csv`、`medium_noise.csv`、`high_noise.csv` 分别测试 `n_estimators=5,20,50,100`。
2. 观察高噪声数据：训练准确率上升时，测试准确率是否同步上升？
3. 修改 `learning_rate=0.2,0.5,1.0`。学习率降低后，需要更多弱学习器吗？

## D. 随机森林

1. 测试 `n_estimators=5,20,100,200`。树越多是否一定明显更好？
2. 把 `max_features` 改成 `1,2,4,7`。随机性太强或太弱分别会怎样？
3. 比较随机森林和深树在三份数据上的 train/test gap。哪个更稳定？

## E. sklearn 对照

1. 在 `scripts/03_sklearn_lab.py` 中加入 `criterion="entropy"` 的决策树，和默认 Gini 比较。
2. 给 `RandomForestClassifier` 加 `oob_score=True`，查看袋外分数和验证集分数是否接近。
3. 用 `model.feature_importances_` 查看重要特征。噪声特征是否被模型赋予了重要性？

## 提交物建议

- 一张表：每个模型在三份数据上的 train/val/test accuracy。
- 一张图：`tree_ensembles/outputs/decision_boundaries.png`。
- 一段总结：每个模型什么时候适合，什么时候容易失败。
