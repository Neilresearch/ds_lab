from pathlib import Path
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parent
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib_cache"))
sys.path.append(str(PROJECT_ROOT / "src"))

import matplotlib.pyplot as plt

from ds_lab.tree_ensembles.data_utils import LABEL_COLUMN


def plot_boundary(ax, model, df, title):
    feature_cols = ["x1", "x2"]
    X = df[feature_cols]
    y = df[LABEL_COLUMN]
    model.fit(X, y)
    x_min, x_max = X["x1"].min() - 0.5, X["x1"].max() + 0.5
    y_min, y_max = X["x2"].min() - 0.5, X["x2"].max() + 0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 220), np.linspace(y_min, y_max, 220))
    grid = pd.DataFrame({"x1": xx.ravel(), "x2": yy.ravel()})
    zz = model.predict(grid).reshape(xx.shape)
    ax.contourf(xx, yy, zz, alpha=0.25, cmap="coolwarm")
    ax.scatter(X["x1"], X["x2"], c=y, s=12, cmap="coolwarm", edgecolors="none")
    ax.set_title(title)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")


if __name__ == "__main__":
    df = pd.read_csv(ROOT / "data" / "medium_noise.csv").sample(350, random_state=3)
    stump = DecisionTreeClassifier(max_depth=1, random_state=1)
    models = [
        ("Deep tree", DecisionTreeClassifier(random_state=1)),
        ("Pre-pruned tree", DecisionTreeClassifier(max_depth=3, min_samples_leaf=8, random_state=1)),
        ("AdaBoost", AdaBoostClassifier(estimator=stump, n_estimators=40, learning_rate=0.8, random_state=1)),
        ("RandomForest", RandomForestClassifier(n_estimators=100, min_samples_leaf=2, random_state=1)),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True)
    for ax, (title, model) in zip(axes.ravel(), models):
        plot_boundary(ax, model, df, title)
    out = ROOT / "outputs" / "decision_boundaries.png"
    fig.savefig(out, dpi=160)
    print(f"Saved {out}")
