from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parent
sys.path.append(str(PROJECT_ROOT / "src"))

from ds_lab.tree_ensembles.data_utils import FEATURE_COLUMNS, LABEL_COLUMN, train_val_test_split
from ds_lab.metrics import accuracy_score, confusion_matrix
from ds_lab.tree_ensembles import AdaBoostScratch, DecisionTreeScratch, RandomForestScratch


def evaluate(name, model, train, val, test):
    X_train, y_train = train[FEATURE_COLUMNS].values, train[LABEL_COLUMN].values
    X_val, y_val = val[FEATURE_COLUMNS].values, val[LABEL_COLUMN].values
    X_test, y_test = test[FEATURE_COLUMNS].values, test[LABEL_COLUMN].values

    model.fit(X_train, y_train)
    if name == "Tree + post-pruning":
        model.prune_with_validation(X_val, y_val)

    train_acc = accuracy_score(y_train, model.predict(X_train))
    val_acc = accuracy_score(y_val, model.predict(X_val))
    test_pred = model.predict(X_test)
    test_acc = accuracy_score(y_test, test_pred)
    return {
        "model": name,
        "train_acc": round(train_acc, 3),
        "val_acc": round(val_acc, 3),
        "test_acc": round(test_acc, 3),
        "test_confusion_matrix": confusion_matrix(y_test, test_pred).tolist(),
    }


def run_one_dataset(path: Path) -> list[dict]:
    df = pd.read_csv(path)
    train, val, test = train_val_test_split(df, random_state=11)
    experiments = [
        ("Deep tree", DecisionTreeScratch(max_depth=None, min_samples_leaf=1, random_state=1)),
        ("Pre-pruned tree", DecisionTreeScratch(max_depth=3, min_samples_leaf=8, random_state=1)),
        ("Tree + post-pruning", DecisionTreeScratch(max_depth=None, min_samples_leaf=1, random_state=1)),
        ("AdaBoost stumps", AdaBoostScratch(n_estimators=40, learning_rate=0.8, random_state=1)),
        ("Random forest", RandomForestScratch(n_estimators=60, max_depth=None, min_samples_leaf=2, random_state=1)),
    ]
    return [evaluate(name, model, train, val, test) for name, model in experiments]


if __name__ == "__main__":
    for csv_path in sorted((ROOT / "data").glob("*.csv")):
        print(f"\n=== {csv_path.name} ===")
        rows = run_one_dataset(csv_path)
        print(pd.DataFrame(rows).drop(columns=["test_confusion_matrix"]).to_string(index=False))
        print("confusion matrices:")
        for row in rows:
            print(f"{row['model']}: {row['test_confusion_matrix']}")
