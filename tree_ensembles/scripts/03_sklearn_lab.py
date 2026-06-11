from pathlib import Path
import sys

import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parent
sys.path.append(str(PROJECT_ROOT / "src"))

from ds_lab.tree_ensembles.data_utils import FEATURE_COLUMNS, LABEL_COLUMN, train_val_test_split


def evaluate(name, model, train, val, test):
    X_train, y_train = train[FEATURE_COLUMNS], train[LABEL_COLUMN]
    X_val, y_val = val[FEATURE_COLUMNS], val[LABEL_COLUMN]
    X_test, y_test = test[FEATURE_COLUMNS], test[LABEL_COLUMN]
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    return {
        "model": name,
        "train_acc": round(accuracy_score(y_train, model.predict(X_train)), 3),
        "val_acc": round(accuracy_score(y_val, model.predict(X_val)), 3),
        "test_acc": round(accuracy_score(y_test, pred), 3),
        "test_confusion_matrix": confusion_matrix(y_test, pred).tolist(),
    }


def run_one_dataset(path: Path) -> list[dict]:
    df = pd.read_csv(path)
    train, val, test = train_val_test_split(df, random_state=11)
    stump = DecisionTreeClassifier(max_depth=1, random_state=1)
    experiments = [
        ("DecisionTree deep", DecisionTreeClassifier(random_state=1)),
        ("DecisionTree pre-pruned", DecisionTreeClassifier(max_depth=3, min_samples_leaf=8, random_state=1)),
        ("AdaBoost", AdaBoostClassifier(estimator=stump, n_estimators=40, learning_rate=0.8, random_state=1)),
        ("RandomForest", RandomForestClassifier(n_estimators=100, min_samples_leaf=2, random_state=1)),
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
