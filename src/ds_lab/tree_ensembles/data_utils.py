from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


FEATURE_COLUMNS = ["x1", "x2", "noise1", "noise2", "cat_A", "cat_B", "cat_C"]
LABEL_COLUMN = "label"


def make_tree_lab_dataset(
    n_samples: int = 800,
    label_noise: float = 0.05,
    random_state: int = 7,
) -> pd.DataFrame:
    """Create a binary classification dataset with signal, noise, and categories.

    The target intentionally mixes axis-aligned rules, interactions, and irrelevant
    variables so the lab exposes overfitting, pruning, boosting, and bagging behavior.
    """
    rng = np.random.default_rng(random_state)
    x1 = rng.normal(0, 1.0, n_samples)
    x2 = rng.normal(0, 1.0, n_samples)
    noise1 = rng.normal(0, 1.0, n_samples)
    noise2 = rng.uniform(-1, 1, n_samples)
    cat = rng.choice(["A", "B", "C"], size=n_samples, p=[0.45, 0.35, 0.20])

    rule_score = (
        1.6 * (x1 > 0.25)
        + 1.2 * ((x2 < -0.35) & (cat != "C"))
        + 1.0 * ((x1 + x2) > 1.0)
        + 0.8 * (cat == "B")
        - 1.4 * ((x1 < -0.75) & (x2 > 0.25))
        - 0.5
    )
    prob = 1.0 / (1.0 + np.exp(-rule_score))
    y = (rng.random(n_samples) < prob).astype(int)

    flip = rng.random(n_samples) < label_noise
    y[flip] = 1 - y[flip]

    df = pd.DataFrame(
        {
            "x1": x1,
            "x2": x2,
            "noise1": noise1,
            "noise2": noise2,
            "cat": cat,
            LABEL_COLUMN: y,
        }
    )
    return pd.get_dummies(df, columns=["cat"], dtype=int)


def train_val_test_split(
    df: pd.DataFrame,
    train_size: float = 0.60,
    val_size: float = 0.20,
    random_state: int = 7,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(random_state)
    indices = rng.permutation(len(df))
    train_end = int(len(df) * train_size)
    val_end = train_end + int(len(df) * val_size)
    return (
        df.iloc[indices[:train_end]].reset_index(drop=True),
        df.iloc[indices[train_end:val_end]].reset_index(drop=True),
        df.iloc[indices[val_end:]].reset_index(drop=True),
    )


def save_default_datasets(out_dir: str | Path = "data") -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, noise in [("clean", 0.02), ("medium_noise", 0.10), ("high_noise", 0.25)]:
        df = make_tree_lab_dataset(label_noise=noise, random_state=7)
        df.to_csv(out / f"{name}.csv", index=False)
