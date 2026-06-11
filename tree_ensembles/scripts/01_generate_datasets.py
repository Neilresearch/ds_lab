from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parent
sys.path.append(str(PROJECT_ROOT / "src"))

from ds_lab.tree_ensembles.data_utils import save_default_datasets


if __name__ == "__main__":
    save_default_datasets(ROOT / "data")
    print(f"Datasets written to {ROOT / 'data'}")
