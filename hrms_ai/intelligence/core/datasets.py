"""CSV loading for the branch datasets (no pandas needed)."""
import csv
import os
import numpy as np

from ..config import CLASSES

BRANCH_FILES = {"Branch A - Chennai HQ": "branch_a_chennai.csv",
                "Branch B - Bengaluru": "branch_b_bengaluru.csv",
                "Branch C - Coimbatore": "branch_c_coimbatore.csv"}


def data_dir():
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def read_rows(path):
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k, v in list(r.items()):
            if k in ("employee_id", "branch", "performance_band"):
                continue
            r[k] = None if v in ("", None) else float(v)
    return rows


def to_xy(rows, features):
    X = np.array([[np.nan if r.get(f) is None else r[f] for f in features] for r in rows], float)
    y = np.array([CLASSES.index(r["performance_band"]) for r in rows])
    return X, y


def load_branches(features, folder=None):
    folder = folder or data_dir()
    out = {}
    for name, fn in BRANCH_FILES.items():
        rows = read_rows(os.path.join(folder, fn))
        out[name] = to_xy(rows, features)
    return out
