"""Non-graph baseline: gradient boosting on the SAME features and SAME train/test split as train_hosts.py.
If it scores about the same as the GNN, the graph structure is not adding value on this data.
Usage:  python baseline.py --data $train --test_data $test --normal_frac 0.1"""
import argparse
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import precision_recall_fscore_support

BENIGN = {"0", "normal", "benign", "background", "none", "nan", ""}


def to_bin(v):
    s = str(v).strip().lower()
    return 0 if s in BENIGN or "background" in s else 1


def load(paths, normal_frac=1.0):
    parts = []
    for p in paths:
        d = pd.read_csv(p, low_memory=False)
        d.columns = [c.strip() for c in d.columns]
        if normal_frac < 1.0:
            keep = (d["Label"].map(to_bin) == 1) | (np.random.rand(len(d)) < normal_frac)
            d = d[keep]
        print(f"  loaded {p}: {len(d)} rows")
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def feature_cols(df):
    skip = {"address", "label", "sequenceid", "dst-id", "src-id"}
    return [c for c in df.select_dtypes(include=[np.number]).columns if c.lower() not in skip and "time" not in c.lower()]


def features(df, cols):
    X = df.reindex(columns=cols).apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0).values
    return np.sign(X) * np.log1p(np.abs(X))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--test_data", nargs="+", required=True)
    ap.add_argument("--normal_frac", type=float, default=1.0)
    args = ap.parse_args()
    np.random.seed(0)

    train, test = load(args.data, args.normal_frac), load(args.test_data)
    cols = feature_cols(train)
    y_train, y_test = train["Label"].map(to_bin).values, test["Label"].map(to_bin).values
    print(f"train {len(train)} rows ({y_train.mean()*100:.1f}% bots), test {len(test)} rows ({y_test.mean()*100:.2f}% bots)")

    model = HistGradientBoostingClassifier(max_iter=200, random_state=0)
    model.fit(features(train, cols), y_train)
    p = model.predict_proba(features(test, cols))[:, 1]

    print("\nthr   | ROW precision recall F1    (compare with the GNN table)")
    for thr in (0.5, 0.7, 0.9, 0.95, 0.99):
        pr, rc, f1, _ = precision_recall_fscore_support(y_test, p >= thr, average="binary", zero_division=0)
        print(f"{thr:<5} |     {pr:.3f}     {rc:.3f}  {f1:.3f}")
