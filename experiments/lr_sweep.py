"""
Learning-rate / hidden-size sweep for the wall-following BPNN.

Run from the repo root:
    python experiments/lr_sweep.py --data data/sensor_readings_24.data

NOTE: accuracy here is measured on the test split, so choosing the "best" setting from this
table is optimistic. For a final reported number, tune on a validation split or use cross-validation.
"""
import argparse
import contextlib
import io
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from train_bpnn import BPNNClassifier  # noqa: E402


def run(X, labels, hidden, lr, seed, epochs):
    np.random.seed(seed)
    Xtr, Xte, ltr, lte = train_test_split(X, labels, test_size=0.2, random_state=seed, stratify=labels)
    scaler = StandardScaler().fit(Xtr)
    Xtr, Xte = scaler.transform(Xtr), scaler.transform(Xte)
    enc = OneHotEncoder(sparse_output=False).fit(ltr.reshape(-1, 1))
    ytr = enc.transform(ltr.reshape(-1, 1))
    classes = list(enc.categories_[0])
    yte = np.array([classes.index(c) for c in lte])
    net = BPNNClassifier(24, hidden, len(classes), lr)
    with contextlib.redirect_stdout(io.StringIO()):
        net.train(Xtr, ytr, epochs)
    return float(np.mean(net.predict(Xte) == yte) * 100), net.loss_history[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/sensor_readings_24.data")
    ap.add_argument("--epochs", type=int, default=5000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 1])
    args = ap.parse_args()

    data = pd.read_csv(args.data, header=None)
    X, labels = data.iloc[:, :-1].values, data.iloc[:, -1].values

    print("hidden    lr | " + "  ".join(f"acc(seed {s})" for s in args.seeds) + " | final train MSE (first seed)")
    for hidden, lr in [(60, 0.1), (60, 0.9), (60, 2.0), (60, 4.0), (15, 0.9), (15, 4.0)]:
        results = [run(X, labels, hidden, lr, s, args.epochs) for s in args.seeds]
        accs = "  ".join(f"{a:11.2f}" for a, _ in results)
        print(f"{hidden:6d} {lr:5.2f} | {accs} | {results[0][1]:.4f}")


if __name__ == "__main__":
    main()
