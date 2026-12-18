"""Replay one frozen threshold and fail if any chronological window misses recall."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import confusion_matrix

from api import meta, model


def evaluate(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
        raise ValueError("Expected the training input CSV")
    df = pd.read_csv(path)
    rows = []
    for start, stop in [(.5, .6), (.6, .8), (.8, 1), (.5, 1)]:
        window = df[df.Time >= df.Time.quantile(start)]
        if stop < 1:
            window = window[window.Time < df.Time.quantile(stop)]
        scores = model.inplace_predict(window[meta["features"]].to_numpy(dtype="float32"))
        flags = scores >= meta["metrics"]["threshold"]
        tn, fp, fn, tp = map(int, confusion_matrix(window.Class, flags, labels=[0, 1]).ravel())
        if tp + fn == 0:
            raise ValueError("Cannot verify recall without fraud cases")
        row = dict(window=f"{start:.0%}–{stop:.0%}", rows=len(window), tp=tp, fp=fp,
                   fn=fn, tn=tn, precision=tp / max(tp + fp, 1), recall=tp / (tp + fn))
        print(row["window"], tp, fp, fn, tn, f'precision {row["precision"]:.2%} recall {row["recall"]:.2%}')
        rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = evaluate(args.data)
    if args.output:
        args.output.write_text(json.dumps(dict(run=meta["run"], target=meta["target"],
                                               windows=rows), indent=2) + "\n")
    if min(row["recall"] for row in rows) < meta["target"]:
        raise SystemExit("A window missed the recall floor")
