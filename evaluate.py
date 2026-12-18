"""Score frozen model on all subsequent windows, including the old benchmark."""
import sys
import hashlib
from pathlib import Path
import pandas as pd
from api import model, meta
from sklearn.metrics import confusion_matrix

path = Path(sys.argv[1])
if hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
    raise ValueError("Expected the original input CSV")
df = pd.read_csv(path)
for start, stop in [(.5,.6),(.6,.8),(.8,1),(.5,1)]:
    window = df[df.Time >= df.Time.quantile(start)]
    if stop < 1:
        window = window[window.Time < df.Time.quantile(stop)]
    score = model.inplace_predict(window[meta["features"]].to_numpy(dtype="float32"))
    tn, fp, fn, tp = confusion_matrix(window.Class, score >= meta["metrics"]["threshold"]).ravel()
    print(start, stop, len(window), "TP FP FN TN", tp, fp, fn, tn,
          f"precision {tp/(tp+fp):.2%} recall {tp/(tp+fn):.2%}")
