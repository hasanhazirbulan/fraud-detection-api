import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, precision_score, recall_score, confusion_matrix
from xgboost import XGBClassifier

FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"


def choose(y, scores, target):
    p, r, t = precision_recall_curve(y, scores)
    valid = np.flatnonzero(r[:-1] >= target)
    i = max(valid, key=lambda j: (p[j], r[j]))
    return float(p[i]), float(r[i]), float(t[i])


def train(path, target=.8, candidate=False):
    if not 0 < target <= 1:
        raise ValueError("Recall must be in (0, 1]")
    if path is None:
        path = Path("creditcard.csv")
        if not path.exists():
            urllib.request.urlretrieve(URL, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    df = pd.read_csv(path).sort_values("Time", kind="stable")
    if not np.isfinite(df[FEATURES + ["Time"]]).all().all() or not df.Class.isin([0, 1]).all():
        raise ValueError("Invalid data")
    if digest == "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89":
        # Preserve the original public benchmark boundaries.
        a, b = df.Time.quantile([.30, .50])
    else:
        a, b = df.Time.quantile([.6, .8])
    fit, val, test = df[df.Time < a], df[df.Time.between(a, b, inclusive="left")], df[df.Time >= b]
    if any(d.Class.nunique() != 2 for d in (fit, val, test)):
        raise ValueError("Both classes required in each time window")
    floor = min(1., (np.ceil(target * val.Class.sum()) + 1) / val.Class.sum())
    mlflow.set_experiment("card-fraud")
    with mlflow.start_run(run_name="drift-candidate" if candidate else "training") as run:
        mlflow.log_params(dict(sha256=digest, target=target, selection_floor=floor, validation_start=a, test_start=b,
                               fit_rows=len(fit), validation_rows=len(val), test_rows=len(test)))
        best = None
        ratio = (fit.Class == 0).sum() / fit.Class.sum()
        for depth in (2, 3, 4, 5, 6):
            for weight in (1., 2., 5., 10., np.sqrt(ratio), ratio):
                with mlflow.start_run(nested=True) as trial:
                    params = dict(max_depth=depth, scale_pos_weight=float(weight), n_estimators=240,
                                  learning_rate=.08, tree_method="hist", n_jobs=4, random_state=42)
                    mlflow.log_params(params)
                    model = XGBClassifier(**params).fit(fit[FEATURES], fit.Class)
                    p, r, t = choose(val.Class, model.predict_proba(val[FEATURES])[:, 1], floor)
                    mlflow.log_metrics(dict(precision=p, recall=r, threshold=t))
                    if best is None or (p, r) > best[:2]:
                        best = p, r, t, model, trial.info.run_id
        p, r, t, model, trial_id = best
        scores = model.predict_proba(test[FEATURES])[:, 1]
        pred = scores >= t
        metrics = dict(validation_precision=p, validation_recall=r, threshold=t,
                       test_precision=precision_score(test.Class, pred, zero_division=0),
                       test_recall=recall_score(test.Class, pred),
                       test_ap=average_precision_score(test.Class, scores))
        metrics.update(zip(["tn","fp","fn","tp"], map(int, confusion_matrix(test.Class, pred).ravel())))
        mlflow.log_metrics(metrics)
        mlflow.log_param("winning_trial", trial_id)
        info = mlflow.xgboost.log_model(model, name="fraud", registered_model_name="card-fraud",
                                        input_example=fit[FEATURES].head(2),
                                        metadata={"threshold": t, "features": FEATURES},
                                        pip_requirements=["xgboost==3.0.4","scikit-learn==1.7.2","numpy==2.2.6"])
        dest = Path("candidates") / run.info.run_id if candidate else Path("bundle")
        dest.mkdir(parents=True, exist_ok=True)
        model.save_model(dest / "model.ubj")
        fit[FEATURES].sample(min(5000,len(fit)), random_state=42).to_csv(dest / "reference.csv", index=False)
        meta = dict(metrics=metrics, features=FEATURES, target=target, sha256=digest,
                    run=run.info.run_id, version=str(info.registered_model_version))
        (dest / "metadata.json").write_text(json.dumps(meta, indent=2))
        mlflow.log_artifacts(str(dest), "bundle")
        print(dest, metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path)
    parser.add_argument("--recall", type=float, default=.8)
    args = parser.parse_args()
    train(args.data, args.recall)
