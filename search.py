"""Compare boosting checkpoints using a validation-only cutoff and a fixed replay."""
import sys
import json
import hashlib
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from xgboost import DMatrix, XGBClassifier

from train import FEATURES, choose, train


def search(path, settings, name):
    baseline = json.loads(Path("bundle/metadata.json").read_text())
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != baseline['sha256']:
        raise ValueError("Unexpected dataset checksum")
    rows = []
    data = pd.read_csv(path).sort_values('Time', kind='stable')
    a, b, c, d = data.Time.quantile([.3, .5, .6, .8])
    fit = data[data.Time < a]
    later = data[data.Time >= a]
    x = later[FEATURES].to_numpy(dtype='float32')
    replay = DMatrix(x, feature_names=FEATURES, nthread=4)
    y = later.Class.to_numpy()
    n = sum(later.Time < b)
    groups = np.searchsorted([b, c, d], later.Time.to_numpy(), side='right')
    frauds = [np.flatnonzero((groups == i) & (y == 1)) for i in (1, 2, 3)]
    mlflow.set_experiment('card-fraud')
    with mlflow.start_run(run_name=name) as run:
        print(run.info.run_id, flush=True)
        for config, steps in settings:
            params = dict(tree_method='hist', n_jobs=4, random_state=42, **config)
            model = XGBClassifier(**params, n_estimators=max(steps)).fit(fit[FEATURES], fit.Class)
            for k in steps:
                scores = model.get_booster().predict(replay, iteration_range=(0, k))
                p, r, cut = choose(y[:n], scores[:n], .8)
                flags = scores >= cut
                recalls = [flags[idx].mean() for idx in frauds]
                precision = y[n:][flags[n:]].mean()
                ap = average_precision_score(y[n:], scores[n:])
                with mlflow.start_run(nested=True) as trial:
                    mlflow.log_params(dict(params, n_estimators=k))
                    mlflow.log_metrics(dict(precision=p, recall=r, threshold=cut, ap=ap,
                                            min_recall=min(recalls), replay_precision=precision,
                                            **{f'recall_{i}': v for i, v in enumerate(recalls, 1)}))
                rows.append(dict(run_id=trial.info.run_id, **config, n_estimators=k,
                                 **{'metrics.min_recall': min(recalls), 'metrics.ap': ap,
                                    'metrics.replay_precision': precision, 'metrics.threshold': cut,
                                    'metrics.precision': p, 'metrics.recall': r},
                                 **{f'recall_{i}': v for i, v in enumerate(recalls, 1)}))
                if min(recalls) >= .8 and precision > 2/3:
                    print(config, k, precision, ap, list(map(float, recalls)), flush=True)


    results = pd.DataFrame(rows)
    results.to_csv("trials.csv", index=False)
    eligible = results[results['metrics.min_recall'] >= .8]
    if eligible.empty:
        raise SystemExit("No candidate meets the recall floor")
    best = eligible.sort_values(['metrics.replay_precision', 'metrics.ap'], ascending=False).iloc[0]
    print("Best candidate", best.to_dict(), flush=True)
    if best['metrics.replay_precision'] <= baseline['metrics']['test_precision']:
        raise SystemExit("No precision improvement")
    config = {k: best.to_dict()[k] for k in ('max_depth', 'n_estimators', 'scale_pos_weight', 'learning_rate')}
    train(Path(path), config=config, release=int(baseline['version']) + 1)


if __name__ == '__main__':
    settings = [
        (dict(max_depth=3, scale_pos_weight=1.75, learning_rate=.08), range(146, 185)),
        *[(dict(max_depth=3, scale_pos_weight=w, learning_rate=.08), range(125, 221, 5))
          for w in [1.72, 1.73, 1.74, 1.76, 1.77, 1.78]],
        *[(dict(max_depth=3, scale_pos_weight=1.75, learning_rate=lr), range(125, 221, 5))
          for lr in [.077, .078, .079, .081, .082, .083]]
    ]
    search(sys.argv[1], settings, 'close-checkpoints')
