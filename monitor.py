import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from evidently import Report
from evidently.metrics import DriftedColumnsCount
from train import train


def monitor(current, labeled=None, output=Path("."), reference=Path("bundle/reference.csv")):
    meta = json.loads(Path("bundle/metadata.json").read_text())
    ref = pd.read_csv(reference)
    live = pd.read_csv(current)[meta["features"]]
    if len(live) < 1000 or not np.isfinite(live).all().all():
        raise ValueError("Supply at least 1000 complete transactions")
    snapshot = Report([DriftedColumnsCount()]).run(reference_data=ref, current_data=live)
    snapshot.save_html(str(output / "drift.html"))
    result = snapshot.dict()
    (output / "drift.json").write_text(json.dumps(result, indent=2))
    share = result["metrics"][0]["value"]["share"]
    print(f"{share:.1%} of features drifted")
    if share >= .3:
        if labeled is None:
            raise SystemExit("Drift detected. Supply --labeled with updated labeled history.")
        train(labeled, meta["target"], candidate=True)
    return share


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("current", type=Path)
    parser.add_argument("--labeled", type=Path)
    args = parser.parse_args()
    monitor(args.current, args.labeled)
