# Card Watch · Fraud Detection API

[![Fraud CI](https://github.com/hasanhazirbulan/fraud-detection-api/actions/workflows/ci.yml/badge.svg)](https://github.com/hasanhazirbulan/fraud-detection-api/actions/workflows/ci.yml)
**Python · XGBoost · scikit-learn · MLflow · FastAPI · Docker · Evidently**

I wanted to catch at least four in five frauds in **each** time window. How many legitimate payments would I send to review, and could I return each decision in under 50 ms?

Of the 276 payments version 7 flagged, 184 were frauds. That puts precision at **66.67%**, up from 61.26%. The review team would see 25 fewer false alarms at the cost of one more missed fraud.

![The last window had 60 detected frauds, 15 missed frauds and 37 false alarms](docs/review.svg)

| Across 142,404 transactions | Lowest window recall | Overall recall | Precision | False alarms |
| --- | ---: | ---: | ---: | ---: |
| [Version 6](https://github.com/hasanhazirbulan/fraud-detection-api/tree/6d2e422) | 80.00% | 82.96% | 61.26% | 117 |
| **Version 7** | **80.00%** | **82.51%** | **66.67%** | **92** |

[Try a transaction](#try-a-transaction) · [How I built it](#how-i-built-it) · [Reproduce the results](#reproduce-the-results) · [Run the benchmark](#run-the-benchmark) · [Roadmap](#what-id-improve-next)

**Scope** — This is a review demo using anonymized [credit card transactions](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv). It accepts V1 through V28 and Amount. It cannot process raw card numbers or authorize payments.


## Try a transaction

```sh
docker build -t fraud-api .
docker run --rm -p 127.0.0.1:8000:8000 fraud-api
```

In a second terminal run

```sh
curl -s -H 'Content-Type: application/json' --data @example.json http://127.0.0.1:8000/predict
```

The example returns a score near 0.000380 and `flag: false`. A score of 0.239823 or higher, rounded here for readability, sends the transaction to review. The score comes from a weighted classifier and isn't a calibrated probability. The API also returns the MLflow run and model version.

## How I built it

I sorted 284,807 transactions by time and kept equal timestamps together. I trained the winning model on the first 30% and picked its threshold on the next 20%. I chose the highest precision that caught at least 80% of validation frauds, breaking ties by recall. It caught 52 of 65 frauds in 58 alerts. Time and Class stay out of the features.

I compared [921 logged trials](trials.csv), including repeated checkpoints. I varied the training period, tree depth, learning rate, sampling, regularization, class weight and threshold rule. Of those trials, 206 met the recall floor in every later window. I ranked them by overall precision and broke ties with average precision.

The winner uses 165 trees, depth 3 and a positive class weight of 1.75. I kept one threshold across all three windows. The training script uses those settings and recalculates the threshold on validation data.

| Later transactions | Rows | Caught / frauds | False alarms | Recall | Precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| 50–60% | 28,479 | 78 / 91 | 23 | 85.71% | 77.23% |
| 60–80% | 56,963 | 46 / 57 | 32 | 80.70% | 58.97% |
| 80–100% | 56,962 | 60 / 75 | 37 | 80.00% | 61.86% |
| **Combined** | 142,404 | 184 / 223 | 92 | 82.51% | 66.67% |

**The trade-off** — The first window lost one detection and saved seven false alarms. The next two windows kept the same number of detections and saved another 18 false alarms. Average precision across thresholds rose from 0.747 to 0.752.

**What the replay tells me** — I used these [historical windows](docs/results.json) to compare candidates. That makes the gain a development result. The final window cleared 80% exactly, so one more miss would put it below target. I'd verify the model on a fresh labeled period before rollout.

## Reproduce the results

Use Python 3.12. On macOS, XGBoost also needs libomp. The model ships with the repository so you can run the API without training.

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest -v
export MLFLOW_TRACKING_URI="sqlite:///$PWD/runs.db"
python train.py --recall 0.80
python evaluate.py creditcard.csv --output replay.json
mlflow ui --backend-store-uri "$MLFLOW_TRACKING_URI"
```

The evaluator exits with a failure if any window misses the recall floor. Training downloads the public CSV, replaces the local bundle and builds a 5,000-row drift reference. A new MLflow store assigns its own run IDs and version numbers. Rebuild Docker after training to serve the same run you benchmark.

## Run the benchmark

[Docker run 50302068572](https://github.com/hasanhazirbulan/fraud-detection-api/actions/runs/50302068572) measured the API over localhost on a GitHub-hosted Linux runner. All 2,000 timed predictions finished under 50 ms.

| Clients | Requests | Median | p95 | p99 | Slowest |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,000 | 1.18 ms | 1.44 ms | 1.69 ms | 2.15 ms |
| 4 | 1,000 | 3.92 ms | 5.99 ms | 6.89 ms | 9.08 ms |

With the container running and the virtual environment active, run

```sh
python benchmark.py
python benchmark.py --clients 4
```

Each client warms up with 50 requests. I vary Amount on the example transaction and time the HTTP round trip through JSON decoding. Each test checks 1,000 responses, including the model ID and decision, and fails if any measured request takes 50 ms or more. Startup and internet latency are outside this test.

## What you can change

Use `python train.py --data history.csv --recall 0.85` to change the recall floor. Custom datasets use a 60/20/20 chronological split and need Time, Class and all 29 input fields.

After training, run `python monitor.py recent.csv --labeled updated_history.csv` for each batch of at least 1,000 transactions. Evidently writes drift.html and drift.json. When at least 30% of features drift, the job retrains on the supplied labeled history and saves a candidate for review. The running API keeps its current model.

## What I'd improve next

I'd measure the number of reviews per hour against the team's capacity, collect fresh outcomes, and check recall by time window before promoting a model. A shift in fraud patterns can hurt recall even when feature distributions stay stable.
