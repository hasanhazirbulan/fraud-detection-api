# Card Watch · Fraud Detection API

[![Fraud CI](https://github.com/hasanhazirbulan/fraud-detection-api/actions/workflows/ci.yml/badge.svg)](https://github.com/hasanhazirbulan/fraud-detection-api/actions/workflows/ci.yml)
**Python · XGBoost · scikit-learn · MLflow · FastAPI · Docker · Evidently**

I wanted to catch at least four in five frauds in **each** time window. How many legitimate payments would I send to review, and could I return each decision in under 50 ms?

I cut the model from 240 trees to 160. On the same 142,404 transactions, it caught 185 frauds and sent 117 legitimate payments to review. That's two fewer false alarms with the same number of frauds caught in each window.

![The last window had 60 detected frauds, 15 missed frauds and 43 false alarms](docs/review.svg)

| Across 142,404 transactions | Lowest window recall | Overall recall | Precision | False alarms |
| --- | ---: | ---: | ---: | ---: |
| [Version 3](https://github.com/hasanhazirbulan/fraud-detection-api/tree/227c2a3) | 80.00% | 82.96% | 60.86% | 119 |
| **Version 6** | **80.00%** | **82.96%** | **61.26%** | **117** |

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

The example returns a score near 0.000473 and `flag: false`. A score of 0.174777 or higher, rounded here for readability, sends the transaction to review. The score comes from a weighted classifier and isn't a calibrated probability. The API also returns the MLflow run and model version.

## How I built it

I sorted the 284,807 transactions by time and kept equal timestamps together. The published model learned from the first 30%. I picked its threshold on the next 20% by maximizing precision at a minimum of 80% recall, breaking ties by recall. It caught 52 of 65 frauds there, with 58 alerts and 89.66% precision. The API uses that single threshold across all three later windows. Time and Class stay out of the features.

I tried two other training splits first. MLflow versions 4 and 5 each missed a release requirement. Version 4 produced 467 false alarms and version 5 missed the final window's recall floor.

I then compared [222 trials](trials.csv) across training periods, class weights, tree depths, sampling settings and boosting rounds. I replayed the 169 trials with at least 85% validation precision. Of those, 67 cleared 80% recall in every window. The best overall replay precision came from 160 trees at depth 3 with a positive class weight of 2. The training script uses those settings and recalculates the threshold.

| Later transactions | Rows | Caught / frauds | False alarms | Recall | Precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| 50–60% | 28,479 | 79 / 91 | 30 | 86.81% | 72.48% |
| 60–80% | 56,963 | 46 / 57 | 44 | 80.70% | 51.11% |
| 80–100% | 56,962 | 60 / 75 | 43 | 80.00% | 58.25% |
| **Combined** | **142,404** | **185 / 223** | **117** | **82.96%** | **61.26%** |

**The trade-off** — Precision improved at the chosen threshold. Average precision across thresholds fell from 0.765 to 0.747. I'd recheck the ranking if the review team changed its capacity.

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

[Docker run 50300866557](https://github.com/hasanhazirbulan/fraud-detection-api/actions/runs/50300866557) measured the API over localhost on a GitHub-hosted Linux runner. All 2,000 timed predictions finished under 50 ms.

| Clients | Requests | Median | p95 | p99 | Slowest |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,000 | 1.72 ms | 2.24 ms | 2.46 ms | 2.76 ms |
| 4 | 1,000 | 4.92 ms | 7.30 ms | 8.35 ms | 9.31 ms |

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
