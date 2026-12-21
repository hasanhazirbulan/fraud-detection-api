# Card Watch · Fraud Detection API

[![Fraud CI](https://github.com/hasanhazirbulan/fraud-detection-api/actions/workflows/ci.yml/badge.svg)](https://github.com/hasanhazirbulan/fraud-detection-api/actions/workflows/ci.yml)
**Python · XGBoost · scikit-learn · MLflow · FastAPI · Docker · Evidently**

I wanted to catch at least four in five frauds in **each** time window. How many legitimate payments would I send to review, and could I return each decision in under 50 ms?

I flagged 273 payments and caught 184 frauds. That's **67.40% precision**. Compared with version 7, the model sent three fewer legitimate payments for review and caught the same number of frauds in each time window.

![The last window had 60 detected frauds, 15 missed frauds and 35 false alarms](docs/review.svg)

| Across 142,404 transactions | Lowest window recall | Overall recall | Precision | False alarms |
| --- | ---: | ---: | ---: | ---: |
| [Version 7](https://github.com/hasanhazirbulan/fraud-detection-api/tree/183622e) | 80.00% | 82.51% | 66.67% | 92 |
| **Version 8** | **80.00%** | **82.51%** | **67.40%** | **89** |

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

The example returns a score near 0.000190 and `flag: false`. A score of 0.226374 or higher, rounded here for readability, sends the transaction to review. The score comes from a weighted classifier and isn't a calibrated probability. The API also returns the MLflow run ID and release number.

## How I built it

I sorted 284,807 transactions by time and kept equal timestamps together. I trained on the first 30% and chose one threshold on the next 20%. I maximized validation precision subject to 80% recall and broke ties by recall. On validation, I caught 53 of 65 frauds in 57 alerts. The model never sees Time or Class as input features.

The best of my first 231 trials tied the previous model on precision. I narrowed the search around its learning rate and positive class weight, then compared more tree counts. Of the [279 checkpoints in the second search](trials.csv), 191 cleared the 80% recall floor in all three later windows. I ranked those by overall precision, using average precision to break ties.

The winner uses 215 trees, depth 3, a learning rate of 0.081 and a positive class weight of 1.75. I applied the same threshold in all three windows.

| Later transactions | Rows | Caught / frauds | False alarms | Recall | Precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| 50–60% | 28,479 | 78 / 91 | 24 | 85.71% | 76.47% |
| 60–80% | 56,963 | 46 / 57 | 30 | 80.70% | 60.53% |
| 80–100% | 56,962 | 60 / 75 | 35 | 80.00% | 63.16% |
| **Combined** | 142,404 | 184 / 223 | 89 | 82.51% | 67.40% |

**The trade-off** — I added 50 trees. The first window had one more false alarm, while the other two each had two fewer. Average precision across thresholds barely moved, from 0.7521 to 0.7524.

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

### Compare candidates

The [training workflow](https://github.com/hasanhazirbulan/fraud-detection-api/actions/runs/50790893341) records the search in MLflow on a temporary runner. It exports a candidate only when precision beats the checked-in model and all three windows meet the recall floor. The release number and the runner’s local registry number are separate. To repeat the comparison against version 7, use commit `eed7cff` in a separate checkout and run `python search.py creditcard.csv` with the original CSV. This rewrites trials.csv and replaces the local bundle if a candidate wins.

## Run the benchmark

[Docker run 50791389783](https://github.com/hasanhazirbulan/fraud-detection-api/actions/runs/50791389783) measured the API over localhost on a GitHub-hosted Linux runner. All 2,000 timed predictions finished under 50 ms.

| Clients | Requests | Median | p95 | p99 | Slowest |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,000 | 1.75 ms | 1.92 ms | 2.03 ms | 2.60 ms |
| 4 | 1,000 | 5.08 ms | 7.58 ms | 8.66 ms | 9.87 ms |

Four-client p95 rose from 5.99 ms in the previous run to 7.58 ms. Hosted runner performance varies between runs.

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
