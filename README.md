# Card Watch · Fraud Detection API

[![Fraud CI](https://github.com/hasanhazirbulan/fraud-detection-api/actions/workflows/ci.yml/badge.svg)](https://github.com/hasanhazirbulan/fraud-detection-api/actions/workflows/ci.yml)
**Python · XGBoost · scikit-learn · MLflow · FastAPI · Docker · Evidently**

I wanted to catch at least four in five frauds in **each** time window. How many legitimate payments would I send to review, and could I return each decision in under 50 ms?

The previous model caught 45 of 57 frauds in the middle window. I needed one more. The new model caught 46 and cut false alarms in that window from 53 to 45.

![The last window had 60 detected frauds, 15 missed frauds and 44 false alarms](docs/review.svg)

| Across 142,404 transactions | Lowest window recall | Overall recall | Precision | False alarms |
| --- | ---: | ---: | ---: | ---: |
| [Version 2](https://github.com/hasanhazirbulan/fraud-detection-api/tree/ac86494) | 78.95% | 82.51% | 58.41% | 131 |
| **Version 3** | **80.00%** | **82.96%** | **60.86%** | **119** |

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

The example returns a score near 0.000249 and `flag: false`. A score of 0.163052 or higher, rounded here for readability, sends the transaction to review. The score comes from a weighted classifier and isn't a calibrated probability. The API also returns the MLflow run and model version.

## How I built it

I sorted the 284,807 transactions by time. I trained on the first 30%, selected the model and threshold on the next 20%, and scored the later half without fitting on those rows. Time and Class stay out of the features. Equal timestamps stay together.

I tried five tree depths and six positive-class weights. The validation period had 65 frauds. Exactly 80% meant catching 52. I required one extra detection on validation, then maximized precision across the eligible thresholds and models. I used recall to break ties. [All 30 trials](trials.csv) are logged in MLflow.

Depth 3 and a positive weight of 2 won. On validation, 53 of 58 alerts were frauds, giving 91.38% precision and 81.54% recall. I used the same threshold in all three later windows.

| Later transactions | Rows | Caught / frauds | False alarms | Recall | Precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| 50–60% | 28,479 | 79 / 91 | 30 | 86.81% | 72.48% |
| 60–80% | 56,963 | 46 / 57 | 45 | 80.70% | 50.55% |
| 80–100% | 56,962 | 60 / 75 | 44 | 80.00% | 57.69% |
| **Combined** | **142,404** | **185 / 223** | **119** | **82.96%** | **60.86%** |

**The trade-off** — The first two windows saved 14 false alarms. The last window added two, with the same 60 frauds detected. Across all three, reviewers would see 304 alerts instead of 315 and catch one more fraud.

**What the replay tells me** — These [historical windows](docs/results.json) were excluded from fitting and threshold selection. I had seen the previous model’s results on them when I designed the validation margin. The final window cleared the floor exactly. One more missed fraud would take recall below 80%, so I'd check a fresh labeled period before rollout.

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

[Docker run 50299947798](https://github.com/hasanhazirbulan/fraud-detection-api/actions/runs/50299947798) measured the API over localhost on a GitHub-hosted Linux runner. All 2,000 timed predictions finished under 50 ms.

| Clients | Requests | Median | p95 | p99 | Slowest |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,000 | 1.31 ms | 1.47 ms | 1.56 ms | 2.25 ms |
| 4 | 1,000 | 4.16 ms | 6.66 ms | 8.04 ms | 9.72 ms |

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
