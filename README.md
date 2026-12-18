# Card Watch · Fraud Detection API

[![Fraud CI](https://github.com/hasanhazirbulan/fraud-detection-api/actions/workflows/ci.yml/badge.svg)](https://github.com/hasanhazirbulan/fraud-detection-api/actions/workflows/ci.yml)
**Python · XGBoost · scikit-learn · MLflow · FastAPI · Docker · Evidently**

I built this API to answer two questions. How many legitimate payments would I send to review to catch four out of five frauds? Can I return that decision in under 50 ms?

On the last 56,962 transactions, the model caught 60 of 75 frauds and sent 42 legitimate payments to review.

![How the same 60 detected frauds contribute to recall and precision](docs/review.svg)

| Final window | Recall | Precision | Missed frauds | False alarms |
| --- | ---: | ---: | ---: | ---: |
| Original model | 76.00% | 47.90% | 18 | 62 |
| New model | **80.00%** | **58.82%** | **15** | **42** |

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

The example returns a score near 0.00126 and `flag: false`. A score of 0.36701 or higher, rounded here for readability, sends the transaction to review. The score comes from a weighted classifier and isn't a calibrated probability. The API also returns the MLflow run and model version.

## How I built it

I sorted the 284,807 transactions by time. I trained on the first 30%, selected the model and threshold on the next 20%, and scored the later half without fitting on those rows. Time and Class stay out of the features. Equal timestamps stay together.

I tried four tree depths and four positive-class weights. For each model I searched the validation precision-recall curve for the highest precision at or above 80% recall. Depth 2 and a positive weight of 5 won with 94.55% validation precision. The [experiment log](trials.csv) includes both searches.

I first tried an 88% validation floor to leave room for drift. That produced 6,094 false alarms in the first evaluation window. Returning to the 80% requirement reduced that to 36. The cost was nine fewer detected frauds in that window.

| Later transactions | Rows | Caught / frauds | False alarms | Recall | Precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| 50–60% | 28,479 | 79 / 91 | 36 | 86.81% | 68.70% |
| 60–80% | 56,963 | 45 / 57 | 53 | 78.95% | 45.92% |
| 80–100% | 56,962 | 60 / 75 | 42 | 80.00% | 58.82% |
| **Combined** | **142,404** | **184 / 223** | **131** | **82.51%** | **58.41%** |

**What the numbers mean** — These rows were unseen during fitting and threshold optimization for this model. I inspected the first evaluation window during development, and the previous project used the same dataset. The last window is a comparison on the original test rows. The training windows also changed, so the gain cannot be attributed to a single parameter. The dip below 80% in the middle window is why I'd evaluate on fresh labeled traffic before deployment.

## Reproduce the results

Use Python 3.12. On macOS, XGBoost also needs libomp. The model ships with the repository so you can run the API without training.

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest -v
export MLFLOW_TRACKING_URI="sqlite:///$PWD/runs.db"
python train.py --recall 0.80
python evaluate.py creditcard.csv
mlflow ui --backend-store-uri "$MLFLOW_TRACKING_URI"
```

Training downloads the public CSV, replaces the local bundle and builds a 5,000-row drift reference. A new MLflow store assigns its own run IDs and version numbers. Rebuild Docker after training to serve the same run you benchmark.

## Run the benchmark

[Docker run 50299123473](https://github.com/hasanhazirbulan/fraud-detection-api/actions/runs/50299123473) measured the API over localhost on a GitHub-hosted Linux runner. All 2,000 timed predictions finished under 50 ms.

| Clients | Requests | Median | p95 | p99 | Slowest |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,000 | 1.87 ms | 2.13 ms | 2.32 ms | 2.97 ms |
| 4 | 1,000 | 5.43 ms | 7.87 ms | 8.86 ms | 10.07 ms |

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
