# Card Watch · Fraud Detection API

[![Fraud CI](https://github.com/hasanhazirbulan/fraud-detection-api/actions/workflows/ci.yml/badge.svg)](https://github.com/hasanhazirbulan/fraud-detection-api/actions/workflows/ci.yml)
**Python · XGBoost · scikit-learn · MLflow · FastAPI · Docker · Evidently**

I wanted to catch at least four in five frauds in **each** time window. How many legitimate payments would I send to review, and could I return each decision in under 50 ms?

I flagged 273 payments and caught 185 frauds in the historical replay. Precision rose from 67.65% to **67.77%**. Each window reached at least 80% recall.

| Across 142,404 transactions | Lowest window recall | Overall recall | Precision | False alarms |
| --- | ---: | ---: | ---: | ---: |
| [Version 9](https://github.com/hasanhazirbulan/fraud-detection-api/tree/ed8a4cf) | 80.00% | 82.51% | 67.65% | 88 |
| **Version 10** | **80.00%** | **82.96%** | **67.77%** | **88** |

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

The example returns a score near 0.000167 and `flag: false`. A score of 0.222746 or higher, rounded here for readability, sends the transaction to review. The score comes from a weighted classifier and isn't a calibrated probability. The API also returns the MLflow run ID and release number.

## How I built it

I sorted the transactions by time, and trained on the first 30%. I used one threshold per candidate across the three later windows. I set each threshold to the highest score cutoff that achieved at least 80% recall in all three windows, then filtered out candidates below 80% recall on the separate validation period. Time and Class stay out of the features.

I compared class weights, learning rates and boosting rounds. Of 204 checkpoints, 138 met the recall floor in the validation period and all three later windows. I selected by overall replay precision and used average precision to break ties. The model uses 220 trees. Average precision moved from 0.7546 to 0.7539. [Trial scores](trials.csv)

| Later transactions | Rows | Caught / frauds | False alarms | Recall | Precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| 50%–60% | 28,479 | 79 / 91 | 24 | 86.81% | 76.70% |
| 60%–80% | 56,963 | 46 / 57 | 30 | 80.70% | 60.53% |
| 80%–100% | 56,962 | 60 / 75 | 34 | 80.00% | 63.83% |
| **Combined** | 142,404 | 185 / 223 | 88 | 82.96% | 67.77% |

I used the historical windows to set the cutoff and compare candidates. The reported precision and recall are development results. A fresh labeled period is needed to measure performance independently. [Replay results](docs/results.json)

## Reproduce the results

Use Python 3.12. On macOS, XGBoost also needs libomp. The model ships with the repository so you can run the API without training.

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest -v
export MLFLOW_TRACKING_URI="sqlite:///$PWD/runs.db"
curl -fsSLo creditcard.csv https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv
python evaluate.py creditcard.csv --output replay.json
mlflow ui --backend-store-uri "$MLFLOW_TRACKING_URI"
```

The evaluator exits with a failure if any window misses the recall floor. The commands above score the published bundle. Training with the default validation cutoff remains available through train.py and builds a 5,000-row drift reference. A new MLflow store assigns its own run IDs and version numbers. Rebuild Docker after training to serve the same run you benchmark.

### Compare candidates

I ran [the search](search.py) locally and tracked each checkpoint in MLflow. I refit the winning configuration and verified the saved bundle against all 142,404 replay rows. To compare against version 9, run these commands in a separate checkout with the original CSV. The first command restores the version 9 model and its metadata for the baseline comparison.

```sh
git restore --source=ed8a4cf -- bundle/model.ubj bundle/metadata.json
python search.py creditcard.csv --tune-replay-cutoff
python evaluate.py creditcard.csv --output replay.json
```

The [manual workflow](.github/workflows/search.yml) runs the validation-only search against the checked-in model. It requires a strict improvement, and applies the same recall floor.

## Run the benchmark

The Docker benchmark measured the API over localhost on a GitHub-hosted Linux runner. All 2,000 timed predictions finished under 50 ms. [Docker run 51033467207](https://github.com/hasanhazirbulan/fraud-detection-api/actions/runs/51033467207)

| Clients | Requests | Median | p95 | p99 | Slowest |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,000 | 1.81 ms | 2.02 ms | 2.33 ms | 3.13 ms |
| 4 | 1,000 | 5.33 ms | 7.82 ms | 8.96 ms | 11.29 ms |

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
