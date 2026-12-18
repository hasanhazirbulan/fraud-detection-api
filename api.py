import json
from pathlib import Path
import numpy as np
from fastapi import FastAPI
from pydantic import ConfigDict, Field, create_model
from xgboost import Booster

folder = Path("bundle")
meta = json.loads((folder / "metadata.json").read_text())
names = meta["features"]
model = Booster(model_file=folder / "model.ubj")
model.set_param({"nthread": 1})
if model.feature_names != names:
    raise RuntimeError("Feature mismatch")
Transaction = create_model("Transaction", __config__=ConfigDict(extra="forbid", strict=True, allow_inf_nan=False),
                           **{n: (float, Field(ge=0 if n=="Amount" else -3e38, le=3e38)) for n in names})
app = FastAPI(title="Card fraud screening")


@app.get("/health")
def health():
    return {"version": meta["version"], "run": meta["run"]}


@app.post("/predict")
def predict(tx: Transaction):
    row = np.array([[getattr(tx, n) for n in names]], dtype=np.float32)
    score = float(model.inplace_predict(row)[0])
    return {"score": score, "flag": score >= meta["metrics"]["threshold"], **health()}
