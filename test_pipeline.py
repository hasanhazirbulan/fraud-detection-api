import json
import numpy as np
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import pandas as pd
from fastapi.testclient import TestClient
from api import app, meta
from train import choose
from monitor import monitor


class Tests(unittest.TestCase):
    def test_threshold(self):
        self.assertEqual(choose([1,0,1,0], [.9,.8,.7,.1], 1), (2/3, 1, .7))

    def test_api(self):
        client = TestClient(app)
        row = json.loads(Path("example.json").read_text())
        result = client.post("/predict", json=row).json()
        self.assertEqual(result["flag"], result["score"] >= meta["metrics"]["threshold"])
        for bad in ({}, dict(row, Class=1), dict(row, Amount=-1)):
            self.assertEqual(client.post("/predict", json=bad).status_code, 422)

    @patch("monitor.train")
    def test_trigger(self, train):
        data = pd.DataFrame(np.random.default_rng(42).normal(size=(2000, 29)), columns=meta["features"])
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            ref = folder / "ref.csv"
            data.to_csv(ref, index=False)
            (data+50).to_csv(folder / "shift.csv", index=False)
            self.assertLess(monitor(ref, "history", folder, ref), .3)
            train.assert_not_called()
            self.assertGreaterEqual(monitor(folder / "shift.csv", "history", folder, ref), .3)
            train.assert_called_once_with("history", meta["target"], candidate=True)
