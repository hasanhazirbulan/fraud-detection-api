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
        row = pd.read_csv("bundle/reference.csv").iloc[0].to_dict()
        result = client.post("/predict", json=row).json()
        self.assertEqual(result["flag"], result["score"] >= meta["metrics"]["threshold"])
        for bad in ({}, dict(row, Class=1), dict(row, Amount=-1)):
            self.assertEqual(client.post("/predict", json=bad).status_code, 422)

    @patch("monitor.train")
    def test_trigger(self, train):
        data = pd.read_csv("bundle/reference.csv")
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (data+50).to_csv(folder / "shift.csv", index=False)
            self.assertLess(monitor("bundle/reference.csv", "history", folder), .3)
            train.assert_not_called()
            self.assertGreaterEqual(monitor(folder / "shift.csv", "history", folder), .3)
            train.assert_called_once_with("history", meta["target"], candidate=True)
