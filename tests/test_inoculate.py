"""Tests for INOCULATE: scoring, selection budgets, and the API shape.

Run from the inoculate folder: python3 -m unittest discover -s tests -v
"""

import json
import os
import sys
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

import model
import scoring
import server


def build_threat_scene():
    """A trained model, one directly threatened memory, one safe memory.

    Class 0 lives at +v, class 1 at -v, class 2 far away at +w. The new
    batch sits exactly on the class 0 home ground but wears label 1, so
    training on it must drag the boundary across the class 0 memories.
    The class 2 memory is nowhere near the fight and should score low.
    """
    rng = np.random.default_rng(7)
    d = 6
    v = np.zeros(d); v[0] = 2.0
    w = np.zeros(d); w[1] = 2.0
    centers = {0: v, 1: -v, 2: w}
    Xs, ys = [], []
    for lab, c in centers.items():
        Xs.append(c + rng.normal(0, 0.3, size=(15, d)))
        ys.append(np.full(15, lab))
    X_old = np.concatenate(Xs)
    y_old = np.concatenate(ys)
    params = model.init_params(d, 32, 3, np.random.default_rng(3))
    params = model.train(params, X_old, y_old, epochs=60, lr=0.01)
    assert model.accuracy(params, X_old, y_old) > 0.95

    threatened_x = v + rng.normal(0, 0.05, size=(1, d))
    safe_x = w + rng.normal(0, 0.05, size=(1, d))
    X_pool = np.concatenate([threatened_x, safe_x])
    y_pool = np.array([0, 2])
    X_new = v + rng.normal(0, 0.3, size=(12, d))
    y_new = np.full(12, 1)
    return params, X_pool, y_pool, X_new, y_new


class TestScoring(unittest.TestCase):
    def test_threatened_scores_higher_than_safe(self):
        params, X_pool, y_pool, X_new, y_new = build_threat_scene()
        conflict = scoring.gradient_conflict_scores(
            params, X_pool, y_pool, X_new, y_new)
        probe = scoring.probe_loss_rise_scores(
            params, X_pool, y_pool, X_new, y_new)
        self.assertGreater(conflict[0], conflict[1])
        self.assertGreater(probe[0], probe[1])

    def test_dose_picks_the_threatened_example(self):
        params, X_pool, y_pool, X_new, y_new = build_threat_scene()
        scores = scoring.gradient_conflict_scores(
            params, X_pool, y_pool, X_new, y_new)
        dose = scoring.select_dose(scores, 1)
        self.assertEqual(int(dose[0]), 0)


class TestBudget(unittest.TestCase):
    def test_select_dose_exact_budget(self):
        rng = np.random.default_rng(0)
        scores = rng.random(100)
        for budget in (0, 1, 7, 25, 100, 140):
            dose = scoring.select_dose(scores, budget)
            self.assertEqual(len(dose), min(budget, 100))
            self.assertEqual(len(set(dose.tolist())), len(dose))

    def test_select_dose_per_class_exact_budget_and_coverage(self):
        rng = np.random.default_rng(1)
        scores = rng.random(90)
        y = np.repeat([0, 1, 2], 30)
        dose = scoring.select_dose_per_class(scores, y, 25)
        self.assertEqual(len(dose), 25)
        self.assertEqual(len(set(dose.tolist())), 25)
        for c in (0, 1, 2):
            self.assertGreaterEqual(int((y[dose] == c).sum()), 7)

    def test_negative_budget_rejected(self):
        with self.assertRaises(ValueError):
            scoring.select_dose(np.array([1.0, 2.0]), -1)
        with self.assertRaises(ValueError):
            scoring.select_dose_per_class(
                np.array([1.0, 2.0]), np.array([0, 1]), -1)


class TestAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever,
                                      daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()

    def _post(self, payload):
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/inoculate",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read())

    def _payload(self, demo=False):
        rng = np.random.default_rng(11)
        d = 6
        old = np.concatenate([
            rng.normal([2, 0, 0, 0, 0, 0], 0.4, size=(20, d)),
            rng.normal([-2, 0, 0, 0, 0, 0], 0.4, size=(20, d))])
        new = np.concatenate([
            rng.normal([0, 2, 0, 0, 0, 0], 0.4, size=(15, d)),
            rng.normal([0, -2, 0, 0, 0, 0], 0.4, size=(15, d))])
        return {
            "old_examples": old.tolist(),
            "old_labels": [0] * 20 + [1] * 20,
            "new_examples": new.tolist(),
            "new_labels": [2] * 15 + [3] * 15,
            "budget": 6,
            "demo": demo,
        }

    def test_health(self):
        with urllib.request.urlopen(
                f"http://127.0.0.1:{self.port}/health",
                timeout=10) as resp:
            body = json.loads(resp.read())
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["service"], "inoculate")

    def test_inoculate_response_shape_and_budget(self):
        body = self._post(self._payload())
        self.assertEqual(body["pool_size"], 40)
        self.assertEqual(body["budget"], 6)
        self.assertEqual(len(body["selected_indices"]), 6)
        self.assertEqual(len(body["selected_scores"]), 6)
        self.assertEqual(len(set(body["selected_indices"])), 6)
        for i in body["selected_indices"]:
            self.assertGreaterEqual(i, 0)
            self.assertLess(i, 40)

    def test_inoculate_demo_mode(self):
        body = self._post(self._payload(demo=True))
        self.assertIn("demo", body)
        for arm in ("naive", "random", "inoculated"):
            self.assertIn(arm, body["demo"])
            self.assertIn("retention", body["demo"][arm])
            self.assertIn("new_accuracy", body["demo"][arm])


if __name__ == "__main__":
    unittest.main()
