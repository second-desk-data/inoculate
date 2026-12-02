"""INOCULATE API server. Python standard library only, plus numpy.

Endpoints:
  GET  /health     Liveness and version.
  POST /inoculate  Forecast interference and return the rehearsal dose.

POST /inoculate request body (JSON):
  old_examples   list of rows, the memory pool the caller can rehearse.
  old_labels     list of int labels, one per old example.
  new_examples   list of rows, the incoming new batch.
  new_labels     list of int labels, one per new example.
  budget         int, how many old examples the dose may contain.
  hidden         optional int, hidden layer size (default 64).
  epochs_old     optional int, epochs used to fit the model on the old
                 pool before forecasting (default 40).
  demo           optional bool. When true, the server also runs the
                 three arm comparison (naive, random, inoculated) on
                 the caller's own data with an internal 80/20 split,
                 and returns the measured retention for each arm.

Response (JSON):
  selected_indices   indices into the old pool that form the dose.
  selected_scores    interference score of each selected example.
  budget             the budget as applied.
  pool_size          number of old examples received.
  method             the selection method used.
  demo               present only when demo was requested: per arm
                     retention on held out old data and accuracy on
                     held out new data.

The intended use in a real training loop: fit or hold your model on the
old task, then before each training round on new data, send the new
batch and the memory pool and mix the returned dose into the round.
Call again every few rounds for a booster dose. The forecast is made
against the model's current state, so a dose goes stale as training
moves the model; that is why the method is a repeated call, not a
one time selection.

Run: python3 server.py [port]   (default port 8791)
"""

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

import model
import scoring

VERSION = "0.1.0"
METHOD = "gradient_conflict_per_class_refreshed"
DEFAULT_HIDDEN = 64
DEFAULT_EPOCHS_OLD = 40
LR = 0.01
REFRESH_EVERY = 10


def _as_arrays(payload):
    X_old = np.asarray(payload["old_examples"], dtype=float)
    y_old = np.asarray(payload["old_labels"], dtype=int)
    X_new = np.asarray(payload["new_examples"], dtype=float)
    y_new = np.asarray(payload["new_labels"], dtype=int)
    if X_old.ndim != 2 or X_new.ndim != 2:
        raise ValueError("examples must be 2D arrays of rows")
    if X_old.shape[1] != X_new.shape[1]:
        raise ValueError("old and new examples must share a feature size")
    if X_old.shape[0] != y_old.shape[0] or X_new.shape[0] != y_new.shape[0]:
        raise ValueError("labels must match examples one to one")
    return X_old, y_old, X_new, y_new


def _n_classes(y_old, y_new):
    return int(max(y_old.max(initial=0), y_new.max(initial=0))) + 1


def compute_dose(X_old, y_old, X_new, y_new, budget, hidden, epochs_old, seed=0):
    """Train on the old pool, forecast interference, select the dose."""
    rng = np.random.default_rng(seed)
    params = model.init_params(X_old.shape[1], hidden,
                               _n_classes(y_old, y_new), rng)
    params = model.train(params, X_old, y_old, epochs=epochs_old, lr=LR)
    scores = scoring.gradient_conflict_scores(params, X_old, y_old,
                                              X_new, y_new)
    dose = scoring.select_dose_per_class(scores, y_old, budget)
    return dose, scores


def run_demo(X_old, y_old, X_new, y_new, budget, hidden, seed=0):
    """Three arm comparison on the caller's data with an 80/20 split."""
    rng = np.random.default_rng(seed)

    def split(X, y):
        idx = rng.permutation(X.shape[0])
        cut = max(1, int(0.8 * len(idx)))
        return (X[idx[:cut]], y[idx[:cut]], X[idx[cut:]], y[idx[cut:]])

    Xo_tr, yo_tr, Xo_te, yo_te = split(X_old, y_old)
    Xn_tr, yn_tr, Xn_te, yn_te = split(X_new, y_new)
    n_classes = _n_classes(y_old, y_new)
    base = model.init_params(X_old.shape[1], hidden, n_classes,
                             np.random.default_rng(1000 + seed))
    trained = model.train(model.copy_params(base), Xo_tr, yo_tr,
                          epochs=DEFAULT_EPOCHS_OLD, lr=LR)
    epochs_b = 60

    def finish(p):
        return {
            "retention": model.accuracy(p, Xo_te, yo_te),
            "new_accuracy": model.accuracy(p, Xn_te, yn_te),
        }

    arms = {}
    p = model.train(model.copy_params(trained), Xn_tr, yn_tr,
                    epochs=epochs_b, lr=LR)
    arms["naive"] = finish(p)

    dose = np.random.default_rng(555 + seed).choice(
        Xo_tr.shape[0], size=min(budget, Xo_tr.shape[0]), replace=False)
    Xm = np.concatenate([Xn_tr, Xo_tr[dose]])
    ym = np.concatenate([yn_tr, yo_tr[dose]])
    p = model.train(model.copy_params(trained), Xm, ym,
                    epochs=epochs_b, lr=LR)
    arms["random"] = finish(p)

    p = model.copy_params(trained)
    done = 0
    while done < epochs_b:
        s = scoring.gradient_conflict_scores(p, Xo_tr, yo_tr, Xn_tr, yn_tr)
        dose = scoring.select_dose_per_class(s, yo_tr, budget)
        Xm = np.concatenate([Xn_tr, Xo_tr[dose]])
        ym = np.concatenate([yn_tr, yo_tr[dose]])
        step = min(REFRESH_EVERY, epochs_b - done)
        p = model.train(p, Xm, ym, epochs=step, lr=LR)
        done += step
    arms["inoculated"] = finish(p)
    return arms


def handle_inoculate(payload):
    X_old, y_old, X_new, y_new = _as_arrays(payload)
    budget = int(payload["budget"])
    if budget < 0:
        raise ValueError("budget must be non-negative")
    hidden = int(payload.get("hidden", DEFAULT_HIDDEN))
    epochs_old = int(payload.get("epochs_old", DEFAULT_EPOCHS_OLD))
    dose, scores = compute_dose(X_old, y_old, X_new, y_new, budget,
                                hidden, epochs_old)
    response = {
        "selected_indices": [int(i) for i in dose],
        "selected_scores": [float(scores[i]) for i in dose],
        "budget": budget,
        "pool_size": int(X_old.shape[0]),
        "method": METHOD,
        "version": VERSION,
    }
    if payload.get("demo"):
        response["demo"] = run_demo(X_old, y_old, X_new, y_new, budget,
                                    hidden)
    return response


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send_json(200, {"status": "ok", "service": "inoculate",
                                  "version": VERSION})
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/inoculate":
            self._send_json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length) or b"{}")
            self._send_json(200, handle_inoculate(payload))
        except (ValueError, KeyError, TypeError) as exc:
            self._send_json(400, {"error": str(exc)})

    def log_message(self, *args):
        pass


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8791
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"inoculate {VERSION} listening on 127.0.0.1:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
