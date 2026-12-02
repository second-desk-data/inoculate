# Inoculate

Created by Jeremy Nicks.

Inoculate is an interference forecasting method and API for continual learning. Instead of rehearsing old examples at random, it measures how much each incoming training step would interfere with each old memory, by comparing their gradients, and spends a small fixed rehearsal budget on the memories most threatened, spread across classes and refreshed as training moves the threat. In the reference experiment, a small network trained on a second task after a first kept 0.950 of its first task accuracy under inoculated rehearsal, against 0.747 for random rehearsal and 0.453 for no protection, at the same rehearsal dose, across five seeds. That result is a small synthetic demonstration, not proof at the scale of large models. The full method, the numbers, and the honest limits are in REPORT.md.

How to run it is in the Quickstart below.

---

An interference forecasting API for continual learning.

## The problem in one paragraph

Neural networks forget. Train a model on something new and it erodes
what it learned before, a failure called catastrophic forgetting. It is
why production models ship frozen: they cannot keep learning the way a
brain does without losing themselves. The standard defenses are to
freeze important weights, or to rehearse old examples chosen at random
or kept in a fixed buffer.

## The idea

Do not rehearse at random, and do not try to remember everything.
Predict the collision before it happens. For every old memory in a
pool, measure how much the incoming new lesson interferes with it:
take the gradient of the new batch, take the gradient of the old
example, and dot them. If they point against each other, a training
step on the new data will raise that example's loss. That memory is
threatened. The rehearsal dose is the set of most threatened memories,
spread across classes so no class is left undefended, mixed into the
new training at a small fixed budget. An immune system for machine
memory: forecast the interference, inoculate against it.

One finding shapes the design. A dose picked once goes stale, because
the threat moves as training moves the model. The method therefore
works as a repeated call: the training loop asks for a fresh dose
every few rounds, a booster, instead of selecting once at the start.

## Quickstart

Everything runs on numpy and the Python standard library. No GPU, no
external calls.

Run the experiment (five seeds, six arms, writes results.json):

    python3 experiment.py

Run the tests:

    python3 -m unittest discover -s tests -v

Run the server (default port 8791):

    python3 server.py 8791

## API contract

### GET /health

Returns {"status": "ok", "service": "inoculate", "version": "0.1.0"}.

### POST /inoculate

Request body, JSON:

    {
      "old_examples": [[...], ...],   the memory pool, one row each
      "old_labels":   [0, 1, ...],    int label per old example
      "new_examples": [[...], ...],   the incoming new batch
      "new_labels":   [5, 6, ...],    int label per new example
      "budget":       25,             max old examples in the dose
      "hidden":       64,             optional, hidden layer size
      "epochs_old":   40,             optional, fit epochs on the pool
      "demo":         false           optional, see below
    }

Response, JSON:

    {
      "selected_indices": [12, 40, ...],   indices into the old pool
      "selected_scores":  [0.041, ...],    interference score per pick
      "budget": 25,
      "pool_size": 500,
      "method": "gradient_conflict_per_class_refreshed",
      "version": "0.1.0"
    }

The server fits a small MLP on the old pool per request, forecasts
interference against the new batch at the model's current state, and
returns the dose. It keeps no state between requests.

With "demo": true, the response also carries a "demo" object: the
server splits the caller's own data 80/20 and runs three arms (naive,
random rehearsal, inoculated) so the caller can see measured retention
on held out old data and accuracy on held out new data for their own
distribution before trusting the method in a real loop.

### How a real training loop uses it

1. Keep a memory pool of old examples, labeled.
2. Before a training round on new data, POST the new batch and the
   pool with your rehearsal budget.
3. Mix the returned dose into the round.
4. Call again every few rounds. Each call re-forecasts against the
   model's current state, so the dose tracks the moving threat.

In this demonstration the server trains its own small model per
request because there is no shared model to hold. In production the
same contract works against a caller supplied model state or a
gradient sketch of the new batch; the selection logic is the product,
the demo model is scaffolding.

## Files

    model.py        numpy MLP with exact per example gradients
    scoring.py      interference scorers and dose selectors
    experiment.py   the six arm experiment harness, writes results.json
    server.py       the API server, standard library http.server
    tests/          unittest suite: scoring, budgets, API shape
    results.json    measured results from the reference run
    REPORT.md       full write up: method, results, honest limits

## Status

Working proof of concept on synthetic data. See REPORT.md for the
numbers and for what this does and does not prove.


## More from Second Desk

- Data catalog and marketplace, 203,545 listings across 32 families: https://seconddesk.onrender.com
- US business filings API, 5.8 million plus records, plans and keys on the site: https://seconddesk.onrender.com
- Everything I publish, in one place: https://github.com/second-desk-data
