"""INOCULATE experiment harness.

Question: when a model that knows Task A learns Task B, can a rehearsal
dose chosen by predicted interference protect A better than the same
size dose chosen at random?

Setup: a small numpy MLP with 10 outputs. Task A is five Gaussian
cluster classes and Task B is five different cluster classes drawn in
the same input space with heavy overlap, so the tasks genuinely fight.
Protocol per seed: train on A, record A test accuracy, then train on B
under several arms and measure A retention and B accuracy.

Arms (the rehearsal buffer in the mix never exceeds BUDGET examples):
  naive                B only, no rehearsal.
  random               BUDGET random A examples, fixed for all of B.
  inoculated_oneshot   BUDGET A examples by gradient conflict score
                       with per class coverage, picked once before B.
  random_refreshed     BUDGET random A examples, redrawn every
                       REFRESH_EVERY epochs. Control for refreshing.
  random_pc_refreshed  Same, with per class coverage. Strongest
                       random control.
  inoculated           The shipped INOCULATE method: gradient conflict
                       score with per class coverage, and the dose is
                       re-forecast every REFRESH_EVERY epochs, the way
                       a training loop would call the API for a booster.

Run: python3 experiment.py  (writes results.json, prints the table)
"""

import json

import numpy as np

import model
import scoring

D_IN = 20
HIDDEN = 64
N_CLASSES = 10
CENTER_SCALE = 1.3
CLUSTER_STD = 1.3
N_TRAIN_PER_CLASS = 100
N_TEST_PER_CLASS = 40
EPOCHS_A = 40
EPOCHS_B = 60
LR = 0.01
BUDGET = 25
REFRESH_EVERY = 10
SEEDS = (0, 1, 2, 3, 4)


def make_task(rng, centers, labels, n_per):
    Xs, ys = [], []
    for c, lab in zip(centers, labels):
        Xs.append(c + rng.normal(0, CLUSTER_STD, size=(n_per, D_IN)))
        ys.append(np.full(n_per, lab))
    return np.concatenate(Xs), np.concatenate(ys)


def build_tasks(seed):
    rng = np.random.default_rng(seed)
    centers_a = rng.normal(0, CENTER_SCALE, size=(5, D_IN))
    centers_b = rng.normal(0, CENTER_SCALE, size=(5, D_IN))
    Xa, ya = make_task(rng, centers_a, range(0, 5), N_TRAIN_PER_CLASS)
    Xa_te, ya_te = make_task(rng, centers_a, range(0, 5), N_TEST_PER_CLASS)
    Xb, yb = make_task(rng, centers_b, range(5, 10), N_TRAIN_PER_CLASS)
    Xb_te, yb_te = make_task(rng, centers_b, range(5, 10), N_TEST_PER_CLASS)
    return Xa, ya, Xa_te, ya_te, Xb, yb, Xb_te, yb_te


def train_with_doses(trained_a, Xa, ya, Xb, yb, dose_fn, refresh):
    """Train on B with a rehearsal dose supplied by dose_fn(params, chunk)."""
    p = model.copy_params(trained_a)
    if not refresh:
        dose = dose_fn(p, 0)
        Xm = np.concatenate([Xb, Xa[dose]]) if len(dose) else Xb
        ym = np.concatenate([yb, ya[dose]]) if len(dose) else yb
        return model.train(p, Xm, ym, epochs=EPOCHS_B, lr=LR)
    done = 0
    chunk = 0
    while done < EPOCHS_B:
        dose = dose_fn(p, chunk)
        Xm = np.concatenate([Xb, Xa[dose]]) if len(dose) else Xb
        ym = np.concatenate([yb, ya[dose]]) if len(dose) else yb
        step = min(REFRESH_EVERY, EPOCHS_B - done)
        p = model.train(p, Xm, ym, epochs=step, lr=LR)
        done += step
        chunk += 1
    return p


def run_seed(seed):
    Xa, ya, Xa_te, ya_te, Xb, yb, Xb_te, yb_te = build_tasks(seed)
    base = model.init_params(D_IN, HIDDEN, N_CLASSES,
                             np.random.default_rng(1000 + seed))
    trained_a = model.train(model.copy_params(base), Xa, ya,
                            epochs=EPOCHS_A, lr=LR)
    acc_a0 = model.accuracy(trained_a, Xa_te, ya_te)

    def conflict_pc(params_now, _chunk):
        s = scoring.gradient_conflict_scores(params_now, Xa, ya, Xb, yb)
        return scoring.select_dose_per_class(s, ya, BUDGET)

    rng_fixed = np.random.default_rng(555 + seed)
    fixed_random = rng_fixed.choice(Xa.shape[0], size=BUDGET, replace=False)
    rng_refresh = np.random.default_rng(555 + seed)
    rng_pc = np.random.default_rng(777 + seed)

    arms = {
        "naive": lambda p, c: np.empty(0, dtype=int),
        "random": lambda p, c: fixed_random,
        "inoculated_oneshot": conflict_pc,
        "random_refreshed": lambda p, c: rng_refresh.choice(
            Xa.shape[0], size=BUDGET, replace=False),
        "random_pc_refreshed": lambda p, c: scoring.select_dose_per_class(
            rng_pc.random(Xa.shape[0]), ya, BUDGET),
        "inoculated": conflict_pc,
    }
    refreshed = {"random_refreshed", "random_pc_refreshed", "inoculated"}
    results = {"a_accuracy_before_b": acc_a0, "arms": {}}
    for name, dose_fn in arms.items():
        p = train_with_doses(trained_a, Xa, ya, Xb, yb, dose_fn,
                             refresh=name in refreshed)
        results["arms"][name] = {
            "a_retention": model.accuracy(p, Xa_te, ya_te),
            "b_accuracy": model.accuracy(p, Xb_te, yb_te),
        }
    return results


def main():
    per_seed = {}
    for seed in SEEDS:
        per_seed[str(seed)] = run_seed(seed)
        r = per_seed[str(seed)]
        line = f"seed {seed}: A before B = {r['a_accuracy_before_b']:.3f} | "
        line += " | ".join(
            f"{name} ret {a['a_retention']:.3f} B {a['b_accuracy']:.3f}"
            for name, a in r["arms"].items())
        print(line, flush=True)

    summary = {}
    for name in per_seed[str(SEEDS[0])]["arms"]:
        ret = np.array([per_seed[str(s)]["arms"][name]["a_retention"]
                        for s in SEEDS])
        bacc = np.array([per_seed[str(s)]["arms"][name]["b_accuracy"]
                         for s in SEEDS])
        summary[name] = {
            "a_retention_mean": float(ret.mean()),
            "a_retention_std": float(ret.std()),
            "b_accuracy_mean": float(bacc.mean()),
            "b_accuracy_std": float(bacc.std()),
        }
    a0 = np.array([per_seed[str(s)]["a_accuracy_before_b"] for s in SEEDS])
    print(f"\nA accuracy before B training: mean {a0.mean():.3f}")
    print(f"{'arm':<22} {'A retention':>14} {'B accuracy':>12}")
    for name, s in summary.items():
        print(f"{name:<22} {s['a_retention_mean']:.3f} +/- "
              f"{s['a_retention_std']:.3f}   {s['b_accuracy_mean']:.3f} "
              f"+/- {s['b_accuracy_std']:.3f}")

    out = {
        "config": {
            "d_in": D_IN, "hidden": HIDDEN, "n_classes": N_CLASSES,
            "center_scale": CENTER_SCALE, "cluster_std": CLUSTER_STD,
            "n_train_per_class": N_TRAIN_PER_CLASS,
            "epochs_a": EPOCHS_A, "epochs_b": EPOCHS_B, "lr": LR,
            "budget": BUDGET, "refresh_every": REFRESH_EVERY,
            "seeds": list(SEEDS),
        },
        "a_accuracy_before_b_mean": float(a0.mean()),
        "per_seed": per_seed,
        "summary": summary,
    }
    with open("results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nwrote results.json")
    win = (summary["inoculated"]["a_retention_mean"]
           > summary["random"]["a_retention_mean"])
    print("WIN CONDITION (inoculated beats random at same budget):",
          "MET" if win else "NOT MET")


if __name__ == "__main__":
    main()
