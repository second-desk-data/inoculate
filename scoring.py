"""Interference scoring: predict which old memories a new lesson will hurt.

The core idea of INOCULATE. Before training on new data, forecast the
collision. A training step on the new batch moves the parameters along
the negative batch gradient. To first order, the loss of an old example
changes by the dot product of its own gradient with that move. If the
two gradients point against each other, the step raises the old loss:
that memory is threatened, and it belongs in the rehearsal dose.

Scorers provided:

gradient_conflict_scores
    score(old example) = - (grad of old example) . (mean grad of new batch)
    Higher means the new lesson pushes harder against this memory.

probe_loss_rise_scores
    Take one plain gradient step on the new batch on a copy of the model,
    then measure how much each old example's loss actually rose. The
    direct measurement version of the same forecast.

cosine_conflict_scores
    The gradient conflict normalized by gradient sizes, so direction of
    opposition counts rather than raw gradient magnitude.

Selectors provided:

select_dose
    The top budget examples by score, nothing else.

select_dose_per_class
    The budget is split as evenly as possible across the classes present
    in the old pool, taking the most threatened examples inside each
    class. Experiments showed a pure top budget selection can spend the
    whole dose on one threatened class and leave the rest undefended;
    coverage plus targeting beat both pure targeting and pure random.
"""

import numpy as np

import model


def gradient_conflict_scores(params, X_old, y_old, X_new, y_new):
    """First order forecast of loss rise for every old example."""
    g_old = model.per_example_grads(params, X_old, y_old)  # (n_old, p)
    g_new = model.flatten_grads(model.batch_grads(params, X_new, y_new))  # (p,)
    # A step of size lr along -g_new changes loss_i by about -lr * g_i . g_new.
    # The lr factor is common to all examples, so rank by the raw value.
    return -(g_old @ g_new)


def probe_loss_rise_scores(params, X_old, y_old, X_new, y_new, probe_lr=0.05):
    """Measured loss rise after one probe step on the new batch."""
    before = model.per_example_losses(params, X_old, y_old)
    stepped = model.copy_params(params)
    grads = model.batch_grads(stepped, X_new, y_new)
    for k in model.PARAM_KEYS:
        stepped[k] -= probe_lr * grads[k]
    after = model.per_example_losses(stepped, X_old, y_old)
    return after - before


def cosine_conflict_scores(params, X_old, y_old, X_new, y_new):
    """Gradient conflict normalized to a pure direction measure."""
    g_old = model.per_example_grads(params, X_old, y_old)
    g_new = model.flatten_grads(model.batch_grads(params, X_new, y_new))
    dots = -(g_old @ g_new)
    norms = np.linalg.norm(g_old, axis=1) * np.linalg.norm(g_new)
    return dots / np.maximum(norms, 1e-12)


def select_dose(scores, budget):
    """Indices of the top budget scoring examples. Budget respected exactly.

    Ties break by index order so selection is deterministic for a fixed
    score vector. If budget meets or exceeds the pool size, the whole
    pool is returned in score order.
    """
    scores = np.asarray(scores, dtype=float)
    n = scores.shape[0]
    budget = int(budget)
    if budget < 0:
        raise ValueError("budget must be non-negative")
    if budget == 0 or n == 0:
        return np.empty(0, dtype=int)
    order = np.argsort(-scores, kind="stable")
    return order[: min(budget, n)]


def select_dose_per_class(scores, y_old, budget):
    """Top scoring examples with the budget spread across pool classes.

    Each class present in the pool gets an equal share of the budget
    (earlier classes in sorted order take the remainder one each), and
    inside a class the most threatened examples win. Total returned is
    exactly min(budget, pool size) as long as every class holds enough
    examples; any shortfall from a small class is handed to the highest
    scoring examples not yet picked, so the budget is still spent fully.
    """
    scores = np.asarray(scores, dtype=float)
    y_old = np.asarray(y_old)
    n = scores.shape[0]
    budget = int(budget)
    if budget < 0:
        raise ValueError("budget must be non-negative")
    if budget == 0 or n == 0:
        return np.empty(0, dtype=int)
    budget = min(budget, n)
    classes = np.unique(y_old)
    per = budget // len(classes)
    extra = budget - per * len(classes)
    picked = []
    for i, c in enumerate(classes):
        idx = np.where(y_old == c)[0]
        k = per + (1 if i < extra else 0)
        order = idx[np.argsort(-scores[idx], kind="stable")]
        picked.extend(order[:k].tolist())
    if len(picked) < budget:
        rest = np.argsort(-scores, kind="stable")
        chosen = set(picked)
        for j in rest:
            if len(picked) >= budget:
                break
            if int(j) not in chosen:
                picked.append(int(j))
    return np.array(sorted(picked), dtype=int)
