"""A small numpy MLP classifier with exact per example gradients.

The whole INOCULATE demonstration runs on this one model class so the
interference scoring, the experiment harness, and the API server all share
the same math. Parameters live in a dict of arrays so gradients can be
flattened, compared, and dotted against each other.
"""

import numpy as np

PARAM_KEYS = ("W1", "b1", "W2", "b2")


def init_params(d_in, d_hidden, n_classes, rng):
    params = {
        "W1": rng.normal(0.0, np.sqrt(2.0 / d_in), size=(d_in, d_hidden)),
        "b1": np.zeros(d_hidden),
        "W2": rng.normal(0.0, np.sqrt(2.0 / d_hidden), size=(d_hidden, n_classes)),
        "b2": np.zeros(n_classes),
    }
    return params


def forward(params, X):
    """Return (hidden activations, class probabilities) for rows of X."""
    H = np.tanh(X @ params["W1"] + params["b1"])
    logits = H @ params["W2"] + params["b2"]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    P = exp / exp.sum(axis=1, keepdims=True)
    return H, P


def predict(params, X):
    _, P = forward(params, X)
    return P.argmax(axis=1)


def accuracy(params, X, y):
    return float((predict(params, X) == y).mean())


def per_example_losses(params, X, y):
    _, P = forward(params, X)
    n = X.shape[0]
    return -np.log(np.clip(P[np.arange(n), y], 1e-12, 1.0))


def per_example_grads(params, X, y):
    """Gradient of each example's own loss, one row per example.

    Returns an array of shape (n_examples, n_parameters) in the fixed
    PARAM_KEYS order, flattened. This is the raw material for the
    interference score: the gradient of the new batch tells us which
    direction training is about to move, and the gradient of an old
    example tells us whether that move helps or hurts it.
    """
    H, P = forward(params, X)
    n = X.shape[0]
    onehot = np.zeros_like(P)
    onehot[np.arange(n), y] = 1.0
    D2 = P - onehot  # (n, classes)
    gW2 = np.einsum("nh,nc->nhc", H, D2)
    gb2 = D2
    D1 = (D2 @ params["W2"].T) * (1.0 - H ** 2)  # (n, hidden)
    gW1 = np.einsum("nd,nh->ndh", X, D1)
    gb1 = D1
    parts = [
        gW1.reshape(n, -1),
        gb1,
        gW2.reshape(n, -1),
        gb2,
    ]
    return np.concatenate(parts, axis=1)


def batch_grads(params, X, y):
    """Gradient of the mean loss over a batch, as a dict of arrays."""
    H, P = forward(params, X)
    n = X.shape[0]
    onehot = np.zeros_like(P)
    onehot[np.arange(n), y] = 1.0
    D2 = (P - onehot) / n
    gW2 = H.T @ D2
    gb2 = D2.sum(axis=0)
    D1 = (D2 @ params["W2"].T) * (1.0 - H ** 2)
    gW1 = X.T @ D1
    gb1 = D1.sum(axis=0)
    return {"W1": gW1, "b1": gb1, "W2": gW2, "b2": gb2}


def flatten_grads(grads_dict):
    return np.concatenate([grads_dict[k].ravel() for k in PARAM_KEYS])


def copy_params(params):
    return {k: v.copy() for k, v in params.items()}


class Adam:
    """Minimal Adam optimizer over a params dict."""

    def __init__(self, params, lr=0.01, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params, grads):
        self.t += 1
        for k in PARAM_KEYS:
            g = grads[k]
            self.m[k] = self.beta1 * self.m[k] + (1 - self.beta1) * g
            self.v[k] = self.beta2 * self.v[k] + (1 - self.beta2) * g ** 2
            m_hat = self.m[k] / (1 - self.beta1 ** self.t)
            v_hat = self.v[k] / (1 - self.beta2 ** self.t)
            params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
        return params


def train(params, X, y, epochs=40, lr=0.01):
    """Full batch Adam training. Mutates and returns params."""
    opt = Adam(params, lr=lr)
    for _ in range(epochs):
        grads = batch_grads(params, X, y)
        opt.step(params, grads)
    return params
