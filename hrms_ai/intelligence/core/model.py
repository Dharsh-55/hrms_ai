"""Multinomial logistic regression (softmax) in NumPy.

Why this model:
* Parametric -> weights can be averaged with FedAvg (Federated Learning).
* Exact, class-specific SHAP values exist in closed form (see explain.py).
* With a few hundred tabular rows it is competitive with tree ensembles and
  far less prone to over-fitting.
"""
import json
import numpy as np

from ..config import CLASSES


class Preprocessor:
    """Mean-imputation + standardisation. Statistics can be computed centrally
    or federated (from per-client count / sum / sum-of-squares only)."""

    def __init__(self, features, mean=None, std=None):
        self.features = list(features)
        self.mean = None if mean is None else np.asarray(mean, float)
        self.std = None if std is None else np.asarray(std, float)

    @staticmethod
    def sufficient_stats(X):
        X = np.asarray(X, float)
        mask = ~np.isnan(X)
        Xz = np.where(mask, X, 0.0)
        return {"n": mask.sum(0).tolist(), "s": Xz.sum(0).tolist(), "ss": (Xz ** 2).sum(0).tolist()}

    @classmethod
    def from_stats(cls, features, stats_list):
        n = sum(np.asarray(s["n"], float) for s in stats_list)
        s = sum(np.asarray(t["s"], float) for t in stats_list)
        ss = sum(np.asarray(t["ss"], float) for t in stats_list)
        n = np.maximum(n, 1)
        mean = s / n
        var = np.maximum(ss / n - mean ** 2, 1e-12)
        return cls(features, mean, np.sqrt(var))

    def fit(self, X):
        return Preprocessor.from_stats(self.features, [self.sufficient_stats(X)])

    def transform(self, X):
        X = np.asarray(X, float).copy()
        idx = np.where(np.isnan(X))
        X[idx] = np.take(self.mean, idx[1])
        return (X - self.mean) / self.std

    def to_dict(self):
        return {"features": self.features, "mean": self.mean.tolist(), "std": self.std.tolist()}


class SoftmaxModel:
    def __init__(self, n_features, n_classes=len(CLASSES), l2=0.05, seed=0):
        rng = np.random.default_rng(seed)
        self.W = rng.normal(0, 0.01, (n_classes, n_features))
        self.b = np.zeros(n_classes)
        self.l2 = l2

    # parameters as a flat list of arrays (same shape as Flower's NumPy API)
    def get_parameters(self):
        return [self.W.copy(), self.b.copy()]

    def set_parameters(self, params):
        self.W, self.b = params[0].copy(), params[1].copy()

    def logits(self, Z):
        return Z @ self.W.T + self.b

    def predict_proba(self, Z):
        L = self.logits(Z)
        L -= L.max(1, keepdims=True)
        E = np.exp(L)
        return E / E.sum(1, keepdims=True)

    def predict(self, Z):
        return self.predict_proba(Z).argmax(1)

    def loss(self, Z, y, sample_weight=None):
        P = self.predict_proba(Z)
        w = np.ones(len(y)) if sample_weight is None else sample_weight
        ce = -(w * np.log(P[np.arange(len(y)), y] + 1e-12)).sum() / w.sum()
        return float(ce + 0.5 * self.l2 * (self.W ** 2).sum())

    def fit(self, Z, y, epochs=400, lr=0.3, sample_weight=None):
        """Full-batch gradient descent (deterministic, tiny data)."""
        n, k = len(y), self.W.shape[0]
        Y = np.eye(k)[y]
        w = np.ones(n) if sample_weight is None else np.asarray(sample_weight, float)
        w = w / w.sum()
        for _ in range(epochs):
            P = self.predict_proba(Z)
            G = (P - Y) * w[:, None]
            self.W -= lr * (G.T @ Z + self.l2 * self.W)
            self.b -= lr * G.sum(0)
        return self


def class_weights(y, k=len(CLASSES)):
    """Inverse-frequency weights so minority risk classes are not ignored."""
    counts = np.bincount(y, minlength=k).astype(float)
    counts[counts == 0] = 1
    return (len(y) / (k * counts))[y]


class TrainedModel:
    """Preprocessor + SoftmaxModel bundle, serialisable to JSON for the
    AI Model Registry."""

    def __init__(self, pre, model, meta=None):
        self.pre, self.model, self.meta = pre, model, meta or {}

    @property
    def features(self):
        return self.pre.features

    def vectorise(self, rows):
        return np.array([[np.nan if r.get(f) is None else float(r[f]) for f in self.features]
                         for r in rows], float)

    def predict_proba_rows(self, rows):
        return self.model.predict_proba(self.pre.transform(self.vectorise(rows)))

    def to_json(self):
        return json.dumps({
            "pre": self.pre.to_dict(), "W": self.model.W.tolist(), "b": self.model.b.tolist(),
            "l2": self.model.l2, "classes": CLASSES, "meta": self.meta,
        })

    @classmethod
    def from_json(cls, s):
        d = json.loads(s) if isinstance(s, str) else s
        pre = Preprocessor(d["pre"]["features"], d["pre"]["mean"], d["pre"]["std"])
        m = SoftmaxModel(len(pre.features), len(d["classes"]), d.get("l2", 0.05))
        m.W, m.b = np.asarray(d["W"], float), np.asarray(d["b"], float)
        return cls(pre, m, d.get("meta", {}))


def train_centralised(X, y, features, l2=0.05, lr=0.3, epochs=400, balanced=True):
    pre = Preprocessor(features).fit(X)
    Z = pre.transform(X)
    m = SoftmaxModel(len(features), l2=l2).fit(
        Z, y, epochs=epochs, lr=lr, sample_weight=class_weights(y) if balanced else None)
    return TrainedModel(pre, m)
