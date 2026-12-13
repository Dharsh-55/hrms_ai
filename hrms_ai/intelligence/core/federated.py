"""Federated Learning: FedAvg over simulated branch clients (pure NumPy).

Design
* BranchClient holds its own rows. Raw rows never leave the object; the only
  things returned are (a) sufficient statistics for standardisation,
  (b) model parameters after local training, (c) aggregated evaluation counts.
* FedAvgServer orchestrates rounds: broadcast -> local fit -> weighted average.
* Method names mirror Flower's NumPyClient (get_parameters / fit / evaluate),
  so the clients can be wrapped in flwr later without changing the logic.

Privacy note: FL keeps raw records local but model updates can still leak
information (membership / reconstruction attacks). Optional update clipping +
Gaussian noise is provided as a mitigation; with the default noise_std=0 there
is NO formal differential-privacy guarantee. Secure aggregation is not
implemented (the server sees each client's update).
"""
import numpy as np

from ..config import CLASSES
from .model import Preprocessor, SoftmaxModel, TrainedModel, class_weights
from .evaluation import stratified_split, metrics


class BranchClient:
    def __init__(self, name, X, y, features, test_frac=0.2, seed=0):
        self.name = name
        self.features = features
        tr, te = stratified_split(y, test_frac, seed)
        self._Xtr, self._ytr = X[tr], y[tr]
        self._Xte, self._yte = X[te], y[te]
        self.pre = None

    # ---- step 0: federated standardisation -----------------------------
    def local_stats(self):
        return Preprocessor.sufficient_stats(self._Xtr)

    def set_preprocessor(self, pre):
        self.pre = pre

    @property
    def n_train(self):
        return len(self._ytr)

    # ---- Flower-style API ------------------------------------------------
    def fit(self, parameters, local_epochs, lr, l2, clip_norm=None, noise_std=0.0, rng=None):
        m = SoftmaxModel(len(self.features), l2=l2)
        m.set_parameters(parameters)
        Z = self.pre.transform(self._Xtr)
        m.fit(Z, self._ytr, epochs=local_epochs, lr=lr, sample_weight=class_weights(self._ytr))
        new = m.get_parameters()
        if clip_norm or noise_std:
            delta = [n - p for n, p in zip(new, parameters)]
            norm = np.sqrt(sum((d ** 2).sum() for d in delta))
            if clip_norm and norm > clip_norm:
                delta = [d * (clip_norm / norm) for d in delta]
            if noise_std:
                rng = rng or np.random.default_rng()
                delta = [d + rng.normal(0, noise_std, d.shape) for d in delta]
            new = [p + d for p, d in zip(parameters, delta)]
        return new, self.n_train, {"train_loss": m.loss(Z, self._ytr)}

    def evaluate(self, parameters, l2):
        m = SoftmaxModel(len(self.features), l2=l2)
        m.set_parameters(parameters)
        Z = self.pre.transform(self._Xte)
        pred = m.predict(Z)
        return {"n": int(len(self._yte)), "correct": int((pred == self._yte).sum()),
                "y_true": self._yte.tolist(), "y_pred": pred.tolist(),
                "loss": m.loss(Z, self._yte)}


class FedAvgServer:
    def __init__(self, clients, features, l2=0.05, seed=42):
        self.clients, self.features, self.l2 = clients, features, l2
        self.rng = np.random.default_rng(seed)
        self.history = []

    def federated_preprocessor(self):
        pre = Preprocessor.from_stats(self.features, [c.local_stats() for c in self.clients])
        for c in self.clients:
            c.set_preprocessor(pre)
        return pre

    @staticmethod
    def aggregate(results):
        """FedAvg: weight each client's parameters by its sample count."""
        total = sum(n for _, n, _ in results)
        return [sum(p[i] * (n / total) for p, n, _ in results) for i in range(len(results[0][0]))]

    def evaluate_global(self, params):
        evals = [c.evaluate(params, self.l2) for c in self.clients]
        yt = sum((e["y_true"] for e in evals), [])
        yp = sum((e["y_pred"] for e in evals), [])
        m = metrics(yt, yp)
        m["per_client_accuracy"] = {c.name: round(e["correct"] / e["n"], 4) if e["n"] else None
                                    for c, e in zip(self.clients, evals)}
        m["loss"] = round(sum(e["loss"] * e["n"] for e in evals) / max(1, sum(e["n"] for e in evals)), 4)
        return m

    def run(self, rounds=25, local_epochs=5, lr=0.3, clip_norm=None, noise_std=0.0, callback=None):
        pre = self.federated_preprocessor()
        params = SoftmaxModel(len(self.features), l2=self.l2, seed=0).get_parameters()
        for r in range(1, rounds + 1):
            results = [c.fit(params, local_epochs, lr, self.l2, clip_norm, noise_std, self.rng)
                       for c in self.clients]
            params = self.aggregate(results)
            ev = self.evaluate_global(params)
            rec = {"round": r, "accuracy": ev["accuracy"], "macro_f1": ev["macro_f1"],
                   "loss": ev["loss"], "per_client_accuracy": ev["per_client_accuracy"],
                   "train_loss": {c.name: round(m["train_loss"], 4)
                                  for c, (_, _, m) in zip(self.clients, results)}}
            self.history.append(rec)
            if callback:
                callback(rec)
        model = SoftmaxModel(len(self.features), l2=self.l2)
        model.set_parameters(params)
        final = self.evaluate_global(params)
        return TrainedModel(pre, model, {"training_mode": "Federated (FedAvg)", "rounds": rounds,
                                         "clients": [c.name for c in self.clients],
                                         "client_sizes": {c.name: c.n_train for c in self.clients}}), final


def local_only_baselines(clients, features, l2, lr, epochs):
    """Each branch trains alone; evaluated on the union of all branches' test sets.
    Shows what a branch gets WITHOUT collaboration."""
    out = {}
    for c in clients:
        m = SoftmaxModel(len(features), l2=l2)
        m.fit(c.pre.transform(c._Xtr), c._ytr, epochs=epochs, lr=lr, sample_weight=class_weights(c._ytr))
        yt, yp = [], []
        for o in clients:
            yt += o._yte.tolist()
            yp += m.predict(o.pre.transform(o._Xte)).tolist()
        out[c.name] = metrics(yt, yp)
    return out


def centralised_reference(clients, features, l2, lr, epochs):
    """Pool all training rows (NOT privacy-preserving) - upper-bound reference only."""
    X = np.vstack([c._Xtr for c in clients])
    y = np.concatenate([c._ytr for c in clients])
    pre = clients[0].pre
    m = SoftmaxModel(len(features), l2=l2).fit(pre.transform(X), y, epochs=epochs, lr=lr,
                                               sample_weight=class_weights(y))
    yt, yp = [], []
    for o in clients:
        yt += o._yte.tolist()
        yp += m.predict(pre.transform(o._Xte)).tolist()
    return metrics(yt, yp)


def label_index(labels):
    return np.array([CLASSES.index(l) for l in labels])
