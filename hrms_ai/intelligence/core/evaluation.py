"""Honest evaluation utilities (Issue 4). No sklearn dependency."""
import numpy as np

from ..config import CLASSES


def stratified_folds(y, k=5, seed=0):
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(k)]
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        for i, j in enumerate(idx):
            folds[i % k].append(j)
    return [np.array(sorted(f)) for f in folds]


def stratified_split(y, test_frac=0.2, seed=0):
    rng = np.random.default_rng(seed)
    test = []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        test.extend(idx[: max(1, int(round(len(idx) * test_frac)))])
    test = np.array(sorted(test))
    train = np.setdiff1d(np.arange(len(y)), test)
    return train, test


def confusion(y_true, y_pred, k=len(CLASSES)):
    M = np.zeros((k, k), int)
    for t, p in zip(y_true, y_pred):
        M[t, p] += 1
    return M


def metrics(y_true, y_pred, proba=None):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    M = confusion(y_true, y_pred)
    f1s, recalls = [], []
    for i in range(len(CLASSES)):
        tp = M[i, i]
        prec = tp / M[:, i].sum() if M[:, i].sum() else 0.0
        rec = tp / M[i, :].sum() if M[i, :].sum() else 0.0
        recalls.append(rec)
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    out = {
        "n": int(len(y_true)),
        "accuracy": round(float((y_true == y_pred).mean()), 4) if len(y_true) else None,
        "macro_f1": round(float(np.mean(f1s)), 4),
        "balanced_accuracy": round(float(np.mean(recalls)), 4),
        "per_class_f1": {c: round(float(f), 4) for c, f in zip(CLASSES, f1s)},
        "confusion_matrix": M.tolist(),
    }
    if proba is not None and len(y_true):
        out["log_loss"] = round(float(-np.log(proba[np.arange(len(y_true)), y_true] + 1e-12).mean()), 4)
    return out


def majority_baseline(y_train, y_test):
    maj = np.bincount(y_train, minlength=len(CLASSES)).argmax()
    return metrics(y_test, np.full(len(y_test), maj))


def bootstrap_ci(y_true, y_pred, n=1000, seed=0):
    """95% CI of accuracy: essential when the test set is tiny (e.g. 24 employees)."""
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if len(y_true) == 0:
        return None
    accs = [(y_true[i] == y_pred[i]).mean() for i in
            (rng.integers(0, len(y_true), len(y_true)) for _ in range(n))]
    return [round(float(np.percentile(accs, 2.5)), 4), round(float(np.percentile(accs, 97.5)), 4)]


def cross_validate(X, y, train_fn, k=5, seed=0):
    """train_fn(X_tr, y_tr) -> object with predict_proba(X)."""
    preds, probs, truth = [], [], []
    for f in stratified_folds(y, k, seed):
        tr = np.setdiff1d(np.arange(len(y)), f)
        m = train_fn(X[tr], y[tr])
        P = m(X[f])
        probs.append(P)
        preds.append(P.argmax(1))
        truth.append(y[f])
    yt, yp, P = np.concatenate(truth), np.concatenate(preds), np.vstack(probs)
    out = metrics(yt, yp, P)
    out["accuracy_ci95"] = bootstrap_ci(yt, yp)
    out["folds"] = k
    return out
