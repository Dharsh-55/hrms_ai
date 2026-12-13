"""Federated experiment: FedAvg vs local-only vs centralised reference.

Usable without Frappe:
    cd ~/uvtest/frappe-bench/apps/hrms_ai
    ../../env/bin/python -m hrms_ai.intelligence.core.experiment
"""
import json
import numpy as np

from ..config import MODEL_FEATURES, FL_PARAMS, CLASSES
from .datasets import load_branches
from .federated import BranchClient, FedAvgServer, local_only_baselines, centralised_reference
from .evaluation import majority_baseline
from .explain import global_importance


def run_federated_experiment(features=None, params=None, folder=None, callback=None, verbose=False):
    features = features or MODEL_FEATURES
    p = dict(FL_PARAMS, **(params or {}))
    data = load_branches(features, folder)
    clients = [BranchClient(name, X, y, features, seed=p["seed"]) for name, (X, y) in data.items()]
    server = FedAvgServer(clients, features, l2=p["l2"], seed=p["seed"])

    def cb(rec):
        if verbose:
            print(f"round {rec['round']:>2}  acc={rec['accuracy']:.3f}  macroF1={rec['macro_f1']:.3f}  "
                  f"loss={rec['loss']:.3f}  per-branch={rec['per_client_accuracy']}")
        if callback:
            callback(rec)

    trained, final = server.run(p["rounds"], p["local_epochs"], p["lr"], p["clip_norm"], p["noise_std"], cb)
    epochs = p["rounds"] * p["local_epochs"]
    local = local_only_baselines(clients, features, p["l2"], p["lr"], epochs)
    central = centralised_reference(clients, features, p["l2"], p["lr"], epochs)
    ytr = np.concatenate([c._ytr for c in clients])
    yte = np.concatenate([c._yte for c in clients])
    # Global importance computed on clients' training rows (in a real deployment
    # each client would compute and share only the aggregate).
    rows = []
    for c in clients:
        rows += [dict(zip(features, [None if np.isnan(v) else float(v) for v in x])) for x in c._Xtr]
    report = {
        "params": p, "features": features,
        "clients": {c.name: {"train": c.n_train, "test": int(len(c._yte)),
                             "class_counts": np.bincount(c._ytr, minlength=3).tolist()} for c in clients},
        "federated": final,
        "local_only": local,
        "centralised_reference": central,
        "majority_baseline": majority_baseline(ytr, yte),
        "history": server.history,
        "global_importance": global_importance(trained, rows),
        "classes": CLASSES,
    }
    trained.meta.update({"evaluation": {"federated_test_accuracy": final["accuracy"],
                                        "federated_test_macro_f1": final["macro_f1"]}})
    return trained, report


if __name__ == "__main__":
    t, r = run_federated_experiment(verbose=True)
    print("\n=== Held-out test (union of branch test splits, n=%d) ===" % r["federated"]["n"])
    print(f"{'Model':<34}{'Accuracy':>10}{'Macro-F1':>10}")
    print(f"{'Majority-class baseline':<34}{r['majority_baseline']['accuracy']:>10.3f}{r['majority_baseline']['macro_f1']:>10.3f}")
    for k, v in r["local_only"].items():
        print(f"{'Local only: ' + k:<34}{v['accuracy']:>10.3f}{v['macro_f1']:>10.3f}")
    print(f"{'Federated (FedAvg)':<34}{r['federated']['accuracy']:>10.3f}{r['federated']['macro_f1']:>10.3f}")
    print(f"{'Centralised (reference only)':<34}{r['centralised_reference']['accuracy']:>10.3f}{r['centralised_reference']['macro_f1']:>10.3f}")
    print("\nGlobal feature importance (mean |SHAP|):")
    for d in r["global_importance"]["overall"]:
        print(f"  {d['feature']:<24}{d['importance']:.3f}")
