"""Classification metrics with patient-level bootstrap confidence intervals."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             matthews_corrcoef, roc_auc_score, confusion_matrix)


def classification_metrics(probs: np.ndarray, y: np.ndarray) -> dict[str, float]:
    pred = probs.argmax(1)
    out = {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "f1": f1_score(y, pred, average="binary" if probs.shape[1] == 2 else "macro"),
        "mcc": matthews_corrcoef(y, pred),
    }
    if probs.shape[1] == 2:
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        out["sensitivity"] = tp / max(tp + fn, 1)
        out["specificity"] = tn / max(tn + fp, 1)
        if len(np.unique(y)) == 2:
            out["auc"] = roc_auc_score(y, probs[:, 1])
    elif len(np.unique(y)) == probs.shape[1]:
        out["auc"] = roc_auc_score(y, probs, multi_class="ovr")
    return {k: float(v) for k, v in out.items()}


def bootstrap_ci(probs: np.ndarray, y: np.ndarray, groups: np.ndarray, n_boot: int = 1000,
                 seed: int = 0, alpha: float = 0.05) -> dict[str, tuple[float, float]]:
    """Resample *patients* (not images) with replacement, so the interval
    reflects between-patient variability."""
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx_by_g = {g: np.where(groups == g)[0] for g in ug}
    samples: dict[str, list[float]] = {}
    for _ in range(n_boot):
        pick = rng.choice(ug, size=len(ug), replace=True)
        idx = np.concatenate([idx_by_g[g] for g in pick])
        if len(np.unique(y[idx])) < 2:
            continue
        for k, v in classification_metrics(probs[idx], y[idx]).items():
            samples.setdefault(k, []).append(v)
    return {k: (float(np.quantile(v, alpha / 2)), float(np.quantile(v, 1 - alpha / 2))) for k, v in samples.items()}
