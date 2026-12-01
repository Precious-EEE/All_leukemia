"""Calibration and uncertainty utilities (numpy in, numpy out)."""
from __future__ import annotations

import numpy as np
import torch


def softmax(logits: np.ndarray, T: float = 1.0) -> np.ndarray:
    z = logits / T
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def fit_temperature(logits: np.ndarray, y: np.ndarray, max_iter: int = 200) -> float:
    """Temperature scaling (Guo et al., 2017) fitted by NLL on validation logits."""
    lg = torch.tensor(logits, dtype=torch.float64)
    yt = torch.tensor(y, dtype=torch.long)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter)
    nll = torch.nn.CrossEntropyLoss()

    def closure():
        opt.zero_grad()
        loss = nll(lg / log_t.exp(), yt)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().item())


def ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    conf = probs.max(1)
    pred = probs.argmax(1)
    acc = (pred == y).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    out = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            out += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(out)


def brier(probs: np.ndarray, y: np.ndarray) -> float:
    onehot = np.eye(probs.shape[1])[y]
    return float(((probs - onehot) ** 2).sum(1).mean())


def entropy(p: np.ndarray) -> np.ndarray:
    return -(p * np.log(np.clip(p, 1e-12, 1))).sum(-1)


def decompose(member_probs: np.ndarray) -> dict[str, np.ndarray]:
    """member_probs: (M, N, C) from ensemble members or MC-dropout passes.
    Returns predictive mean, total entropy, aleatoric (expected entropy) and
    epistemic (mutual information) uncertainty."""
    mean = member_probs.mean(0)
    total = entropy(mean)
    aleatoric = entropy(member_probs).mean(0)
    return {"mean": mean, "total": total, "aleatoric": aleatoric, "epistemic": total - aleatoric}


def risk_coverage(probs: np.ndarray, y: np.ndarray, uncertainty: np.ndarray) -> dict:
    """Selective prediction: keep the most certain cases, refer the rest.
    Returns the risk-coverage curve and its area (AURC, lower is better)."""
    order = np.argsort(uncertainty)  # most certain first
    err = (probs.argmax(1) != y)[order].astype(float)
    n = len(y)
    coverage = np.arange(1, n + 1) / n
    risk = np.cumsum(err) / np.arange(1, n + 1)
    return {"coverage": coverage, "risk": risk, "aurc": float(np.trapezoid(risk, coverage) if hasattr(np, "trapezoid") else np.trapz(risk, coverage))}


def threshold_for_risk(probs: np.ndarray, y: np.ndarray, uncertainty: np.ndarray, target_risk: float) -> float:
    """Largest uncertainty threshold whose retained set has error <= target_risk
    (chosen on validation data, then frozen for test/deployment)."""
    order = np.argsort(uncertainty)
    u = uncertainty[order]
    err = (probs.argmax(1) != y)[order].astype(float)
    risk = np.cumsum(err) / np.arange(1, len(y) + 1)
    ok = np.where(risk <= target_risk)[0]
    return float(u[ok[-1]]) if len(ok) else float(u[0]) - 1e-9
