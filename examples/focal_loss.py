"""Numerically stable multiclass Focal Loss and exact gradient w.r.t. logits.

Used by `examples/focal_loss.gate.py` to demonstrate three-layer numerical verification.
Handles extreme logits (+-1e4) and fractional focusing parameters (e.g. gamma=0.5)
when the target class probability saturates (p_t -> 1.0, 1 - p_t -> 0.0).
"""

from __future__ import annotations

from typing import Tuple

import numpy as np


def multiclass_focal_loss_and_grad(
    logits: np.ndarray,
    targets: np.ndarray,
    gamma: float = 2.0,
) -> Tuple[float, np.ndarray]:
    """Compute mean multiclass focal loss and its exact gradient w.r.t. `logits`.

    For each sample i with ground-truth class y_i and softmax probability p_t = softmax(z_i)[y_i]:
        L_i = -(1 - p_t)^gamma * log(p_t)
        L   = (1 / N) * sum_i L_i

    Args:
        logits: Array of shape (N, C). Remains numerically finite for extreme inputs (+-1e4)
            and fractional gamma >= 0 even when p_t saturates to 1.0.
        targets: Integer class indices of shape (N,) in [0, C - 1].
        gamma: Focusing parameter >= 0. At gamma == 0.0, reduces identically to cross-entropy.

    Returns:
        (loss, grad_logits) where loss is a Python float and grad_logits has shape (N, C).
    """
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(targets, dtype=np.int64)
    z_shift = z - np.max(z, axis=1, keepdims=True)
    lse = np.log(np.sum(np.exp(z_shift), axis=1, keepdims=True))
    log_p = z_shift - lse
    p = np.exp(log_p)

    n = z.shape[0]
    idx = np.arange(n)
    pt = p[idx, y]
    log_pt = log_p[idx, y]
    one_minus_pt = np.clip(1.0 - pt, 0.0, 1.0)

    if gamma == 0.0:
        loss_vec = -log_pt
        d_log_pt = -np.ones_like(pt)
    else:
        loss_vec = -(one_minus_pt ** gamma) * log_pt
        # When p_t -> 1 (1 - p_t -> 0) and 0 < gamma < 1, (1 - p_t)^(gamma - 1) * log(p_t) -> 0
        # because log(p_t) = log(1 - q) ~ -q, so q^(gamma - 1) * (-q) = -q^gamma -> 0.
        # Compute safely without evaluating 0.0**(negative) * 0.0 = NaN.
        safe_q = np.where(one_minus_pt > 0.0, one_minus_pt, 1.0)
        second_term = np.where(
            one_minus_pt > 0.0,
            gamma * pt * (safe_q ** (gamma - 1.0)) * log_pt,
            0.0,
        )
        d_log_pt = -(one_minus_pt ** gamma) + second_term

    loss = float(np.mean(loss_vec))
    grad = -d_log_pt[:, None] * p
    grad[idx, y] += d_log_pt
    return loss, grad / n
