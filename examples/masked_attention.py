"""Numerically stable masked scaled dot-product attention (pure NumPy).

Used by `examples/masked_attention.gate.py` to demonstrate three-layer numerical verification
on extreme logits, all-masked rows (no NaN), key/value permutation invariance, and closed-form anchors.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def masked_scaled_dot_product_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute masked scaled dot-product attention: softmax((Q K^T) / sqrt(d_k)) V.

    Args:
        q: Query matrix of shape (T_q, d_k).
        k: Key matrix of shape (T_k, d_k).
        v: Value matrix of shape (T_k, d_v).
        mask: Optional boolean mask of shape (T_q, T_k) where True means ALLOWED
            and False means MASKED OUT. If an entire row is False, its attention
            weights and output row are all zeros (never NaN).

    Returns:
        (output, weights) with shapes (T_q, d_v) and (T_q, T_k).
    """
    q_arr = np.asarray(q, dtype=np.float64)
    k_arr = np.asarray(k, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    d_k = q_arr.shape[-1]

    scores = (q_arr @ k_arr.T) / np.sqrt(float(d_k))
    if mask is not None:
        allow = np.asarray(mask, dtype=bool)
        has_any = np.any(allow, axis=-1, keepdims=True)
        masked_scores = np.where(allow, scores, -np.inf)
        row_max = np.where(has_any, np.max(np.where(allow, scores, -np.inf), axis=-1, keepdims=True), 0.0)
        shifted = np.where(allow, masked_scores - row_max, -np.inf)
        exp_s = np.where(allow, np.exp(shifted), 0.0)
        denom = np.sum(exp_s, axis=-1, keepdims=True)
        weights = np.where(denom > 0.0, exp_s / np.where(denom > 0.0, denom, 1.0), 0.0)
    else:
        row_max = np.max(scores, axis=-1, keepdims=True)
        exp_s = np.exp(scores - row_max)
        weights = exp_s / np.sum(exp_s, axis=-1, keepdims=True)

    out = weights @ v_arr
    return out, weights
