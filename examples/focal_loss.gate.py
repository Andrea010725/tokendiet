"""Example three-layer verification gate for Multiclass Focal Loss + Exact Gradient.

Why all three layers matter:
- A vacuous implementation returning `loss=0.0, grad=zeros` passes Layer 1 (contract)
  and Layer 2 (finite-difference gradcheck), and is only caught by Layer 3 (definition anchor).
- Plain cross-entropy (ignoring `gamma`) passes contract, gradcheck, and the `gamma=0` limit,
  and is caught by the analytical closed-form check at `gamma=2`.
- Saturated target logits (+1e4 on the true class) with fractional `gamma=0.5` trigger `0**(-0.5) * 0 = NaN`
  in naive implementations and are caught by Layer 1 boundary stress tests.
"""

from __future__ import annotations

import numpy as np

from focal_loss import multiclass_focal_loss_and_grad
from tokendiet.gate import (
    check_degenerate_limit,
    check_finite_and_shape,
    check_gradcheck,
    contract,
    definition_anchor,
    self_consistency,
)


@contract
def test_shapes_extreme_and_saturated_logits() -> str:
    rng = np.random.default_rng(314)
    big = rng.normal(0, 1.0, size=(3, 4)) + np.array([[1e4], [-1e4], [5e3]])
    targets = np.array([1, 2, 0])
    for gamma in (0.0, 0.5, 1.0, 2.0):
        loss, grad = multiclass_focal_loss_and_grad(big, targets, gamma=gamma)
        check_finite_and_shape(loss, (), name=f"loss(gamma={gamma})")
        check_finite_and_shape(grad, big.shape, name=f"grad(gamma={gamma})")

    # Saturated true class (p_t == 1.0 in float64) across fractional and integer gamma
    sat = np.array([[1e4, -1e4, -1e4, -1e4]], dtype=np.float64)
    for gamma in (0.0, 0.5, 1.0, 2.0):
        loss, grad = multiclass_focal_loss_and_grad(sat, np.array([0]), gamma=gamma)
        check_finite_and_shape(loss, (), name=f"sat_loss(gamma={gamma})")
        check_finite_and_shape(grad, sat.shape, name=f"sat_grad(gamma={gamma})")
    return "finite on extreme & saturated logits for gamma in (0, 0.5, 1, 2)"


@self_consistency
def test_finite_difference_gradient() -> str:
    rng = np.random.default_rng(314)
    logits = rng.normal(0, 1.5, size=(6, 4))
    targets = np.array([0, 3, 1, 2, 0, 1])
    errs = [
        check_gradcheck(multiclass_focal_loss_and_grad, logits, targets, gamma=g, atol=1e-6)
        for g in (0.5, 2.0)
    ]
    return f"max_err={max(errs):.2e}"


@definition_anchor
def test_degenerate_gamma_zero_and_analytical_point() -> str:
    # 1. Degenerate limit: at gamma=0.0, focal loss reduces identically to cross-entropy.
    def _ref_ce(logits: np.ndarray, targets: np.ndarray) -> tuple:
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_s = np.exp(shifted)
        probs = exp_s / np.sum(exp_s, axis=1, keepdims=True)
        n = logits.shape[0]
        loss = float(-np.mean(np.log(probs[np.arange(n), targets] + 1e-30)))
        grad = probs.copy()
        grad[np.arange(n), targets] -= 1.0
        grad /= n
        return loss, grad

    rng = np.random.default_rng(7)
    logits = rng.normal(0, 1.2, size=(5, 4))
    targets = np.array([0, 2, 1, 3, 0])
    err_ce = check_degenerate_limit(
        lambda x, y: multiclass_focal_loss_and_grad(x, y, gamma=0.0),
        _ref_ce,
        logits,
        targets,
        atol=1e-7,
        label="gamma=0_vs_CE",
    )

    # 2. Analytical closed form: uniform logits -> p_t = 1/K, loss = -(1 - 1/K)^gamma * log(1/K).
    k = 4
    z = np.zeros((1, k), dtype=np.float64)
    loss_u, _ = multiclass_focal_loss_and_grad(z, np.array([0]), gamma=2.0)
    expected_u = -((1.0 - 1.0 / k) ** 2.0) * np.log(1.0 / k)
    err_u = abs(float(loss_u) - expected_u)
    assert err_u < 1e-9, f"Analytical uniform-logit focal loss mismatch: got {loss_u}, expected {expected_u}"
    return f"gamma0_ce_err={err_ce:.2e}, uniform_err={err_u:.2e}"
