"""Example three-layer verification gate for Masked Scaled Dot-Product Attention.

Catches common LLM/research bugs that slip past basic shape tests:
- Missing 1/sqrt(d_k) scaling (passes shape & row-sum checks, fails Layer 3 analytical anchor)
- Softmax overflow on large queries/keys (caught by Layer 1 +-1e3 stress test)
- NaN propagation when an entire attention row is masked out (caught by Layer 1)
- Mask sign inversion (True vs False swapped, caught by Layer 3 single-allowed-key anchor)
"""

from __future__ import annotations

import numpy as np

from masked_attention import masked_scaled_dot_product_attention
from tokendiet.gate import (
    check_finite_and_shape,
    contract,
    definition_anchor,
    self_consistency,
)


@contract
def test_extreme_logits_and_all_masked_row() -> str:
    rng = np.random.default_rng(42)
    q = rng.normal(0.0, 1e3, size=(4, 8))
    k = rng.normal(0.0, 1.0, size=(5, 8))
    v = rng.normal(0.0, 1.0, size=(5, 6))
    mask = np.array(
        [
            [True, False, False, False, False],
            [True, True, False, False, False],
            [False, False, False, False, False],  # all-masked row must stay finite (zeros)
            [True, True, True, True, True],
        ],
        dtype=bool,
    )
    out, w = masked_scaled_dot_product_attention(q, k, v, mask=mask)
    check_finite_and_shape(out, (4, 6), name="out")
    check_finite_and_shape(w, (4, 5), name="weights")
    assert np.allclose(w[2], 0.0) and np.allclose(out[2], 0.0), "All-masked row must produce zeros"
    assert np.allclose(w[~mask], 0.0), "Masked entries must have exact 0 weight"
    return "extreme logits + all-masked row finite and zeroed"


@self_consistency
def test_probability_simplex_and_kv_permutation_invariance() -> str:
    rng = np.random.default_rng(7)
    q = rng.normal(size=(3, 4))
    k = rng.normal(size=(5, 4))
    v = rng.normal(size=(5, 6))
    mask = np.array(
        [
            [True, True, False, True, False],
            [False, True, True, True, True],
            [True, False, True, False, True],
        ],
        dtype=bool,
    )
    out1, w1 = masked_scaled_dot_product_attention(q, k, v, mask=mask)
    assert np.all(w1 >= -1e-12) and np.allclose(np.sum(w1, axis=-1), 1.0, atol=1e-7)

    # Permuting K, V, and mask columns identically must leave attention output invariant
    perm = np.array([3, 0, 4, 1, 2])
    out2, _ = masked_scaled_dot_product_attention(q, k[perm], v[perm], mask=mask[:, perm])
    err = float(np.max(np.abs(out1 - out2)))
    assert err < 1e-10, f"KV permutation invariance violated: max_err={err:.3e}"
    return f"simplex ok, kv_perm_err={err:.2e}"


@definition_anchor
def test_single_key_copy_and_scaling_factor_anchor() -> str:
    # 1. Degenerate limit: single allowed key must copy that value vector verbatim
    q = np.array([[1.0, 2.0, -1.0, 0.5]])
    k = np.array([[0.2, -0.3, 0.4, 0.1], [5.0, 5.0, 5.0, 5.0], [-1.0, 0.0, 2.0, 1.0]])
    v = np.array([[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]])
    mask = np.array([[False, False, True]])
    out, w = masked_scaled_dot_product_attention(q, k, v, mask=mask)
    assert np.allclose(w, [[0.0, 0.0, 1.0]], atol=1e-12)
    assert np.allclose(out, [[50.0, 60.0]], atol=1e-12)

    # 2. Analytical scaling anchor: d_k = 4 -> sqrt(d_k) = 2; scores = [0, 2] / 2 = [0, 1]
    q2 = np.array([[1.0, 0.0, 0.0, 0.0]])
    k2 = np.array([[0.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0]])
    v2 = np.array([[0.0], [1.0]])
    out2, w2 = masked_scaled_dot_product_attention(q2, k2, v2)
    expected_w1 = float(np.exp(1.0) / (1.0 + np.exp(1.0)))
    err = abs(float(w2[0, 1]) - expected_w1)
    assert err < 1e-12, f"Missing or wrong 1/sqrt(d_k) scaling: got w1={w2[0, 1]}, expected {expected_w1}"
    assert abs(float(out2[0, 0]) - expected_w1) < 1e-12
    return f"single_key_copy ok, scale_anchor_err={err:.2e}"
