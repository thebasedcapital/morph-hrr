"""Core HRR math and multi-backend primitive tests (numpy, torch, conditional mlx)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from morph_hrr import (
    HolographicContext,
    available_backends,
    bind,
    bundle,
    cosine_similarity,
    make_orthogonal_bank,
    make_unitary,
    normalize,
    resolve_backend,
    unbind,
    update_context,
)
from morph_hrr.backends import HAS_MLX, HAS_TORCH, from_numpy, fwht, to_numpy

BACKENDS = ["numpy"] + (["torch"] if HAS_TORCH else [])
DIM = 2048


def _close(actual: float, expected: float, tol: float) -> None:
    assert abs(float(actual) - float(expected)) <= tol, (
        f"{actual} !~= {expected} (tol {tol})"
    )


def test_available_and_resolve_backend():
    avail = available_backends()
    assert "numpy" in avail
    assert resolve_backend("numpy") == "numpy"
    if HAS_TORCH:
        assert "torch" in avail
        assert resolve_backend("torch") == "torch"
    if not HAS_MLX:
        with pytest.raises(ImportError):
            resolve_backend("mlx")
    else:
        assert "mlx" in avail
        assert resolve_backend("mlx") == "mlx"
    with pytest.raises(ValueError):
        resolve_backend("unknown_backend")


def test_mlx_backend_graceful_skip():
    if not HAS_MLX:
        pytest.skip("mlx is not installed on this machine")
    k = make_unitary(256, seed=1, backend="mlx")
    rec = unbind(bind(k, k), k)
    assert float(to_numpy(cosine_similarity(k, rec))) > 0.999


@pytest.mark.parametrize("backend", BACKENDS)
def test_make_unitary_properties(backend: str):
    for dim in (256, 513, 1024):
        key = make_unitary(dim, seed=10, backend=backend)
        key_np = to_numpy(key)
        mags = np.abs(np.fft.fft(key_np))
        _close(float(mags.min()), 1.0, 1e-4)
        _close(float(mags.max()), 1.0, 1e-4)
        _close(float(np.linalg.norm(key_np)), 1.0, 1e-5)

    # Determinism for identical seed
    a = to_numpy(make_unitary(DIM, seed=42, backend=backend))
    b = to_numpy(make_unitary(DIM, seed=42, backend=backend))
    assert np.allclose(a, b, atol=1e-6)

    with pytest.raises(ValueError):
        make_unitary(0, seed=0, backend=backend)


def test_make_unitary_zero_dc_bias_across_seeds():
    dc_signs = []
    for seed in range(200):
        vec = to_numpy(make_unitary(256, seed=seed, backend="numpy"))
        dc = float(np.sum(vec))
        dc_signs.append(1.0 if dc >= 0.0 else -1.0)
    mean_sign = abs(float(np.mean(dc_signs)))
    # Expected ~0 for unbiased coin flips; reject systematic +1 DC bias
    assert mean_sign < 0.25, f"Systematic DC bias detected: mean sign = {mean_sign}"


@pytest.mark.parametrize("backend", BACKENDS)
def test_make_orthogonal_bank_exact_and_welch(backend: str):
    # Power-of-2 dim, n <= dim
    bank_pow2 = to_numpy(make_orthogonal_bank(64, 128, seed=3, backend=backend))
    assert bank_pow2.shape == (64, 128)
    norms = np.linalg.norm(bank_pow2, axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-5)
    gram = bank_pow2 @ bank_pow2.T
    np.fill_diagonal(gram, 0.0)
    assert float(np.max(np.abs(gram))) < 1e-5

    # Non-power-of-2 dim, n <= dim
    bank_np2 = to_numpy(make_orthogonal_bank(40, 75, seed=5, backend=backend))
    assert bank_np2.shape == (40, 75)
    gram2 = bank_np2 @ bank_np2.T
    np.fill_diagonal(gram2, 0.0)
    assert float(np.max(np.abs(gram2))) < 1e-5

    # Overcomplete n > dim -> Welch-tight frame
    n, dim = 128, 64
    welch_bound = math.sqrt((n - dim) / (dim * (n - 1)))
    bank_over = to_numpy(make_orthogonal_bank(n, dim, seed=7, backend=backend))
    assert bank_over.shape == (n, dim)
    assert np.allclose(np.linalg.norm(bank_over, axis=-1), 1.0, atol=1e-5)
    gram_over = bank_over @ bank_over.T
    np.fill_diagonal(gram_over, 0.0)
    max_coh = float(np.max(np.abs(gram_over)))
    assert max_coh < 0.20, f"Overcomplete coherence {max_coh} too high (Welch={welch_bound:.4f})"


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dim", [512, 513, 1024, 1025])
def test_bind_unbind_even_odd_and_batch(backend: str, dim: int):
    rng = np.random.default_rng(100 + dim)
    key = make_unitary(dim, seed=11, backend=backend)

    # Single vector
    v_np = rng.normal(size=(dim,)).astype(np.float32)
    v_np /= np.linalg.norm(v_np)
    v = from_numpy(v_np, backend, dtype="float32")
    rec = unbind(bind(key, v), key)
    assert float(to_numpy(cosine_similarity(v, rec))) > 0.999

    # Batch support
    batch_np = rng.normal(size=(5, dim)).astype(np.float32)
    batch_np /= np.linalg.norm(batch_np, axis=-1, keepdims=True)
    batch = from_numpy(batch_np, backend, dtype="float32")
    rec_b = unbind(bind(key, batch), key)
    assert tuple(rec_b.shape) == (5, dim)
    sims = to_numpy(cosine_similarity(batch, rec_b))
    assert float(np.min(sims)) > 0.999


@pytest.mark.parametrize("backend", BACKENDS)
def test_bundle_weighted_unweighted_and_errors(backend: str):
    rng = np.random.default_rng(21)
    roles = [make_unitary(DIM, seed=13 + i, backend=backend) for i in range(3)]
    vals = []
    for _ in range(3):
        x = rng.normal(size=(DIM,)).astype(np.float32)
        x /= np.linalg.norm(x)
        vals.append(from_numpy(x, backend, dtype="float32"))

    memory = bundle(*(bind(r, v) for r, v in zip(roles, vals)))
    _close(float(np.linalg.norm(to_numpy(memory))), 1.0, 1e-4)
    rec1 = unbind(memory, roles[1])
    assert float(to_numpy(cosine_similarity(vals[1], rec1))) > 0.50
    assert abs(float(to_numpy(cosine_similarity(vals[0], rec1)))) < 0.10

    # Weighted bundle favors heavily weighted item
    w_mem = bundle(*(bind(r, v) for r, v in zip(roles, vals)), weights=[0.1, 1.0, 0.1])
    w_rec1 = unbind(w_mem, roles[1])
    w_rec0 = unbind(w_mem, roles[0])
    assert float(to_numpy(cosine_similarity(vals[1], w_rec1))) > 0.90
    assert float(to_numpy(cosine_similarity(vals[0], w_rec0))) < 0.25

    with pytest.raises(ValueError):
        bundle()
    with pytest.raises(ValueError):
        bundle(vals[0], vals[1], weights=[1.0])


@pytest.mark.parametrize("backend", BACKENDS)
def test_holographic_context_128_tokens_non_forgetting(backend: str):
    dim = 4096
    rng = np.random.default_rng(55)
    ctx = HolographicContext(dim=dim, decay=1.0, backend=backend)

    tokens = []
    keys = []
    for i in range(128):
        v = rng.normal(size=(dim,)).astype(np.float32)
        v /= np.linalg.norm(v)
        tokens.append(from_numpy(v, backend, dtype="float32"))
        keys.append(make_unitary(dim, seed=2_000 + i, backend=backend))
        ctx.add(tokens[-1], keys[-1])

    _close(float(np.linalg.norm(to_numpy(ctx.vector))), 1.0, 1e-4)
    assert ctx.count == 128

    rec0 = ctx.query(keys[0])
    rec127 = ctx.query(keys[127])
    sim0 = float(to_numpy(cosine_similarity(rec0, tokens[0])))
    sim127 = float(to_numpy(cosine_similarity(rec127, tokens[127])))

    # Compute distractor noise floor against non-matching tokens
    distractor_0 = max(
        abs(float(to_numpy(cosine_similarity(rec0, tokens[j])))) for j in range(1, 128)
    )
    distractor_127 = max(
        abs(float(to_numpy(cosine_similarity(rec127, tokens[j])))) for j in range(0, 127)
    )

    assert sim0 > distractor_0 + 0.02, f"Token 0 lost in noise: {sim0:.4f} <= {distractor_0:.4f}"
    assert sim127 > distractor_127 + 0.02, f"Token 127 lost in noise: {sim127:.4f} <= {distractor_127:.4f}"
    # Non-forgetting: token 0 and token 127 have comparable SNR
    assert abs(sim0 - sim127) < 0.06


@pytest.mark.parametrize("backend", BACKENDS)
def test_update_context_legacy_and_step(backend: str):
    rng = np.random.default_rng(77)
    ctx = from_numpy(np.zeros((DIM,), dtype=np.float32), backend, dtype="float32")
    for i in range(64):
        v = rng.normal(size=(DIM,)).astype(np.float32)
        v /= np.linalg.norm(v)
        tok = from_numpy(v, backend, dtype="float32")
        ctx = update_context(ctx, tok, make_unitary(DIM, seed=3_000 + i, backend=backend))
    ctx_np = to_numpy(ctx)
    _close(float(np.linalg.norm(ctx_np)), 1.0, 1e-4)
    assert bool(np.all(np.isfinite(ctx_np)))

    # With explicit step parameter (equal-SNR scaling)
    ctx_s = from_numpy(np.zeros((DIM,), dtype=np.float32), backend, dtype="float32")
    first_tok = normalize(from_numpy(rng.normal(size=(DIM,)).astype(np.float32), backend))
    first_key = make_unitary(DIM, seed=4_000, backend=backend)
    ctx_s = update_context(ctx_s, first_tok, first_key, step=0)
    for i in range(1, 32):
        tok = normalize(from_numpy(rng.normal(size=(DIM,)).astype(np.float32), backend))
        ctx_s = update_context(ctx_s, tok, make_unitary(DIM, seed=4_000 + i, backend=backend), step=i)
    rec_first = unbind(ctx_s, first_key)
    assert float(to_numpy(cosine_similarity(rec_first, first_tok))) > 0.12


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dim", [64, 100, 256, 300, 777])
def test_fwht_self_inverse_and_orthogonal(backend: str, dim: int):
    rng = np.random.default_rng(dim)
    a_np = rng.normal(size=(4, dim)).astype(np.float32)
    b_np = rng.normal(size=(4, dim)).astype(np.float32)
    a = from_numpy(a_np, backend, dtype="float32")
    b = from_numpy(b_np, backend, dtype="float32")

    ha = fwht(a, normalize=True)
    hb = fwht(b, normalize=True)
    hha = fwht(ha, normalize=True)

    assert np.allclose(to_numpy(hha), a_np, atol=1e-5)

    # Inner-product / norm preservation
    dot_before = np.sum(a_np * b_np, axis=-1)
    dot_after = np.sum(to_numpy(ha) * to_numpy(hb), axis=-1)
    assert np.allclose(dot_before, dot_after, atol=1e-4)

    norm_before = np.linalg.norm(a_np, axis=-1)
    norm_after = np.linalg.norm(to_numpy(ha), axis=-1)
    assert np.allclose(norm_before, norm_after, atol=1e-4)
