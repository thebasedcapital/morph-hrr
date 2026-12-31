"""Hierarchical Holographic KV-Cache and Fixed-Width Long-Context Memory (HDRAM).

Inspired by Hypertokens/HDRAM, Orthogonal Subspace Carving (OSC, arXiv:2606.11391),
and per-slot HRR capacity bounds (arXiv:2606.09725):

- ``capacity_budget(dim, target_snr, vocab_size)``: Closed-form information-
  theoretic capacity planner returning safe items/bank, optimal bank count,
  and analytical retrieval accuracy.
- ``HDRAMMemory(dim, num_banks, mode, seed)``: Multi-bank hashed holographic
  memory with unnormalized linear accumulators (zero exponential forgetting) and
  strictly unitary keys (rfft/irfft HRR or SU(2) GHRR).
- ``HolographicKVCache(d_key, d_value, hrr_dim, window_size, num_banks, seed)``:
  Hybrid O(1)-memory KV-cache for long-context Transformers (NumPy & PyTorch)
  combining an exact sliding local window with evicted HDRAM long-range memory.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .backends import (
    _ensure_backend,
    from_numpy,
    infer_backend,
    l2_normalize,
    resolve_backend,
    rfft_bind,
    rfft_unbind,
    to_numpy,
    zeros,
)
from .ghrr import ghrr_bind, ghrr_unbind
from .resonator import KroneckerCodebook


def _normal_cdf(x: np.ndarray | float) -> np.ndarray | float:
    """Standard normal CDF using vectorized erf / math.erf."""
    if isinstance(x, np.ndarray):
        # Fast accurate Abramowitz & Stegun / scipy-free vectorized erf via math.erf or scipy if present.
        try:
            from scipy.special import erf as _scipy_erf  # type: ignore

            return 0.5 * (1.0 + _scipy_erf(x / math.sqrt(2.0)))
        except ImportError:
            v_erf = np.vectorize(math.erf, otypes=[np.float64])
            return 0.5 * (1.0 + v_erf(x / math.sqrt(2.0)))
    return 0.5 * (1.0 + math.erf(float(x) / math.sqrt(2.0)))


def capacity_budget(
    dim: int,
    target_snr: float = 4.0,
    vocab_size: int = 256,
    target_context_len: int = 1024,
) -> dict[str, Any]:
    """Closed-form HRR / OSC capacity budget for multi-bank holographic memory.

    Based on per-slot HRR crosstalk variance ``sigma^2 = (N_bank - 1) / D``
    (Plate 1995; arXiv:2606.09725) and orthogonal bank partitioning (OSC,
    arXiv:2606.11391).

    Args:
        dim: Holographic vector dimension ``D``.
        target_snr: Minimum desired amplitude signal-to-noise ratio per bank.
        vocab_size: Number of candidate symbols/values for cleanup classification.
        target_context_len: Target total sequence length / item count.

    Returns:
        Dictionary containing ``max_items_per_bank``, ``optimal_num_banks``,
        ``predicted_accuracy``, ``expected_cosine``, and bank counts at 4k/16k.
    """
    if dim <= 0:
        raise ValueError(f"dim must be positive, got {dim}")
    if target_snr <= 0.0:
        raise ValueError(f"target_snr must be positive, got {target_snr}")
    if vocab_size < 2:
        raise ValueError(f"vocab_size must be >= 2, got {vocab_size}")
    if target_context_len < 1:
        raise ValueError(f"target_context_len must be >= 1, got {target_context_len}")

    max_items_per_bank = max(1, int(math.floor(1.0 + float(dim) / (float(target_snr) ** 2))))
    optimal_num_banks = max(1, int(math.ceil(float(target_context_len) / float(max_items_per_bank))))
    noise_var = max(0.0, float(max_items_per_bank - 1)) / float(dim)
    actual_snr = 1.0 / math.sqrt(max(noise_var, 1e-12))
    expected_cosine = 1.0 / math.sqrt(1.0 + noise_var)

    # Exact conditioned Gaussian order-statistic integral:
    # P(correct) = E_{Z ~ N(0,1)}[ Phi(Z * sigma_t / sigma_w + 1 / sigma_w)^(V - 1) ]
    # Using 32-point Gauss-Hermite quadrature on N(0, 1).
    sigma_t = math.sqrt(max(noise_var, 1e-12))
    sigma_w = math.sqrt(float(max_items_per_bank) / float(dim))
    nodes, weights = np.polynomial.hermite.hermgauss(32)
    z = nodes * math.sqrt(2.0)
    arg = (z * sigma_t + 1.0) / max(sigma_w, 1e-12)
    cdfs = np.clip(_normal_cdf(arg), 0.0, 1.0)
    predicted_accuracy = float(np.sum(weights * (cdfs ** (vocab_size - 1))) / math.sqrt(math.pi))

    return {
        "dim": int(dim),
        "target_snr": float(target_snr),
        "vocab_size": int(vocab_size),
        "target_context_len": int(target_context_len),
        "max_items_per_bank": int(max_items_per_bank),
        "optimal_num_banks": int(optimal_num_banks),
        "total_safe_capacity": int(max_items_per_bank * optimal_num_banks),
        "actual_snr": float(actual_snr),
        "expected_cosine": float(expected_cosine),
        "predicted_accuracy": float(predicted_accuracy),
        "banks_for_4096": max(1, int(math.ceil(4096.0 / float(max_items_per_bank)))),
        "banks_for_16384": max(1, int(math.ceil(16384.0 / float(max_items_per_bank)))),
    }


def _unitarize_keys_numpy(keys: np.ndarray, mode: str, eps: float = 1e-8) -> np.ndarray:
    """Project arbitrary keys onto strictly unitary keys (flat Fourier spectrum or SU(2) blocks)."""
    kf = np.asarray(keys, dtype=np.float32)
    if mode == "ghrr":
        dim = kf.shape[-1]
        blocks = dim // 4
        q = kf.reshape(*kf.shape[:-1], blocks, 4)
        norms = np.linalg.norm(q, axis=-1, keepdims=True)
        q_unit = q / np.maximum(norms, eps)
        # Scale each block by 1/sqrt(blocks) so overall vector is unit-norm while
        # each quaternion block has unit inverse scaled cleanly, or keep unit SU(2).
        # Note: ghrr_unbind divides by ||q||^2 blockwise, so unit quaternions give exact inverse!
        return q_unit.reshape(*kf.shape[:-1], dim).astype(np.float32)

    # mode == "hrr": spectral phase projection (|rfft(k)| == 1)
    dim = kf.shape[-1]
    spec = np.fft.rfft(kf.astype(np.float64), axis=-1)
    mag = np.abs(spec)
    unit_spec = np.where(mag > eps, spec / np.maximum(mag, eps), 1.0 + 0.0j)
    unit_spec[..., 0] = np.where(unit_spec[..., 0].real >= 0.0, 1.0 + 0.0j, -1.0 + 0.0j)
    if dim % 2 == 0:
        unit_spec[..., -1] = np.where(unit_spec[..., -1].real >= 0.0, 1.0 + 0.0j, -1.0 + 0.0j)
    out = np.fft.irfft(unit_spec, n=dim, axis=-1)
    # In R^D, if |FFT(k)| == 1, ||ifft(spec)||_2 == 1/sqrt(D) or sqrt(D) depending on norm;
    # numpy irfft includes 1/D, so ||irfft(unit_spec)||_2 == 1/sqrt(D); scale by sqrt(D)
    # Wait: rfft_bind computes irfft(rfft(a)*rfft(b)). If |rfft(k)| == 1 everywhere,
    # then rfft_unbind(rfft_bind(k, v), k) == irfft(rfft(v) * |rfft(k)|^2) == v EXACTLY!
    return out.astype(np.float32)


def _unitarize_keys_torch(keys: Any, mode: str, eps: float = 1e-8) -> Any:
    import torch

    kf = keys.to(torch.float32)
    if mode == "ghrr":
        dim = kf.shape[-1]
        blocks = dim // 4
        q = kf.reshape(*kf.shape[:-1], blocks, 4)
        norms = torch.linalg.norm(q, dim=-1, keepdim=True).clamp(min=eps)
        return (q / norms).reshape(*kf.shape[:-1], dim)

    dim = kf.shape[-1]
    spec = torch.fft.rfft(kf, dim=-1)
    mag = torch.abs(spec)
    unit_spec = torch.where(
        mag > eps,
        spec / mag.clamp(min=eps),
        torch.ones_like(spec),
    )
    dc = torch.where(unit_spec[..., :1].real >= 0.0, 1.0, -1.0).to(unit_spec.dtype)
    if dim % 2 == 0:
        nyq = torch.where(unit_spec[..., -1:].real >= 0.0, 1.0, -1.0).to(unit_spec.dtype)
        unit_spec = torch.cat((dc, unit_spec[..., 1:-1], nyq), dim=-1)
    else:
        unit_spec = torch.cat((dc, unit_spec[..., 1:]), dim=-1)
    return torch.fft.irfft(unit_spec, n=dim, dim=-1)


class HDRAMMemory:
    """Multi-bank Hashed Holographic Memory with unnormalized linear accumulators.

    Routes each key deterministically to one of ``num_banks`` orthogonal memory
    banks via locality-sensitive projections, cutting per-bank crosstalk variance
    by ``num_banks`` while maintaining zero exponential forgetting and exact
    unitary unbinding.
    """

    def __init__(
        self,
        dim: int = 2048,
        num_banks: int = 8,
        mode: str = "hrr",
        seed: int = 0,
        backend: str = "auto",
    ) -> None:
        if int(dim) <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        if int(num_banks) < 1:
            raise ValueError(f"num_banks must be >= 1, got {num_banks}")
        if mode not in ("hrr", "ghrr"):
            raise ValueError(f"mode must be 'hrr' or 'ghrr', got {mode!r}")
        if mode == "ghrr" and int(dim) % 4 != 0:
            raise ValueError(f"GHRR mode requires dim divisible by 4, got {dim}")

        self.dim = int(dim)
        self.num_banks = int(num_banks)
        self.mode = mode
        self.seed = int(seed)
        self.backend = resolve_backend(backend)

        self.banks = zeros((self.num_banks, self.dim), backend=self.backend, dtype="float32")
        self.count = 0
        self.bank_counts = np.zeros((self.num_banks,), dtype=np.int64)

        # Deterministic orthogonal routing probes for LSH bank selection.
        rng = np.random.default_rng(self.seed + 997)
        raw_r = rng.normal(size=(self.dim, self.num_banks)).astype(np.float64)
        if self.num_banks <= self.dim:
            q_r, _ = np.linalg.qr(raw_r, mode="reduced")
            routers_np = q_r.T.astype(np.float32)
        else:
            norms = np.linalg.norm(raw_r, axis=0, keepdims=True)
            routers_np = (raw_r / np.maximum(norms, 1e-8)).T.astype(np.float32)
        self._routers_np = routers_np
        self._routers_torch: Any | None = None

    def _get_routers(self, backend: str, device: Any = None) -> Any:
        if backend == "numpy":
            return self._routers_np
        import torch

        if self._routers_torch is None or (device is not None and self._routers_torch.device != device):
            t = torch.from_numpy(self._routers_np)
            if device is not None:
                t = t.to(device)
            self._routers_torch = t
        return self._routers_torch

    def _ensure_banks_backend(self, backend: str, device: Any = None) -> None:
        cur = infer_backend(self.banks)
        if cur != backend:
            self.banks = from_numpy(to_numpy(self.banks), backend, dtype="float32")
        if backend == "torch" and device is not None and self.banks.device != device:
            self.banks = self.banks.to(device)

    def _route(self, keys: Any) -> Any:
        if self.num_banks == 1:
            backend = infer_backend(keys)
            if backend == "torch":
                import torch

                return torch.zeros(keys.shape[:-1], dtype=torch.long, device=keys.device)
            return np.zeros(keys.shape[:-1], dtype=np.int64)

        backend = infer_backend(keys)
        if backend == "torch":
            import torch

            routers = self._get_routers("torch", keys.device)
            scores = keys.to(torch.float32) @ routers.T
            return torch.argmax(scores, dim=-1)
        scores = np.asarray(keys, dtype=np.float32) @ self._routers_np.T
        return np.argmax(scores, axis=-1)

    def _unitarize(self, keys: Any) -> Any:
        backend = infer_backend(keys)
        if backend == "torch":
            return _unitarize_keys_torch(keys, self.mode)
        return _unitarize_keys_numpy(np.asarray(keys, dtype=np.float32), self.mode)

    def _bind(self, value: Any, u_key: Any) -> Any:
        if self.mode == "ghrr":
            # ghrr_unbind is right-unbinding (bound * key^{-1}), so bind value * key.
            return ghrr_bind(value, u_key)
        return rfft_bind(u_key, value)

    def _unbind(self, bound: Any, key: Any) -> Any:
        if self.mode == "ghrr":
            return ghrr_unbind(bound, key)
        return rfft_unbind(bound, key)

    def clear(self) -> None:
        """Reset all holographic banks and counters to zero."""
        backend = infer_backend(self.banks)
        if backend == "torch":
            self.banks.zero_()
        else:
            self.banks.fill(0.0)
        self.count = 0
        self.bank_counts.fill(0)

    def write(self, key: Any, value: Any) -> int:
        """Write a single ``(key, value)`` pair into its routed holographic bank."""
        backend = infer_backend(key)
        device = key.device if backend == "torch" else None
        self._ensure_banks_backend(backend, device)

        kf = _ensure_backend(key, backend, "float32")
        vf = _ensure_backend(value, backend, "float32")
        b_idx = int(to_numpy(self._route(kf)))
        u_key = self._unitarize(kf)
        bound = self._bind(vf, u_key)
        self.banks[b_idx] = self.banks[b_idx] + bound
        self.count += 1
        self.bank_counts[b_idx] += 1
        return b_idx

    def write_batch(self, keys: Any, values: Any) -> np.ndarray:
        """Write a batch of ``(N, dim)`` key-value pairs into routed banks."""
        backend = infer_backend(keys)
        device = keys.device if backend == "torch" else None
        self._ensure_banks_backend(backend, device)

        kf = _ensure_backend(keys, backend, "float32")
        vf = _ensure_backend(values, backend, "float32")
        if kf.shape[0] == 0:
            return np.empty((0,), dtype=np.int64)

        bank_ids = self._route(kf)
        u_keys = self._unitarize(kf)
        bound = self._bind(vf, u_keys)

        if backend == "torch":
            self.banks.index_add_(0, bank_ids, bound)
            bids_np = to_numpy(bank_ids).astype(np.int64)
        else:
            np.add.at(self.banks, bank_ids, bound)
            bids_np = np.asarray(bank_ids, dtype=np.int64)

        n = int(kf.shape[0])
        self.count += n
        np.add.at(self.bank_counts, bids_np, 1)
        return bids_np

    def _apply_cleanup(self, vecs: Any, cleanup_codebook: Any) -> Any:
        backend = infer_backend(vecs)
        if isinstance(cleanup_codebook, KroneckerCodebook):
            idx, _ = cleanup_codebook.cleanup(vecs, top_k=1)
            idx_np = to_numpy(idx).reshape(-1)
            if idx.ndim == 1:
                out_np = cleanup_codebook.vector(int(idx_np[0]))
            else:
                out_np = np.stack([cleanup_codebook.vector(int(i)) for i in idx_np], axis=0)
            return from_numpy(out_np, backend, dtype="float32")

        cb = _ensure_backend(cleanup_codebook, backend, "float32")
        cb_norm = l2_normalize(cb)
        v_norm = l2_normalize(vecs)
        if backend == "torch":
            import torch

            scores = v_norm @ cb_norm.T
            best = torch.argmax(scores, dim=-1)
            return cb[best]
        scores = v_norm @ cb_norm.T
        best = np.argmax(scores, axis=-1)
        return cb[best]

    def read(
        self,
        key: Any,
        cleanup_codebook: Any | None = None,
        normalize_output: bool = True,
    ) -> Any:
        """Read the value associated with ``key`` from its routed bank."""
        backend = infer_backend(key)
        device = key.device if backend == "torch" else None
        self._ensure_banks_backend(backend, device)

        kf = _ensure_backend(key, backend, "float32")
        b_idx = int(to_numpy(self._route(kf)))
        u_key = self._unitarize(kf)
        raw = self._unbind(self.banks[b_idx], u_key)
        if cleanup_codebook is not None:
            return self._apply_cleanup(raw, cleanup_codebook)
        if normalize_output:
            return l2_normalize(raw)
        return raw

    def read_batch(
        self,
        keys: Any,
        cleanup_codebook: Any | None = None,
        normalize_output: bool = True,
    ) -> Any:
        """Vectorized batch read for ``(N, dim)`` keys."""
        backend = infer_backend(keys)
        device = keys.device if backend == "torch" else None
        self._ensure_banks_backend(backend, device)

        kf = _ensure_backend(keys, backend, "float32")
        if kf.shape[0] == 0:
            return kf
        bank_ids = self._route(kf)
        u_keys = self._unitarize(kf)
        gathered = self.banks[bank_ids]
        raw = self._unbind(gathered, u_keys)
        if cleanup_codebook is not None:
            return self._apply_cleanup(raw, cleanup_codebook)
        if normalize_output:
            return l2_normalize(raw)
        return raw

    def memory_bytes(self) -> int:
        """Return exact byte footprint of the holographic bank accumulators."""
        return int(self.num_banks * self.dim * 4)

    def compression_ratio(self, n_items: int, d_value: int, d_key: int = 0) -> float:
        """Compute memory compression ratio vs storing ``n_items`` raw float32 vectors."""
        full_bytes = int(n_items) * int(d_value + d_key) * 4
        return float(full_bytes) / float(max(1, self.memory_bytes()))


def _orthonormal_projection(hrr_dim: int, d_in: int, seed: int) -> np.ndarray:
    """Create a (hrr_dim, d_in) projection with orthonormal columns when d_in <= hrr_dim."""
    rng = np.random.default_rng(seed)
    if d_in <= hrr_dim:
        raw = rng.normal(size=(hrr_dim, d_in)).astype(np.float64)
        q, r = np.linalg.qr(raw, mode="reduced")
        signs = np.where(np.diag(r) >= 0.0, 1.0, -1.0)
        return (q * signs).astype(np.float32)
    raw = rng.normal(size=(hrr_dim, d_in)).astype(np.float64) / math.sqrt(float(hrr_dim))
    return raw.astype(np.float32)


class HolographicKVCache:
    """Hybrid O(1)-memory KV-cache combining exact local window + HDRAM banks.

    Keeps the most recent ``window_size`` ``(k, v)`` pairs in an exact sliding
    buffer for zero-degradation local attention, and automatically evicts older
    pairs into fixed-width ``HDRAMMemory`` banks for O(1) long-range recall.
    Supports both NumPy arrays and PyTorch tensors.
    """

    def __init__(
        self,
        d_key: int,
        d_value: int,
        hrr_dim: int = 2048,
        window_size: int = 64,
        num_banks: int = 8,
        seed: int = 0,
        mode: str = "hrr",
        backend: str = "auto",
    ) -> None:
        if d_key <= 0 or d_value <= 0:
            raise ValueError(f"d_key and d_value must be positive, got {d_key}, {d_value}")
        if window_size < 0:
            raise ValueError(f"window_size must be >= 0, got {window_size}")

        self.d_key = int(d_key)
        self.d_value = int(d_value)
        self.hrr_dim = int(hrr_dim)
        self.window_size = int(window_size)
        self.num_banks = int(num_banks)
        self.seed = int(seed)
        self.backend = resolve_backend(backend)

        self.hdram = HDRAMMemory(
            dim=self.hrr_dim,
            num_banks=self.num_banks,
            mode=mode,
            seed=self.seed,
            backend=self.backend,
        )

        # Fixed isometric projections R^{d} -> R^{hrr_dim} (P_K^T P_K = I, P_V^T P_V = I).
        self._pk_np = _orthonormal_projection(self.hrr_dim, self.d_key, self.seed + 11)
        self._pv_np = _orthonormal_projection(self.hrr_dim, self.d_value, self.seed + 23)
        self._pk_torch: Any | None = None
        self._pv_torch: Any | None = None

        self._win_k: Any | None = None
        self._win_v: Any | None = None
        self.total_tokens = 0
        self.evicted_tokens = 0

    def _get_projs(self, backend: str, device: Any = None) -> tuple[Any, Any]:
        if backend == "numpy":
            return self._pk_np, self._pv_np
        import torch

        if self._pk_torch is None or (device is not None and self._pk_torch.device != device):
            pk = torch.from_numpy(self._pk_np)
            pv = torch.from_numpy(self._pv_np)
            if device is not None:
                pk = pk.to(device)
                pv = pv.to(device)
            self._pk_torch = pk
            self._pv_torch = pv
        return self._pk_torch, self._pv_torch

    def _project_k(self, k: Any) -> Any:
        backend = infer_backend(k)
        device = k.device if backend == "torch" else None
        pk, _ = self._get_projs(backend, device)
        return _ensure_backend(k, backend, "float32") @ pk.T

    def _project_v(self, v: Any) -> Any:
        backend = infer_backend(v)
        device = v.device if backend == "torch" else None
        _, pv = self._get_projs(backend, device)
        return _ensure_backend(v, backend, "float32") @ pv.T

    def _unproject_v(self, v_hrr: Any) -> Any:
        backend = infer_backend(v_hrr)
        device = v_hrr.device if backend == "torch" else None
        _, pv = self._get_projs(backend, device)
        return _ensure_backend(v_hrr, backend, "float32") @ pv

    def clear(self) -> None:
        """Reset sliding window and HDRAM banks."""
        self.hdram.clear()
        self._win_k = None
        self._win_v = None
        self.total_tokens = 0
        self.evicted_tokens = 0

    def write(self, key: Any, value: Any) -> None:
        """Append one ``(d_key,)`` or a batch ``(N, d_key)`` of KV pairs, evicting overflow to HDRAM."""
        backend = infer_backend(key)
        kf = _ensure_backend(key, backend, "float32")
        vf = _ensure_backend(value, backend, "float32")
        single = kf.ndim == 1
        if single:
            kf = kf[None, :]
            vf = vf[None, :]

        n_new = int(kf.shape[0])
        self.total_tokens += n_new

        if self.window_size == 0:
            k_hrr = self._project_k(kf)
            v_hrr = self._project_v(vf)
            self.hdram.write_batch(k_hrr, v_hrr)
            self.evicted_tokens += n_new
            return

        if self._win_k is None:
            self._win_k = kf
            self._win_v = vf
        else:
            if backend == "torch":
                import torch

                wk = _ensure_backend(self._win_k, "torch", "float32").to(kf.device)
                wv = _ensure_backend(self._win_v, "torch", "float32").to(vf.device)
                self._win_k = torch.cat((wk, kf), dim=0)
                self._win_v = torch.cat((wv, vf), dim=0)
            else:
                wk = to_numpy(self._win_k).astype(np.float32)
                wv = to_numpy(self._win_v).astype(np.float32)
                self._win_k = np.concatenate((wk, kf), axis=0)
                self._win_v = np.concatenate((wv, vf), axis=0)

        cur_len = int(self._win_k.shape[0])
        if cur_len > self.window_size:
            overflow = cur_len - self.window_size
            evict_k = self._win_k[:overflow]
            evict_v = self._win_v[:overflow]
            self._win_k = self._win_k[overflow:]
            self._win_v = self._win_v[overflow:]

            k_hrr = self._project_k(evict_k)
            v_hrr = self._project_v(evict_v)
            self.hdram.write_batch(k_hrr, v_hrr)
            self.evicted_tokens += overflow

    def append(self, key: Any, value: Any) -> None:
        """Alias for ``write(key, value)``."""
        self.write(key, value)

    def update(self, keys: Any, values: Any) -> None:
        """Alias for ``write(keys, values)``."""
        self.write(keys, values)

    def _local_attention(
        self,
        q2d: Any,
        backend: str,
        temperature: float | None = None,
    ) -> tuple[Any, Any]:
        """Compute exact softmax attention over sliding window and max cosine similarity."""
        if backend == "torch":
            import torch

            wk = _ensure_backend(self._win_k, "torch", "float32").to(q2d.device)
            wv = _ensure_backend(self._win_v, "torch", "float32").to(q2d.device)
            qn = l2_normalize(q2d)
            kn = l2_normalize(wk)
            cos_sim = qn @ kn.T
            if temperature is None:
                # Cosine * sqrt(d_key) matches standard QK^T/sqrt(d_key) when ||q||,||k||~sqrt(d_key)
                # while keeping sharp attention when inputs are L2-normalized.
                logits = cos_sim * math.sqrt(float(self.d_key))
            else:
                logits = (q2d @ wk.T) / float(temperature)
            weights = torch.softmax(logits, dim=-1)
            out_local = weights @ wv
            max_cos = torch.max(cos_sim, dim=-1).values
            return out_local, max_cos

        wk = to_numpy(self._win_k).astype(np.float32)
        wv = to_numpy(self._win_v).astype(np.float32)
        qn = l2_normalize(q2d)
        kn = l2_normalize(wk)
        cos_sim = qn @ kn.T
        if temperature is None:
            logits = cos_sim * math.sqrt(float(self.d_key))
        else:
            logits = (q2d @ wk.T) / float(temperature)
        logits_shift = logits - np.max(logits, axis=-1, keepdims=True)
        exp_l = np.exp(logits_shift)
        weights = exp_l / np.sum(exp_l, axis=-1, keepdims=True)
        out_local = weights @ wv
        max_cos = np.max(cos_sim, axis=-1)
        return out_local, max_cos

    def retrieve(
        self,
        query: Any,
        local_threshold: float = 0.75,
        normalize_output: bool = False,
    ) -> Any:
        """Associative KV retrieval checking exact local window first, then HDRAM."""
        backend = infer_backend(query)
        qf = _ensure_backend(query, backend, "float32")
        single = qf.ndim == 1
        q2d = qf[None, :] if single else qf.reshape(-1, self.d_key)

        has_window = self._win_k is not None and int(self._win_k.shape[0]) > 0
        has_hdram = self.hdram.count > 0

        if not has_window and not has_hdram:
            out = zeros((q2d.shape[0], self.d_value), backend=backend, dtype="float32")
            return out[0] if single else out.reshape(*qf.shape[:-1], self.d_value)

        if has_window and not has_hdram:
            out_local, _ = self._local_attention(q2d, backend, temperature=0.02)
            if normalize_output:
                out_local = l2_normalize(out_local)
            return out_local[0] if single else out_local.reshape(*qf.shape[:-1], self.d_value)

        # Read from HDRAM for all queries (vectorized).
        q_hrr = self._project_k(q2d)
        v_hrr_hat = self.hdram.read_batch(q_hrr, normalize_output=False)
        out_hdram = self._unproject_v(v_hrr_hat)

        if not has_window:
            if normalize_output:
                out_hdram = l2_normalize(out_hdram)
            return out_hdram[0] if single else out_hdram.reshape(*qf.shape[:-1], self.d_value)

        out_local, max_cos = self._local_attention(q2d, backend, temperature=0.02)
        # Use exact local window match when query strongly matches a recent key.
        if backend == "torch":
            import torch

            use_local = (max_cos >= local_threshold).unsqueeze(-1)
            out = torch.where(use_local, out_local, out_hdram)
        else:
            use_local = (max_cos >= local_threshold)[:, None]
            out = np.where(use_local, out_local, out_hdram)

        if normalize_output:
            out = l2_normalize(out)
        return out[0] if single else out.reshape(*qf.shape[:-1], self.d_value)

    def attend(
        self,
        query: Any,
        temperature: float | None = None,
        gate_sharpness: float = 12.0,
        gate_threshold: float = 0.5,
    ) -> Any:
        """Hybrid Transformer attention combining exact local window + HDRAM memory.

        Uses exact scaled dot-product attention on the local window and smoothly
        gates with holographic long-range retrieval based on local key alignment.
        """
        backend = infer_backend(query)
        qf = _ensure_backend(query, backend, "float32")
        single = qf.ndim == 1
        q2d = qf[None, :] if single else qf.reshape(-1, self.d_key)
        has_window = self._win_k is not None and int(self._win_k.shape[0]) > 0
        has_hdram = self.hdram.count > 0

        if not has_window and not has_hdram:
            out = zeros((q2d.shape[0], self.d_value), backend=backend, dtype="float32")
            return out[0] if single else out.reshape(*qf.shape[:-1], self.d_value)

        if has_window and not has_hdram:
            out_local, _ = self._local_attention(q2d, backend, temperature=temperature)
            return out_local[0] if single else out_local.reshape(*qf.shape[:-1], self.d_value)

        q_hrr = self._project_k(q2d)
        v_hrr_hat = self.hdram.read_batch(q_hrr, normalize_output=False)
        out_hdram = self._unproject_v(v_hrr_hat)

        if not has_window:
            return out_hdram[0] if single else out_hdram.reshape(*qf.shape[:-1], self.d_value)

        out_local, max_cos = self._local_attention(q2d, backend, temperature=temperature)
        if backend == "torch":
            import torch

            gate_local = torch.sigmoid((max_cos - gate_threshold) * gate_sharpness).unsqueeze(-1)
        else:
            x = np.clip((max_cos - gate_threshold) * gate_sharpness, -30.0, 30.0)
            gate_local = (1.0 / (1.0 + np.exp(-x)))[:, None].astype(np.float32)

        out = gate_local * out_local + (1.0 - gate_local) * out_hdram
        return out[0] if single else out.reshape(*qf.shape[:-1], self.d_value)

    def memory_bytes(self) -> int:
        """Dynamic O(1) KV-cache footprint (exact sliding window + HDRAM banks)."""
        win_len = 0 if self._win_k is None else int(self._win_k.shape[0])
        win_bytes = win_len * (self.d_key + self.d_value) * 4
        return win_bytes + self.hdram.memory_bytes()

    def compression_ratio(self, n_tokens: int | None = None) -> float:
        """Compression ratio vs full KV cache of ``n_tokens`` (default: ``total_tokens``)."""
        n = self.total_tokens if n_tokens is None else int(n_tokens)
        full_bytes = n * (self.d_key + self.d_value) * 4
        return float(full_bytes) / float(max(1, self.memory_bytes()))
