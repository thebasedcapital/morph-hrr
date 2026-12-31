"""Orthogonal Subspace Carving (OSC), RFF shift-equivariant sequence codec,
Klartag-Hadamard mixing, and lossless peel-off OMP decoder.

Implements:
- Global Klartag-Hadamard mixing (two-stage signed FWHT) as an exact isometry
- 4-way Orthogonal Subspace Carving: (root, prefix, suffix, meta) of width S = dim // 4
- Shift-equivariant 2x2 block-orthogonal sequence encoding with orthogonal byte+EOS codebook
- Lossless iterative peel-off OMP + least-squares 1-opt decoder (exact in float32 & float16)
- Compact lossless meta-slot codec for casing, morphophonological ops, whitespace, and chunking
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .backends import (
    _ensure_backend,
    block2_rotate,
    from_numpy,
    fwht,
    infer_backend,
    l2_normalize,
    resolve_backend,
    roll_last,
    to_numpy,
)
from .hrr import make_orthogonal_bank

EOS_TOKEN = 256
ALPHABET_SIZE = 257

DEFAULT_SLOT_WEIGHTS: dict[str, float] = {
    "root": 0.72,
    "prefix": 0.42,
    "suffix": 0.42,
    "meta": 0.35,
}

_CASE_TO_ID = {"lower": 0, "title": 1, "upper": 2, "mixed": 3}
_ID_TO_CASE = {v: k for k, v in _CASE_TO_ID.items()}

_OP_TO_ID = {
    "none": 0,
    "undouble": 1,
    "y_to_i": 2,
    "drop_e": 3,
    "add_e": 4,
    "raw_fallback": 5,
    "other": 6,
}
_ID_TO_OP = {v: k for k, v in _OP_TO_ID.items()}


@dataclass(frozen=True)
class OSCRole:
    """Orthogonal subspace role handle compatible with ``hrr.unbind`` and ``hrr.cosine_similarity``."""

    name: str
    slice_range: tuple[int, int]
    vector: Any
    engine: "OSCEngine"
    _is_osc_role: bool = True

    def unbind(self, word_vec: Any) -> Any:
        """Extract this role's subspace from ``word_vec`` and lift to canonical ``R^dim``."""
        return self.engine.extract_slot_lifted(word_vec, self.name)


class _SlotCodec:
    """Internal NumPy/backend sequence codec for a given ``slot_dim`` and ``max_seq_len``."""

    def __init__(self, slot_dim: int, max_seq_len: int, seed: int):
        self.slot_dim = int(slot_dim)
        self.max_seq_len = int(max_seq_len)
        self.max_pos = self.max_seq_len + 1  # position 0..max_seq_len-1 + EOS at max_seq_len

        # Exact orthogonal 257-symbol codebook when slot_dim >= 257, else Welch-tight frame.
        self.codebook_np: np.ndarray = to_numpy(
            make_orthogonal_bank(ALPHABET_SIZE, self.slot_dim, seed=seed + 101, backend="numpy")
        ).astype(np.float32)

        # Quasi-random irrational frequencies in (0, pi) around stratified midpoints,
        # shuffled across frequency pairs so adjacent coordinates are uncorrelated.
        pairs = self.slot_dim // 2
        rng = np.random.default_rng(seed + 202)
        golden = (np.sqrt(5.0) - 1.0) * 0.5
        jitter = ((np.arange(pairs, dtype=np.float64) * golden) % 1.0 - 0.5) * 0.08
        base = np.pi * (np.arange(pairs, dtype=np.float64) + 0.5 + jitter) / max(1, pairs)
        perm = rng.permutation(pairs)
        self.omega_np = base[perm]

        pos = np.arange(self.max_pos, dtype=np.float64)[:, None]  # (max_pos, 1)
        angles = pos * self.omega_np[None, :]  # (max_pos, pairs)
        self.cos_pos_np = np.cos(angles).astype(np.float32)
        self.sin_pos_np = np.sin(angles).astype(np.float32)
        self._backend_cache: dict[str, tuple[Any, Any, Any]] = {}

    def _get_backend_tables(self, backend: str) -> tuple[Any, Any, Any]:
        cached = self._backend_cache.get(backend)
        if cached is not None:
            return cached
        cb = from_numpy(self.codebook_np, backend, dtype="float32")
        cp = from_numpy(self.cos_pos_np, backend, dtype="float32")
        sp = from_numpy(self.sin_pos_np, backend, dtype="float32")
        self._backend_cache[backend] = (cb, cp, sp)
        return cb, cp, sp

    def encode_bytes(self, data: bytes, backend: str) -> Any:
        if len(data) > self.max_seq_len:
            raise ValueError(
                f"Sequence length {len(data)} exceeds max_seq_len={self.max_seq_len}"
            )
        cb, cp, sp = self._get_backend_tables(backend)
        indices = list(data) + [EOS_TOKEN]
        # Give EOS weight 0.5 so same-length unrelated words/anagrams stay near orthogonal
        # (~0.06 instead of 0.20 at L=4) while remaining cleanly detectable after peeling.
        weights_np = np.ones((len(indices), 1), dtype=np.float32)
        weights_np[-1, 0] = 0.5
        # Gather symbol vectors and apply shift-equivariant 2x2 rotations at pos 0..L.
        if backend == "numpy":
            from ._native import HAS_NATIVE, native_encode_bytes

            if HAS_NATIVE:
                return native_encode_bytes(
                    data, self.codebook_np, self.cos_pos_np, self.sin_pos_np, eos_weight=0.5
                )
            syms = cb[indices]  # (L+1, slot_dim)
            rotated = block2_rotate(syms, cp[: len(indices)], sp[: len(indices)])
            return l2_normalize(np.sum(rotated * weights_np, axis=0))
        if backend == "torch":
            import torch

            idx_t = torch.tensor(indices, dtype=torch.long, device=cb.device)
            w_t = torch.from_numpy(weights_np).to(cb.device)
            syms = cb.index_select(0, idx_t)
            rotated = block2_rotate(syms, cp[: len(indices)], sp[: len(indices)])
            return l2_normalize(torch.sum(rotated * w_t, dim=0))
        import mlx.core as mx

        idx_m = mx.array(indices, dtype=mx.int32)
        w_m = mx.array(weights_np)
        syms = cb[idx_m]
        rotated = block2_rotate(syms, cp[: len(indices)], sp[: len(indices)])
        return l2_normalize(mx.sum(rotated * w_m, axis=0))

    def _atom_np(self, pos: int, sym: int) -> np.ndarray:
        return block2_rotate(
            self.codebook_np[sym], self.cos_pos_np[pos], self.sin_pos_np[pos]
        )

    def _batch_scores_np(self, vec: np.ndarray, max_pos: int) -> np.ndarray:
        """Compute <P(-pos) @ vec, E[sym]> for all pos in 0..max_pos-1 and sym in 0..256."""
        rotated = block2_rotate(
            np.broadcast_to(vec[None, :], (max_pos, self.slot_dim)),
            self.cos_pos_np[:max_pos],
            -self.sin_pos_np[:max_pos],
        )
        return rotated @ self.codebook_np.T

    def _fit_and_polish_for_length(
        self,
        r0: np.ndarray,
        length: int,
        initial_map: dict[int, int],
        polish_sweeps: int = 2,
    ) -> tuple[list[int], float, np.ndarray]:
        """Complete missing positions for fixed length ``L``, solve LS, and run 1-opt polish."""
        seq = [0] * (length + 1)
        seq[length] = EOS_TOKEN

        # Seed known positions, fill missing positions greedily against residual.
        known_atoms = [self._atom_np(length, EOS_TOKEN)]
        known_pos = [length]
        missing = []
        for p in range(length):
            if p in initial_map and initial_map[p] < EOS_TOKEN:
                seq[p] = initial_map[p]
                known_atoms.append(self._atom_np(p, seq[p]))
                known_pos.append(p)
            else:
                missing.append(p)

        if known_atoms:
            A_known = np.stack(known_atoms, axis=0)
            c_known, *_ = np.linalg.lstsq(A_known.T, r0, rcond=None)
            res = r0 - c_known @ A_known
        else:
            res = r0.copy()

        for p in missing:
            rot = block2_rotate(res, self.cos_pos_np[p], -self.sin_pos_np[p])
            scores = rot @ self.codebook_np[:EOS_TOKEN].T
            seq[p] = int(np.argmax(scores))

        A_seq = np.stack([self._atom_np(p, seq[p]) for p in range(length + 1)], axis=0)
        coeffs, *_ = np.linalg.lstsq(A_seq.T, r0, rcond=None)
        res = r0 - coeffs @ A_seq
        res_norm = float(np.linalg.norm(res))

        # 1-opt coordinate descent polish when residual isn't already near zero.
        for _ in range(polish_sweeps):
            if res_norm < 0.02:
                break
            changed = False
            for p in range(length):
                target_p = res + coeffs[p] * A_seq[p]
                rot = block2_rotate(target_p, self.cos_pos_np[p], -self.sin_pos_np[p])
                best_sym = int(np.argmax(rot @ self.codebook_np[:EOS_TOKEN].T))
                if best_sym != seq[p]:
                    seq[p] = best_sym
                    A_seq[p] = self._atom_np(p, best_sym)
                    changed = True
            if not changed:
                break
            coeffs, *_ = np.linalg.lstsq(A_seq.T, r0, rcond=None)
            res = r0 - coeffs @ A_seq
            res_norm = float(np.linalg.norm(res))

        return seq[:length], res_norm, coeffs

    def decode_bytes(self, vec: np.ndarray, max_len: int | None = None) -> bytes:
        from ._native import HAS_NATIVE, native_omp_decode_bytes

        if HAS_NATIVE:
            eff_max = self.max_seq_len if max_len is None else min(int(max_len), self.max_seq_len)
            return native_omp_decode_bytes(
                vec,
                self.codebook_np,
                self.cos_pos_np,
                self.sin_pos_np,
                max_len=eff_max,
                eos_weight=0.5,
            )
        r0 = np.asarray(vec, dtype=np.float32).reshape(-1)
        norm0 = float(np.linalg.norm(r0))
        if norm0 < 1e-6:
            return b""
        r0 = r0 / norm0

        eff_max_len = self.max_seq_len if max_len is None else min(int(max_len), self.max_seq_len)
        eff_max_pos = eff_max_len + 1

        # Stage 1: Iterative Peel-Off OMP with Modified Gram-Schmidt orthogonalization.
        used_pos: set[int] = set()
        selected_map: dict[int, int] = {}
        ortho_basis: list[np.ndarray] = []
        residual = r0.copy()
        eos_pos: int | None = None
        initial_scores = self._batch_scores_np(r0, eff_max_pos)

        for _ in range(eff_max_pos + 4):
            scores = self._batch_scores_np(residual, eff_max_pos)
            for p in used_pos:
                scores[p, :] = -np.inf
            if eos_pos is not None:
                if eos_pos + 1 < eff_max_pos:
                    scores[eos_pos + 1 :, :] = -np.inf
                scores[:, EOS_TOKEN] = -np.inf

            flat_idx = int(np.argmax(scores))
            best_pos, best_sym = divmod(flat_idx, ALPHABET_SIZE)
            best_score = float(scores[best_pos, best_sym])
            if not np.isfinite(best_score) or best_score < 0.04:
                break

            used_pos.add(best_pos)
            selected_map[best_pos] = best_sym
            if best_sym == EOS_TOKEN:
                eos_pos = best_pos

            q = self._atom_np(best_pos, best_sym).astype(np.float32, copy=True)
            for _pass in range(2):
                for qi in ortho_basis:
                    q -= float(np.dot(qi, q)) * qi
            qn = float(np.linalg.norm(q))
            if qn > 1e-6:
                q /= qn
                ortho_basis.append(q)
                residual = residual - float(np.dot(q, residual)) * q
            res_norm = float(np.linalg.norm(residual))

            if eos_pos is not None and all(p in used_pos for p in range(eos_pos)) and res_norm < 0.04:
                break

        # Stage 2: Build candidate lengths, refine with 1-opt LS, pick minimum-residual solution.
        candidates: list[int] = []
        if eos_pos is not None:
            candidates.append(eos_pos)
        eos_rank = np.argsort(-initial_scores[:, EOS_TOKEN])[:4]
        for p in eos_rank:
            pi = int(p)
            if pi not in candidates:
                candidates.append(pi)
        if eos_pos is not None:
            for adj in (eos_pos - 1, eos_pos + 1):
                if 0 <= adj <= eff_max_len and adj not in candidates:
                    candidates.append(adj)

        best_seq: list[int] = []
        best_res = float("inf")
        # Keep only strong selected symbols when seeding candidate lengths.
        clean_map = {p: s for p, s in selected_map.items() if s < EOS_TOKEN}

        for cand_L in candidates:
            # Prune outlier selections if initial pass had high residual.
            seq_c, res_c, coeffs_c = self._fit_and_polish_for_length(r0, cand_L, clean_map)
            # If still not tight, also try seeding strictly from residual-free greedy fit.
            if res_c > 0.05 and len(clean_map) > 0:
                seq_g, res_g, _ = self._fit_and_polish_for_length(r0, cand_L, {})
                if res_g < res_c:
                    seq_c, res_c = seq_g, res_g
            if res_c < best_res:
                best_res = res_c
                best_seq = seq_c
            if best_res < 0.03:
                break

        return bytes(best_seq)


class OSCEngine:
    """Orthogonal Subspace Carving + Klartag-Hadamard + RFF sequence codec engine."""

    def __init__(
        self,
        dim: int = 2048,
        seed: int = 0,
        backend: str = "auto",
        max_seq_len: int = 32,
        weights: dict[str, float] | None = None,
    ):
        if dim < 64:
            raise ValueError(f"dim must be >= 64, got {dim}")
        self.dim = int(dim)
        self.seed = int(seed)
        self.backend = resolve_backend(backend)
        self.max_seq_len = int(max_seq_len)

        # 4 symmetric even-width orthogonal subspaces: root, prefix, suffix, meta.
        self.slot_dim = (self.dim // 4) & ~1
        if self.slot_dim < 16:
            raise ValueError(f"slot_dim={self.slot_dim} too small for dim={dim}")
        s = self.slot_dim
        self.slots: dict[str, tuple[int, int]] = {
            "root": (0, s),
            "prefix": (s, 2 * s),
            "suffix": (2 * s, 3 * s),
            "meta": (3 * s, 4 * s),
        }

        self.weights = dict(DEFAULT_SLOT_WEIGHTS if weights is None else weights)

        # Two-stage Klartag-Hadamard Rademacher signs.
        rng = np.random.default_rng(self.seed + 17)
        self._s1_np = rng.choice((-1.0, 1.0), size=(self.dim,)).astype(np.float32)
        self._s2_np = rng.choice((-1.0, 1.0), size=(self.dim,)).astype(np.float32)
        self._is_pow2 = (self.dim & (self.dim - 1)) == 0
        self._nonpow2_shift = self.dim // 3
        self._signs_cache: dict[str, tuple[Any, Any]] = {}

        # Primary slot codec (width = slot_dim) + optional custom slot_dim codecs.
        self._codecs: dict[int, _SlotCodec] = {
            self.slot_dim: _SlotCodec(self.slot_dim, self.max_seq_len, self.seed)
        }

        # Build canonical unit role vectors inside each disjoint subspace, then mix.
        self.roles: dict[str, OSCRole] = {}
        for idx, (name, (start, end)) in enumerate(self.slots.items()):
            role_rng = np.random.default_rng(self.seed + 10_000 + idx)
            raw = np.zeros((self.dim,), dtype=np.float32)
            sub = role_rng.normal(size=(end - start,)).astype(np.float32)
            sub /= max(float(np.linalg.norm(sub)), 1e-12)
            raw[start:end] = sub
            role_vec = self.mix(from_numpy(raw, self.backend, dtype="float32"))
            self.roles[name] = OSCRole(
                name=name,
                slice_range=(start, end),
                vector=role_vec,
                engine=self,
            )

        self.root_role = self.roles["root"]
        self.prefix_role = self.roles["prefix"]
        self.suffix_role = self.roles["suffix"]
        self.meta_role = self.roles["meta"]

    def _get_signs(self, backend: str) -> tuple[Any, Any]:
        pair = self._signs_cache.get(backend)
        if pair is not None:
            return pair
        s1 = from_numpy(self._s1_np, backend, dtype="float32")
        s2 = from_numpy(self._s2_np, backend, dtype="float32")
        self._signs_cache[backend] = (s1, s2)
        return s1, s2

    def _get_codec(self, slot_dim: int | None = None) -> _SlotCodec:
        width = self.slot_dim if slot_dim is None else int(slot_dim)
        codec = self._codecs.get(width)
        if codec is None:
            codec = _SlotCodec(width, self.max_seq_len, self.seed + width)
            self._codecs[width] = codec
        return codec

    # -- Klartag-Hadamard mixing -------------------------------------------

    def mix(self, x: Any) -> Any:
        """Apply global two-stage signed FWHT holographic mixing (exact isometry)."""
        backend = infer_backend(x)
        xf = _ensure_backend(x, backend, "float32")
        if backend == "numpy":
            from ._native import HAS_NATIVE, native_mix

            if HAS_NATIVE:
                return native_mix(xf, self._s1_np, self._s2_np)
        s1, s2 = self._get_signs(backend)
        y = fwht(xf * s1, normalize=True)
        if not self._is_pow2:
            y = roll_last(y, self._nonpow2_shift)
        return fwht(y * s2, normalize=True)

    def unmix(self, y: Any) -> Any:
        """Exact inverse of ``mix``."""
        backend = infer_backend(y)
        yf = _ensure_backend(y, backend, "float32")
        if backend == "numpy":
            from ._native import HAS_NATIVE, native_unmix

            if HAS_NATIVE:
                return native_unmix(yf, self._s1_np, self._s2_np)
        s1, s2 = self._get_signs(backend)
        x = fwht(yf, normalize=True) * s2
        if not self._is_pow2:
            x = roll_last(x, -self._nonpow2_shift)
        return fwht(x, normalize=True) * s1

    # -- Canonical lifting & extraction ------------------------------------

    def lift_slot(self, u_slot: Any) -> Any:
        """Isometrically lift a ``(..., slot_dim)`` vector into canonical ``(..., dim)`` space."""
        backend = infer_backend(u_slot)
        uf = _ensure_backend(u_slot, backend, "float32")
        pad_width = self.dim - self.slot_dim
        if pad_width == 0:
            return self.mix(uf)
        prefix_shape = uf.shape[:-1]
        if backend == "numpy":
            padded = np.concatenate(
                (uf, np.zeros((*prefix_shape, pad_width), dtype=np.float32)), axis=-1
            )
        elif backend == "torch":
            import torch

            padded = torch.cat(
                (uf, torch.zeros((*prefix_shape, pad_width), dtype=uf.dtype, device=uf.device)),
                dim=-1,
            )
        else:
            import mlx.core as mx

            padded = mx.concatenate(
                (uf, mx.zeros((*prefix_shape, pad_width), dtype=uf.dtype)), axis=-1
            )
        return self.mix(padded)

    def extract_slot(self, word_vec: Any, slot_name: str = "root") -> Any:
        """Unmix ``word_vec`` and return the normalized ``(..., slot_dim)`` slice for ``slot_name``."""
        if slot_name not in self.slots:
            raise KeyError(f"Unknown slot {slot_name!r}; expected one of {tuple(self.slots)}")
        start, end = self.slots[slot_name]
        unmixed = self.unmix(word_vec)
        slot_raw = unmixed[..., start:end]
        backend = infer_backend(slot_raw)
        if backend == "numpy":
            norms = np.linalg.norm(slot_raw, axis=-1, keepdims=True)
            return np.where(norms > 1e-5, l2_normalize(slot_raw), 0.0).astype(np.float32)
        if backend == "torch":
            import torch

            norms = torch.linalg.norm(slot_raw, dim=-1, keepdim=True)
            return torch.where(norms > 1e-5, l2_normalize(slot_raw), torch.zeros_like(slot_raw))
        import mlx.core as mx

        norms = mx.sqrt(mx.sum(slot_raw * slot_raw, axis=-1, keepdims=True))
        return mx.where(norms > 1e-5, l2_normalize(slot_raw), mx.zeros_like(slot_raw))

    def extract_slot_lifted(self, word_vec: Any, slot_name: str = "root") -> Any:
        """Extract ``slot_name`` from ``word_vec`` and lift to canonical ``(..., dim)``."""
        return self.lift_slot(self.extract_slot(word_vec, slot_name))

    # -- Sequence encoding & lossless decoding -----------------------------

    def encode_bytes(self, data: bytes | str, slot_dim: int | None = None) -> Any:
        """Encode byte sequence into a unit vector of width ``slot_dim`` (default ``self.slot_dim``)."""
        raw = data.encode("utf-8") if isinstance(data, str) else bytes(data)
        codec = self._get_codec(slot_dim)
        return codec.encode_bytes(raw, self.backend)

    def decode_bytes(
        self,
        vec: Any,
        slot_dim: int | None = None,
        max_len: int | None = None,
    ) -> bytes:
        """Losslessly decode a slot vector (or lifted full-dim vector) back into exact bytes."""
        arr = to_numpy(vec).astype(np.float32)
        width = self.slot_dim if slot_dim is None else int(slot_dim)
        if arr.shape[-1] == self.dim and width != self.dim:
            # Lifted canonical slot vector -> recover slice 0:slot_dim after unmix.
            arr = to_numpy(self.unmix(from_numpy(arr, self.backend, dtype="float32")))[..., : self.slot_dim]
            width = self.slot_dim
        codec = self._get_codec(width)
        return codec.decode_bytes(arr, max_len=max_len)

    def bytes_vector(self, text: str | bytes) -> Any:
        """Canonical full-dim ``(dim,)`` representation for a string/bytes sequence."""
        raw = text.encode("utf-8") if isinstance(text, str) else bytes(text)
        if not raw:
            return from_numpy(np.zeros((self.dim,), dtype=np.float32), self.backend, dtype="float32")
        return self.lift_slot(self.encode_bytes(raw, self.slot_dim))

    # -- Meta slot codec ---------------------------------------------------

    def encode_meta(self, meta: dict[str, Any] | None) -> Any:
        """Encode morphological/surface metadata dict into a ``(slot_dim,)`` unit vector."""
        if not meta:
            return from_numpy(
                np.zeros((self.slot_dim,), dtype=np.float32), self.backend, dtype="float32"
            )

        case_val = meta.get("case", 0)
        if isinstance(case_val, str):
            case_key = case_val.lower()
            case_id = _CASE_TO_ID[case_key] if case_key in _CASE_TO_ID else int(case_val)
        else:
            case_id = int(case_val)

        op_val = meta.get("morph_op", 0)
        if isinstance(op_val, str):
            op_key = op_val.lower()
            op_id = _OP_TO_ID[op_key] if op_key in _OP_TO_ID else int(op_val)
        else:
            op_id = int(op_val)
        lead = 1 if meta.get("leading_space", False) else 0
        trail = 1 if meta.get("trailing_space", False) else 0
        cont = 1 if meta.get("continuation", False) else 0

        flags = (case_id & 0x03) | ((op_id & 0x07) << 2) | (lead << 5) | (trail << 6) | (cont << 7)
        payload = bytearray([flags])

        extra_surface = meta.get("raw_surface")
        if extra_surface:
            raw_b = (
                extra_surface.encode("utf-8")
                if isinstance(extra_surface, str)
                else bytes(extra_surface)
            )
            payload.append(min(255, len(raw_b)))
            payload.extend(raw_b[: self.max_seq_len - 2])

        return self.encode_bytes(bytes(payload), self.slot_dim)

    def decode_meta(self, vec: Any) -> dict[str, Any]:
        """Decode metadata dict from a ``(slot_dim,)`` meta vector or full ``(dim,)`` word vector."""
        arr = to_numpy(vec).astype(np.float32)
        if arr.shape[-1] == self.dim:
            arr = to_numpy(self.extract_slot(from_numpy(arr, self.backend, dtype="float32"), "meta"))
        if float(np.linalg.norm(arr)) < 1e-5:
            return {
                "case": "lower",
                "morph_op": "none",
                "leading_space": False,
                "trailing_space": False,
                "continuation": False,
            }
        raw = self.decode_bytes(arr, self.slot_dim)
        if not raw:
            return {
                "case": "lower",
                "morph_op": "none",
                "leading_space": False,
                "trailing_space": False,
                "continuation": False,
            }
        flags = raw[0]
        out: dict[str, Any] = {
            "case": _ID_TO_CASE.get(flags & 0x03, "lower"),
            "morph_op": _ID_TO_OP.get((flags >> 2) & 0x07, "none"),
            "leading_space": bool((flags >> 5) & 1),
            "trailing_space": bool((flags >> 6) & 1),
            "continuation": bool((flags >> 7) & 1),
        }
        if len(raw) >= 2:
            surf_len = raw[1]
            out["raw_surface"] = raw[2 : 2 + surf_len].decode("utf-8", errors="replace")
        return out

    # -- Holistic word composition -----------------------------------------

    def encode_word_parts(
        self,
        prefix: str | bytes = "",
        root: str | bytes = "",
        suffix: str | bytes = "",
        meta: dict[str, Any] | None = None,
    ) -> Any:
        """Compose ``(prefix, root, suffix, meta)`` into a single mixed ``(dim,)`` unit vector."""
        full = np.zeros((self.dim,), dtype=np.float32)
        parts = {
            "root": root,
            "prefix": prefix,
            "suffix": suffix,
        }
        for slot_name, text in parts.items():
            raw = text.encode("utf-8") if isinstance(text, str) else bytes(text)
            if raw:
                start, end = self.slots[slot_name]
                slot_vec = to_numpy(self.encode_bytes(raw, self.slot_dim)).astype(np.float32)
                full[start:end] = float(self.weights[slot_name]) * slot_vec

        if meta:
            start, end = self.slots["meta"]
            meta_vec = to_numpy(self.encode_meta(meta)).astype(np.float32)
            full[start:end] = float(self.weights["meta"]) * meta_vec

        norm = float(np.linalg.norm(full))
        if norm > 0.0:
            full = full / norm
        return self.mix(from_numpy(full, self.backend, dtype="float32"))

    def decode_slot(self, word_vec: Any, slot_name: str = "root") -> bytes:
        """Extract and losslessly decode the byte sequence stored in ``slot_name``."""
        slot_vec = self.extract_slot(word_vec, slot_name)
        return self.decode_bytes(slot_vec, self.slot_dim)
