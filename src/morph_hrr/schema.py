"""Generalized Custom Multi-Slot Orthogonal Subspace Carving (OSC) Schema & Encoder.

Generalizes ``OSCEngine`` from hardcoded ``(root, prefix, suffix, meta)`` to any
user-defined structured domain schema with heterogeneous slot codecs:
- ``"bytes"``: Shift-equivariant 2x2 block-orthogonal RFF + iterative peel-off OMP
  lossless sequence codec.
- ``"scalar"``: RFF fractional-power continuous encoding (arXiv:2608.28334) with
  coarse-to-fine + Newton-Raphson continuous recovery.
- ``"categorical"``: Exact mutually orthogonal Hadamard symbol bank.

Includes ready-to-use presets: ``CODE_AST_SCHEMA``, ``MOLECULE_SCHEMA``,
and ``SPEECH_SCHEMA``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from typing import Any, Sequence

import numpy as np

from .backends import fwht, l2_normalize, roll_last
from .hrr import make_orthogonal_bank
from .osc import _SlotCodec

_VALID_SLOT_KINDS = ("bytes", "scalar", "categorical")


@dataclass(frozen=True)
class SlotSpec:
    """Specification for a single orthogonal subspace slot in an ``OSCSchema``."""

    name: str
    weight: float = 1.0
    kind: str = "bytes"
    max_len: int = 24
    categories: tuple[str, ...] = ()
    scalar_range: tuple[float, float] = (-1000.0, 1000.0)

    def __post_init__(self) -> None:
        if not self.name or not isinstance(self.name, str):
            raise ValueError(f"SlotSpec.name must be a non-empty string, got {self.name!r}")
        if self.weight <= 0.0:
            raise ValueError(f"SlotSpec.weight must be positive, got {self.weight}")
        kind_norm = self.kind.strip().lower()
        if kind_norm not in _VALID_SLOT_KINDS:
            raise ValueError(
                f"SlotSpec.kind must be one of {_VALID_SLOT_KINDS}, got {self.kind!r}"
            )
        object.__setattr__(self, "kind", kind_norm)
        if self.max_len < 1:
            raise ValueError(f"SlotSpec.max_len must be >= 1, got {self.max_len}")
        if self.scalar_range[0] >= self.scalar_range[1]:
            raise ValueError(
                f"SlotSpec.scalar_range must have min < max, got {self.scalar_range}"
            )


@dataclass
class OSCSchema:
    """Multi-slot Orthogonal Subspace Carving schema definition."""

    slots: list[SlotSpec]
    dim: int = 2048
    seed: int = 0
    slot_ranges: dict[str, tuple[int, int]] = field(init=False)
    slot_map: dict[str, SlotSpec] = field(init=False)
    slot_dim: int = field(init=False)

    def __post_init__(self) -> None:
        if not self.slots:
            raise ValueError("OSCSchema requires at least one SlotSpec.")
        self.slots = list(self.slots)
        self.dim = int(self.dim)
        self.seed = int(self.seed)
        if self.dim < 32 * len(self.slots):
            raise ValueError(
                f"dim={self.dim} too small for {len(self.slots)} slots (need >= {32 * len(self.slots)})."
            )

        names = [s.name for s in self.slots]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate slot names in OSCSchema: {names}")

        # Carve equal even-width mutually disjoint subspaces.
        self.slot_dim = (self.dim // len(self.slots)) & ~1
        if self.slot_dim < 16:
            raise ValueError(f"slot_dim={self.slot_dim} too small for dim={self.dim}")

        self.slot_ranges = {}
        self.slot_map = {}
        for idx, spec in enumerate(self.slots):
            start = idx * self.slot_dim
            end = start + self.slot_dim
            self.slot_ranges[spec.name] = (start, end)
            self.slot_map[spec.name] = spec


class _ScalarCodec:
    """RFF fractional-power continuous scalar encoder & Newton-refined decoder."""

    def __init__(self, slot_dim: int, scalar_range: tuple[float, float], seed: int) -> None:
        self.slot_dim = int(slot_dim)
        self.pairs = self.slot_dim // 2
        self.even_dim = 2 * self.pairs
        self.low, self.high = float(scalar_range[0]), float(scalar_range[1])

        span = max(1.0, self.high - self.low)
        max_abs = max(abs(self.low), abs(self.high), span * 0.5)

        # Multi-scale frequencies:
        # - Low geometric ladder prevents global aliasing over [low, high].
        # - RFF frequencies give smooth local RBF similarity and sharp peak curvature.
        n_low = min(20, max(6, self.pairs // 8))
        n_rff = self.pairs - n_low
        low_freqs = np.geomspace(np.pi / (2.2 * max_abs), 0.35, num=n_low, dtype=np.float64)

        rng = np.random.default_rng(seed + 404)
        rff_freqs = np.abs(rng.normal(loc=0.0, scale=0.85, size=(n_rff,))) + 0.05
        # Sort so low_freqs come first for fast coarse grid lookup
        self.omega = np.concatenate([low_freqs, np.sort(rff_freqs)])
        self.scale = np.sqrt(2.0 / float(self.even_dim))

        # Precompute coarse grid across [low, high] using lowest frequencies
        n_coarse = min(4096, max(512, int(np.ceil(span * 2.0)) + 1))
        self._coarse_grid = np.linspace(self.low, self.high, n_coarse, dtype=np.float64)
        self._k_coarse = min(32, self.pairs)
        ang_c = self._coarse_grid[:, None] * self.omega[None, : self._k_coarse]
        self._coarse_cos = np.cos(ang_c)
        self._coarse_sin = np.sin(ang_c)

    def encode(self, value: float) -> np.ndarray:
        x = float(value)
        ang = x * self.omega
        out = np.zeros((self.slot_dim,), dtype=np.float32)
        out[0 : self.even_dim : 2] = (self.scale * np.cos(ang)).astype(np.float32)
        out[1 : self.even_dim : 2] = (self.scale * np.sin(ang)).astype(np.float32)
        return out

    def decode(self, vec: np.ndarray) -> float:
        arr = np.asarray(vec, dtype=np.float64).reshape(-1)
        norm = float(np.linalg.norm(arr))
        if norm < 1e-6:
            return 0.0
        arr = arr / norm
        u_c = arr[0 : self.even_dim : 2]
        u_s = arr[1 : self.even_dim : 2]

        # 1. Fast coarse search using low-frequency subset
        coarse_scores = self._coarse_cos @ u_c[: self._k_coarse] + self._coarse_sin @ u_s[: self._k_coarse]
        top_idx = np.argsort(-coarse_scores)[:6]

        # 2. Local fine grid around top coarse candidates using ALL frequencies
        step = (self.high - self.low) / max(1, len(self._coarse_grid) - 1)
        half_w = max(0.5, step * 2.5)
        best_x = float(self._coarse_grid[top_idx[0]])
        best_val = -np.inf
        for idx in top_idx:
            center = float(self._coarse_grid[int(idx)])
            lo = max(self.low, center - half_w)
            hi = min(self.high, center + half_w)
            fine = np.linspace(lo, hi, 41, dtype=np.float64)
            ang = fine[:, None] * self.omega[None, :]
            sc = np.cos(ang) @ u_c + np.sin(ang) @ u_s
            j = int(np.argmax(sc))
            if float(sc[j]) > best_val:
                best_val = float(sc[j])
                best_x = float(fine[j])

        # 3. Damped Newton-Raphson refinement to high continuous precision
        x = best_x
        for _ in range(8):
            ang = x * self.omega
            ca = np.cos(ang)
            sa = np.sin(ang)
            grad = float(np.sum(self.omega * (-u_c * sa + u_s * ca)))
            hess = float(-np.sum((self.omega ** 2) * (u_c * ca + u_s * sa)))
            if hess >= -1e-8:
                break
            dx = -grad / hess
            dx = float(np.clip(dx, -0.25, 0.25))
            x_new = float(np.clip(x + dx, self.low, self.high))
            if abs(x_new - x) < 1e-7:
                x = x_new
                break
            x = x_new
        return x


class _CategoricalCodec:
    """Exact mutually orthogonal Hadamard symbol encoder & decoder."""

    def __init__(self, slot_dim: int, categories: Sequence[str], seed: int) -> None:
        self.slot_dim = int(slot_dim)
        self.seed = int(seed)
        self.bank: np.ndarray = np.asarray(
            make_orthogonal_bank(self.slot_dim, self.slot_dim, seed=self.seed + 303, backend="numpy"),
            dtype=np.float32,
        )
        self.cat_to_idx: dict[str, int] = {}
        self.idx_to_cat: dict[int, str] = {}
        self._used: set[int] = set()
        self._next_free = 0

        for idx, cat in enumerate(categories):
            key = str(cat)
            if key not in self.cat_to_idx and idx < self.slot_dim:
                self.cat_to_idx[key] = idx
                self.idx_to_cat[idx] = key
                self._used.add(idx)

    def _alloc_index(self, key: str) -> int:
        existing = self.cat_to_idx.get(key)
        if existing is not None:
            return existing
        # Deterministic hash probe into unused orthogonal Hadamard rows
        digest = hashlib.blake2b(f"{self.seed}:{key}".encode("utf-8"), digest_size=8).digest()
        h = int.from_bytes(digest, "little") % self.slot_dim
        for offset in range(self.slot_dim):
            cand = (h + offset) % self.slot_dim
            if cand not in self._used:
                self._used.add(cand)
                self.cat_to_idx[key] = cand
                self.idx_to_cat[cand] = key
                return cand
        # Fallback if > slot_dim distinct categories are registered
        idx = h
        self.cat_to_idx[key] = idx
        self.idx_to_cat.setdefault(idx, key)
        return idx

    def encode(self, value: Any) -> np.ndarray:
        key = str(value)
        idx = self._alloc_index(key)
        return self.bank[idx].copy()

    def decode(self, vec: np.ndarray) -> str | None:
        arr = np.asarray(vec, dtype=np.float32).reshape(-1)
        if float(np.linalg.norm(arr)) < 1e-5 or not self.idx_to_cat:
            return None
        indices = sorted(self.idx_to_cat.keys())
        sub_bank = self.bank[indices]
        scores = sub_bank @ arr
        best_pos = int(np.argmax(scores))
        return self.idx_to_cat[indices[best_pos]]


class SchemaEncoder:
    """Lossless / algebraic multi-slot encoder, decoder, unbinder, and surgery engine."""

    def __init__(self, schema: OSCSchema) -> None:
        self.schema = schema
        self.dim = schema.dim
        self.slot_dim = schema.slot_dim
        self.seed = schema.seed

        # Two-stage Klartag-Hadamard orthogonal mixing (identical structure to OSCEngine)
        rng = np.random.default_rng(self.seed + 17)
        self._s1_np = rng.choice((-1.0, 1.0), size=(self.dim,)).astype(np.float32)
        self._s2_np = rng.choice((-1.0, 1.0), size=(self.dim,)).astype(np.float32)
        self._is_pow2 = (self.dim & (self.dim - 1)) == 0
        self._nonpow2_shift = self.dim // 3

        # Per-slot codecs
        self._codecs: dict[str, Any] = {}
        for idx, spec in enumerate(schema.slots):
            slot_seed = self.seed + 1000 * (idx + 1)
            if spec.kind == "bytes":
                self._codecs[spec.name] = _SlotCodec(self.slot_dim, spec.max_len, slot_seed)
            elif spec.kind == "scalar":
                self._codecs[spec.name] = _ScalarCodec(self.slot_dim, spec.scalar_range, slot_seed)
            else:
                self._codecs[spec.name] = _CategoricalCodec(self.slot_dim, spec.categories, slot_seed)

    # -- Klartag-Hadamard mixing -------------------------------------------

    def mix(self, x: np.ndarray) -> np.ndarray:
        """Apply global two-stage signed FWHT holographic mixing (exact isometry)."""
        xf = np.asarray(x, dtype=np.float32)
        y = fwht(xf * self._s1_np, normalize=True)
        if not self._is_pow2:
            y = roll_last(y, self._nonpow2_shift)
        return np.asarray(fwht(y * self._s2_np, normalize=True), dtype=np.float32)

    def unmix(self, y: np.ndarray) -> np.ndarray:
        """Exact inverse of ``mix``."""
        yf = np.asarray(y, dtype=np.float32)
        x = np.asarray(fwht(yf, normalize=True), dtype=np.float32) * self._s2_np
        if not self._is_pow2:
            x = roll_last(x, -self._nonpow2_shift)
        return np.asarray(fwht(x, normalize=True), dtype=np.float32) * self._s1_np

    def lift_slot(self, u_slot: np.ndarray) -> np.ndarray:
        """Isometrically lift a ``(slot_dim,)`` slot vector into canonical ``(dim,)`` space."""
        uf = np.asarray(u_slot, dtype=np.float32).reshape(-1)
        pad_width = self.dim - self.slot_dim
        if pad_width == 0:
            return self.mix(uf)
        padded = np.concatenate((uf, np.zeros((pad_width,), dtype=np.float32)), axis=-1)
        return self.mix(padded)

    # -- Slot encoding & decoding ------------------------------------------

    def _encode_slot_raw(self, slot_name: str, value: Any) -> np.ndarray | None:
        if value is None:
            return None
        spec = self.schema.slot_map[slot_name]
        codec = self._codecs[slot_name]
        if spec.kind == "bytes":
            raw = value.encode("utf-8") if isinstance(value, str) else bytes(value)
            if not raw:
                return None
            return np.asarray(codec.encode_bytes(raw, "numpy"), dtype=np.float32)
        if spec.kind == "scalar":
            return codec.encode(float(value))
        # categorical
        if isinstance(value, str) and value == "":
            return None
        return codec.encode(value)

    def _decode_slot_raw(self, slot_name: str, slot_vec: np.ndarray) -> Any:
        spec = self.schema.slot_map[slot_name]
        codec = self._codecs[slot_name]
        norm = float(np.linalg.norm(slot_vec))
        if norm < 1e-4:
            return None
        unit = (slot_vec / norm).astype(np.float32)
        if spec.kind == "bytes":
            raw = codec.decode_bytes(unit, max_len=spec.max_len)
            try:
                return raw.decode("utf-8")
            except UnicodeDecodeError:
                return raw
        if spec.kind == "scalar":
            return codec.decode(unit)
        return codec.decode(unit)

    def encode_slot(self, slot_name: str, value: Any) -> np.ndarray:
        """Encode a single slot value and lift to canonical ``(dim,)`` space."""
        if slot_name not in self.schema.slot_map:
            raise KeyError(f"Unknown slot {slot_name!r}; expected one of {tuple(self.schema.slot_map)}")
        raw = self._encode_slot_raw(slot_name, value)
        if raw is None:
            return np.zeros((self.dim,), dtype=np.float32)
        return self.lift_slot(raw)

    # -- Full record encode / decode / unbind / swap -----------------------

    def encode(self, record: dict[str, Any]) -> np.ndarray:
        """Encode a structured dictionary ``record`` into a mixed ``(dim,)`` unit vector."""
        full = np.zeros((self.dim,), dtype=np.float32)
        for spec in self.schema.slots:
            if spec.name not in record:
                continue
            slot_vec = self._encode_slot_raw(spec.name, record[spec.name])
            if slot_vec is None:
                continue
            start, end = self.schema.slot_ranges[spec.name]
            full[start:end] = float(spec.weight) * slot_vec

        norm = float(np.linalg.norm(full))
        if norm > 0.0:
            full /= norm
        return self.mix(full)

    def decode(self, vec: np.ndarray) -> dict[str, Any]:
        """Decode a mixed ``(dim,)`` vector back into a structured dictionary."""
        unmixed = self.unmix(vec)
        out: dict[str, Any] = {}
        for spec in self.schema.slots:
            start, end = self.schema.slot_ranges[spec.name]
            val = self._decode_slot_raw(spec.name, unmixed[start:end])
            if val is not None:
                out[spec.name] = val
        return out

    def unbind(self, vec: np.ndarray, slot_name: str) -> np.ndarray:
        """Extract ``slot_name`` from ``vec`` and lift to canonical ``(dim,)`` space.

        Guarantees exact ``cosine = 1.0000`` across records sharing ``slot_name``
        with zero cross-talk from any other slot.
        """
        if slot_name not in self.schema.slot_ranges:
            raise KeyError(
                f"Unknown slot {slot_name!r}; expected one of {tuple(self.schema.slot_ranges)}"
            )
        start, end = self.schema.slot_ranges[slot_name]
        unmixed = self.unmix(vec)
        sl = unmixed[start:end]
        norm = float(np.linalg.norm(sl))
        if norm < 1e-5:
            return np.zeros((self.dim,), dtype=np.float32)
        return self.lift_slot((sl / norm).astype(np.float32))

    def swap(self, vec: np.ndarray, **updates: Any) -> np.ndarray:
        """Algebraic record surgery: replace one or more slots while preserving all others."""
        unmixed = self.unmix(vec).copy()
        for slot_name, new_val in updates.items():
            if slot_name not in self.schema.slot_ranges:
                raise KeyError(
                    f"Unknown slot {slot_name!r}; expected one of {tuple(self.schema.slot_ranges)}"
                )
            spec = self.schema.slot_map[slot_name]
            start, end = self.schema.slot_ranges[slot_name]
            slot_vec = self._encode_slot_raw(slot_name, new_val)
            if slot_vec is None:
                unmixed[start:end] = 0.0
            else:
                unmixed[start:end] = float(spec.weight) * slot_vec

        norm = float(np.linalg.norm(unmixed))
        if norm > 0.0:
            unmixed /= norm
        return self.mix(unmixed)

    def slot_similarity(self, vec1: np.ndarray, vec2: np.ndarray, slot_name: str) -> float:
        """Compute exact cosine similarity between two record vectors on ``slot_name``."""
        u1 = self.unbind(vec1, slot_name)
        u2 = self.unbind(vec2, slot_name)
        n1 = float(np.linalg.norm(u1))
        n2 = float(np.linalg.norm(u2))
        if n1 < 1e-6 or n2 < 1e-6:
            return 0.0
        return float(np.dot(u1, u2) / (n1 * n2))


# ---------------------------------------------------------------------------
# Built-in domain schema presets
# ---------------------------------------------------------------------------

CODE_AST_SCHEMA = OSCSchema(
    slots=[
        SlotSpec("identifier", weight=0.72, kind="bytes", max_len=24),
        SlotSpec("verb_prefix", weight=0.42, kind="bytes", max_len=16),
        SlotSpec("type_hint", weight=0.45, kind="bytes", max_len=24),
        SlotSpec(
            "scope",
            weight=0.38,
            kind="categorical",
            categories=(
                "local", "arg", "attr", "method", "class",
                "module", "global", "closure", "builtin",
            ),
        ),
    ],
    dim=2048,
    seed=101,
)

MOLECULE_SCHEMA = OSCSchema(
    slots=[
        SlotSpec("scaffold", weight=0.72, kind="bytes", max_len=24),
        SlotSpec("functional_group", weight=0.48, kind="bytes", max_len=20),
        SlotSpec(
            "stereochem",
            weight=0.38,
            kind="categorical",
            categories=(
                "none", "R", "S", "E", "Z", "cis", "trans",
                "racemic", "meso", "alpha", "beta",
            ),
        ),
        SlotSpec(
            "charge",
            weight=0.36,
            kind="scalar",
            scalar_range=(-100.0, 100.0),
        ),
    ],
    dim=2048,
    seed=202,
)

SPEECH_SCHEMA = OSCSchema(
    slots=[
        SlotSpec("phoneme", weight=0.72, kind="bytes", max_len=24),
        SlotSpec(
            "prosody",
            weight=0.42,
            kind="categorical",
            categories=(
                "neutral", "rising", "falling", "flat",
                "stressed", "unstressed", "question", "exclamation", "whisper",
            ),
        ),
        SlotSpec(
            "duration",
            weight=0.40,
            kind="scalar",
            scalar_range=(-1000.0, 1000.0),
        ),
        SlotSpec("speaker", weight=0.40, kind="bytes", max_len=20),
    ],
    dim=2048,
    seed=303,
)


__all__ = [
    "SlotSpec",
    "OSCSchema",
    "SchemaEncoder",
    "CODE_AST_SCHEMA",
    "MOLECULE_SCHEMA",
    "SPEECH_SCHEMA",
]
