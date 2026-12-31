"""Quantized-Phase FHRR (qFHRR) codec for ultra-compact discrete phase hypervectors.

Stores each D-dimensional hypervector as D discrete phase indices in
``{0, ..., 2^bits - 1}`` (4-bit default: 2 nibbles/byte -> 1024 bytes for D=2048,
4x smaller than float16). Binding/unbinding are pure integer modular addition
and subtraction; bundling and similarity use small cos/sin lookup tables.
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

import numpy as np

from .backends import from_numpy, l2_normalize, to_numpy


class QFHRRCodec:
    """Quantized-Phase FHRR codec (default: 4-bit phases, 1024 bytes for dim=2048)."""

    def __init__(self, dim: int = 2048, bits: int = 4, seed: int = 0):
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        if not (1 <= bits <= 8):
            raise ValueError(f"bits must be in [1, 8], got {bits}")

        self.dim = int(dim)
        self.bits = int(bits)
        self.seed = int(seed)
        self.levels = 1 << self.bits
        self.mask = self.levels - 1
        self._rng = np.random.default_rng(self.seed)

        angles = (2.0 * np.pi / self.levels) * np.arange(self.levels, dtype=np.float64)
        self.cos_lut = np.cos(angles).astype(np.float32)
        self.sin_lut = np.sin(angles).astype(np.float32)
        self.bytes_per_vec = math.ceil(self.dim * self.bits / 8)

    def random(self, seed: int | None = None) -> np.ndarray:
        """Generate a random discrete phase vector of shape ``(dim,)`` in ``uint8``."""
        rng = self._rng if seed is None else np.random.default_rng(seed)
        return rng.integers(0, self.levels, size=(self.dim,), dtype=np.uint8)

    def bind(self, a: Any, b: Any) -> np.ndarray:
        """Phase-addition binding: ``(a + b) & mask`` (pure integer arithmetic)."""
        aa = np.asarray(a, dtype=np.int16)
        bb = np.asarray(b, dtype=np.int16)
        return ((aa + bb) & self.mask).astype(np.uint8)

    def unbind(self, bound: Any, key: Any) -> np.ndarray:
        """Phase-subtraction unbinding: ``(bound - key) & mask`` (exact inverse of bind)."""
        bb = np.asarray(bound, dtype=np.int16)
        kk = np.asarray(key, dtype=np.int16)
        return ((bb - kk) & self.mask).astype(np.uint8)

    def bundle(
        self,
        vecs: Iterable[Any] | np.ndarray,
        weights: Sequence[float] | None = None,
    ) -> np.ndarray:
        """Circular mean superposition using the ``2^bits``-entry (cos, sin) LUT."""
        if isinstance(vecs, np.ndarray) and vecs.ndim >= 2:
            arr = vecs.astype(np.uint8, copy=False)
        else:
            items = [np.asarray(v, dtype=np.uint8) for v in vecs]
            if not items:
                raise ValueError("bundle requires at least one phase vector")
            arr = np.stack(items, axis=0)

        n_vecs = arr.shape[0]
        if weights is not None:
            if len(weights) != n_vecs:
                raise ValueError(
                    f"weights length ({len(weights)}) must match number of vectors ({n_vecs})"
                )
            w = np.asarray(weights, dtype=np.float32)[:, None]
            c = np.sum(w * self.cos_lut[arr], axis=0)
            s = np.sum(w * self.sin_lut[arr], axis=0)
        else:
            c = np.sum(self.cos_lut[arr], axis=0)
            s = np.sum(self.sin_lut[arr], axis=0)

        theta = np.arctan2(s, c)
        idx = np.round(theta * (self.levels / (2.0 * np.pi))).astype(np.int32)
        return (idx & self.mask).astype(np.uint8)

    def similarity(self, a: Any, b: Any) -> float | np.ndarray:
        """Cosine-phase similarity via LUT: ``mean(cos_lut[(a - b) & mask])``."""
        aa = np.asarray(a, dtype=np.int16)
        bb = np.asarray(b, dtype=np.int16)
        diff = (aa - bb) & self.mask
        sim = np.mean(self.cos_lut[diff], axis=-1, dtype=np.float32)
        if np.ndim(sim) == 0:
            return float(sim)
        return sim

    def pack(self, phases: Any) -> bytes:
        """Pack discrete phase indices tightly into bytes (``dim // 2`` bytes for 4-bit)."""
        arr = np.asarray(phases, dtype=np.uint8) & self.mask
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        if arr.shape[-1] != self.dim:
            raise ValueError(f"Expected trailing dimension {self.dim}, got {arr.shape[-1]}")

        if self.bits == 4:
            if self.dim % 2 == 1:
                arr = np.pad(arr, ((0, 0), (0, 1)), mode="constant")
            pairs = arr.reshape(arr.shape[0], -1, 2)
            packed = (pairs[..., 0] | (pairs[..., 1] << 4)).astype(np.uint8)
            return packed.tobytes()
        if self.bits == 8:
            return arr.tobytes()

        # General bit-packing for 1, 2, 3, 5, 6, 7 bits.
        bits_arr = ((arr[..., None] >> np.arange(self.bits, dtype=np.uint8)) & 1).reshape(
            arr.shape[0], -1
        )
        packed = np.packbits(bits_arr, axis=-1, bitorder="little")
        return packed.tobytes()

    def unpack(self, raw: bytes) -> np.ndarray:
        """Unpack bytes produced by ``pack`` back into ``uint8`` phase indices."""
        buf = np.frombuffer(raw, dtype=np.uint8)
        if buf.size == 0:
            return np.zeros((0, self.dim), dtype=np.uint8)
        if buf.size % self.bytes_per_vec != 0:
            raise ValueError(
                f"Buffer size {buf.size} is not a multiple of bytes_per_vec={self.bytes_per_vec}"
            )
        n_vecs = buf.size // self.bytes_per_vec
        rows = buf.reshape(n_vecs, self.bytes_per_vec)

        if self.bits == 4:
            lo = rows & 0x0F
            hi = (rows >> 4) & 0x0F
            out = np.stack((lo, hi), axis=-1).reshape(n_vecs, -1)[:, : self.dim]
        elif self.bits == 8:
            out = rows[:, : self.dim].copy()
        else:
            unpacked_bits = np.unpackbits(rows, axis=-1, bitorder="little")[
                :, : self.dim * self.bits
            ]
            grouped = unpacked_bits.reshape(n_vecs, self.dim, self.bits)
            weights = (1 << np.arange(self.bits, dtype=np.uint8)).astype(np.uint8)
            out = np.sum(grouped * weights, axis=-1, dtype=np.uint8)

        return out[0] if n_vecs == 1 else out

    def from_float_vector(self, v: Any) -> np.ndarray:
        """Quantize a real float vector (numpy, torch, or mlx) to discrete FHRR phases."""
        arr = to_numpy(v).astype(np.float32, copy=False)
        if arr.shape[-1] != self.dim:
            raise ValueError(f"Expected trailing dimension {self.dim}, got {arr.shape[-1]}")
        spec = np.fft.fft(arr, axis=-1)
        angles = np.angle(spec)
        idx = np.round(angles * (self.levels / (2.0 * np.pi))).astype(np.int32)
        return (idx & self.mask).astype(np.uint8)

    def to_float_vector(self, phases: Any, backend: str = "numpy") -> Any:
        """Reconstruct a unit-normalized real float vector from discrete FHRR phases."""
        arr = np.asarray(phases, dtype=np.uint8) & self.mask
        if arr.shape[-1] != self.dim:
            raise ValueError(f"Expected trailing dimension {self.dim}, got {arr.shape[-1]}")
        spec = self.cos_lut[arr].astype(np.complex64) + 1j * self.sin_lut[arr].astype(np.complex64)
        vec = np.fft.ifft(spec, axis=-1).real.astype(np.float32)
        vec = l2_normalize(vec)
        if backend == "numpy":
            return vec
        return from_numpy(vec, backend, dtype="float32")

    def similarity_packed(self, query_phases: Any, packed_db: np.ndarray) -> np.ndarray:
        """Compute cosine similarities between ``query_phases (dim,)`` and a 4-bit packed matrix ``(N, dim//2)``."""
        if self.bits != 4:
            raise ValueError("similarity_packed requires bits == 4")
        qp = (np.asarray(query_phases, dtype=np.uint8) & self.mask).reshape(-1)
        db = np.asarray(packed_db, dtype=np.uint8)
        if db.ndim != 2:
            raise ValueError(f"packed_db must be 2D, got {db.shape}")
        if db.shape[0] == 0:
            return np.zeros((0,), dtype=np.float32)
        from ._native import HAS_NATIVE, native_qfhr4_batch_sim

        if HAS_NATIVE:
            return native_qfhr4_batch_sim(qp, db, self.cos_lut, dim=self.dim)
        lo = db & 0x0F
        hi = (db >> 4) & 0x0F
        unpacked = np.stack((lo, hi), axis=-1).reshape(db.shape[0], -1)[:, : self.dim]
        diff = (qp[None, :] - unpacked) & self.mask
        return np.mean(self.cos_lut[diff], axis=-1).astype(np.float32)
