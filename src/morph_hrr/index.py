"""Zero-GPU compositional, typo-tolerant & 4-bit qFHRR vector search index.

Provides ``MorphIndex``, supporting:
- Float32 / Float16 normalized dense matrix search (fast BLAS matmul)
- 4-bit packed qFHRR-style quantized index (``dim // 2`` bytes per entry:
  4x smaller than float16, 8x smaller than float32) with fast LUT cosine search
- Compositional & typo-tolerant ``search(query)``
- Exact OSC/HRR subspace unbinding via ``search_by_root(root_or_word)``
- Derivational role retrieval via ``search_by_affix(prefix=..., suffix=...)``
- Algebraic vector surgery via ``search_analogy(base_word, set_prefix=..., set_suffix=...)``
- Compact ``.npz`` persistence via ``save(path)`` / ``MorphIndex.load(path)``
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .morphemes import segment

_TOKEN_SPLIT_RE = re.compile(r"[A-Za-z]+|[0-9]+")

# 16-level uniform Gaussian quantizer centroids over [-2.8, +2.8] sigma
_Q4_MIN = -2.8
_Q4_MAX = 2.8
_Q4_STEP = (_Q4_MAX - _Q4_MIN) / 15.0
_Q4_LEVELS = np.linspace(_Q4_MIN, _Q4_MAX, 16, dtype=np.float32)

# Precompute 256-entry byte-pair level tables: byte -> (lo_level, hi_level)
_BYTE_IDX = np.arange(256, dtype=np.uint8)
_Q4_LO_LEVELS = _Q4_LEVELS[_BYTE_IDX & 0x0F]
_Q4_HI_LEVELS = _Q4_LEVELS[(_BYTE_IDX >> 4) & 0x0F]


def _deterministic_unitary_np(dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    spec = np.ones(dim, dtype=np.complex128)
    spec[0] = float(rng.choice((-1.0, 1.0)))
    half = dim // 2
    if dim % 2 == 0:
        if half > 1:
            phases = rng.uniform(0.0, 2.0 * np.pi, half - 1)
            spec[1:half] = np.exp(1j * phases)
            spec[half + 1 :] = np.conj(spec[1:half][::-1])
        if half >= 1:
            spec[half] = float(rng.choice((-1.0, 1.0)))
    else:
        if half >= 1:
            phases = rng.uniform(0.0, 2.0 * np.pi, half)
            spec[1 : half + 1] = np.exp(1j * phases)
            spec[half + 1 :] = np.conj(spec[1 : half + 1][::-1])
    vec = np.fft.ifft(spec).real.astype(np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0.0 else vec


def _normalize_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return (x / np.maximum(norms, 1e-8)).astype(np.float32, copy=False)


def _split_identifier_or_text(text: str) -> list[str]:
    """Split text/camelCase/snake_case/hyphenated identifiers into word tokens."""
    # Insert boundary before uppercase following lowercase for camelCase identifiers
    expanded = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    tokens = _TOKEN_SPLIT_RE.findall(expanded)
    return tokens if tokens else ([text.strip()] if text.strip() else [])


@dataclass
class SearchResult:
    """Single result returned by ``MorphIndex`` search methods."""

    index: int
    text: str
    score: float
    metadata: dict[str, Any] | None = None

    def __getitem__(self, key: str) -> Any:
        if key == "index":
            return self.index
        if key == "text":
            return self.text
        if key == "score":
            return self.score
        if key == "metadata":
            return self.metadata
        raise KeyError(key)


class _OSCIndexEncoder:
    """Compositional, typo-tolerant OSC / HRR encoder for vector search."""

    def __init__(self, dim: int = 2048, mode: str = "osc", seed: int = 0) -> None:
        self.dim = int(dim)
        self.mode = mode.lower()
        self.seed = int(seed)
        self.n_bins = self.dim // 2 + 1

        rng = np.random.default_rng(seed)
        byte_vecs = np.stack(
            [_deterministic_unitary_np(self.dim, seed + 100 + i) for i in range(256)],
            axis=0,
        )
        self.byte_ffts = np.fft.rfft(byte_vecs, axis=-1)

        # Unitary role keys
        self.prefix_role_fft = np.fft.rfft(_deterministic_unitary_np(self.dim, seed + 1_001))
        self.root_role_fft = np.fft.rfft(_deterministic_unitary_np(self.dim, seed + 1_002))
        self.suffix_role_fft = np.fft.rfft(_deterministic_unitary_np(self.dim, seed + 1_003))

        # Deterministic unitary vectors for character n-grams (seeded via FNV-1a hash)
        self._ngram_fft_cache: dict[str, np.ndarray] = {}

        # Disjoint frequency-bin masks for OSC mode (strict subspace orthogonality)
        perm = rng.permutation(max(1, self.n_bins - 1)) + 1
        s1 = len(perm) // 3
        s2 = (2 * len(perm)) // 3
        self.osc_masks: dict[str, np.ndarray] = {
            "prefix": np.zeros(self.n_bins, dtype=np.float32),
            "root": np.zeros(self.n_bins, dtype=np.float32),
            "suffix": np.zeros(self.n_bins, dtype=np.float32),
        }
        self.osc_masks["prefix"][perm[:s1]] = 1.0
        self.osc_masks["root"][perm[s1:s2]] = 1.0
        self.osc_masks["suffix"][perm[s2:]] = 1.0
        self.osc_masks["root"][0] = 1.0

    @staticmethod
    def _stable_hash(text: str) -> int:
        h = 2166136261
        for b in text.encode("utf-8", errors="replace"):
            h ^= b
            h = (h * 16777619) & 0xFFFFFFFF
        return h

    def _ngram_fft(self, gram: str) -> np.ndarray:
        cached = self._ngram_fft_cache.get(gram)
        if cached is not None:
            return cached
        vec = _deterministic_unitary_np(self.dim, self.seed + 50_000 + self._stable_hash(gram))
        fft_v = np.fft.rfft(vec)
        if len(self._ngram_fft_cache) < 32768:
            self._ngram_fft_cache[gram] = fft_v
        return fft_v

    def filler_fft(self, text: str, typo_tolerant: bool = True) -> np.ndarray:
        """Encode a morpheme string in rfft space.

        Combines exact positional byte-folding with character bigram/trigram
        superposition when ``typo_tolerant=True`` so typos like ``runnnning``
        or stem variants like ``serial`` / ``serializ`` stay strongly aligned.
        """
        if not text:
            return np.zeros(self.n_bins, dtype=np.complex128)
        low = text.lower()
        raw = low.encode("utf-8", errors="replace")

        # Sequential position-shifted byte fold (exact identity component)
        exact = self.byte_ffts[raw[0]].copy()
        for pos, b in enumerate(raw[1:], start=1):
            exact *= np.roll(self.byte_ffts[b], pos)

        if not typo_tolerant or len(low) <= 2:
            return exact

        # Character 2-gram + 3-gram bundle for typo & stem tolerance
        padded = f"^{low}$"
        grams: list[str] = []
        for n in (2, 3):
            if len(padded) >= n:
                for i in range(len(padded) - n + 1):
                    grams.append(padded[i : i + n])
        if not grams:
            return exact

        gram_sum = np.zeros(self.n_bins, dtype=np.complex128)
        for g in grams:
            gram_sum += self._ngram_fft(g)
        gram_sum /= math.sqrt(len(grams))

        # Blend exact identity + n-gram bundle, normalized in time domain
        combined = 0.35 * exact + 0.65 * gram_sum
        vec = np.fft.irfft(combined, n=self.dim).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return np.fft.rfft(vec)

    def slot_fft(self, role: str, text: str, typo_tolerant: bool = True) -> np.ndarray:
        if not text:
            return np.zeros(self.n_bins, dtype=np.complex128)
        role_fft = getattr(self, f"{role}_role_fft")
        spec = role_fft * self.filler_fft(text, typo_tolerant=typo_tolerant)
        if self.mode == "osc":
            spec = spec * self.osc_masks[role]
        return spec

    def encode_word(self, word: str) -> np.ndarray:
        p, r, s = segment(word)
        if not p and not r and not s:
            r = word
        spec = np.zeros(self.n_bins, dtype=np.complex128)
        if p:
            # Affix identity stays sharp (typo_tolerant=False) for crisp affix filtering
            spec += self.slot_fft("prefix", p, typo_tolerant=False)
        if r:
            spec += self.slot_fft("root", r, typo_tolerant=True)
        if s:
            spec += self.slot_fft("suffix", s, typo_tolerant=False)

        vec = np.fft.irfft(spec, n=self.dim).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        return (vec / norm).astype(np.float32) if norm > 0.0 else self.byte_ffts[0].real.astype(np.float32)

    def encode_text(self, text: str) -> np.ndarray:
        """Encode a single word or multi-token document/identifier."""
        tokens = _split_identifier_or_text(text)
        if len(tokens) <= 1:
            return self.encode_word(tokens[0] if tokens else text)
        acc = np.zeros(self.dim, dtype=np.float32)
        for tok in tokens:
            acc += self.encode_word(tok)
        norm = float(np.linalg.norm(acc))
        return (acc / norm).astype(np.float32) if norm > 0.0 else self.encode_word(text)


# ---------------------------------------------------------------------------
# 4-bit qFHRR-compatible packed storage helpers (dim // 2 bytes per vector)
# ---------------------------------------------------------------------------

def _pack_q4(vecs: np.ndarray) -> np.ndarray:
    """Pack ``(N, dim)`` normalized float32 vectors into ``(N, dim // 2)`` uint8."""
    v = np.asarray(vecs, dtype=np.float32)
    dim = v.shape[-1]
    if dim % 2 != 0:
        raise ValueError(f"4-bit packing requires even dim, got {dim}")
    z = v * math.sqrt(dim)
    q = np.clip(np.rint((z - _Q4_MIN) / _Q4_STEP), 0, 15).astype(np.uint8)
    lo = q[..., 0::2]
    hi = q[..., 1::2]
    return (lo | (hi << 4)).astype(np.uint8)


def _unpack_q4(packed: np.ndarray) -> np.ndarray:
    """Dequantize ``(N, dim // 2)`` uint8 back to L2-normalized ``(N, dim)`` float32."""
    n, half = packed.shape
    dim = half * 2
    out = np.empty((n, dim), dtype=np.float32)
    out[:, 0::2] = _Q4_LO_LEVELS[packed]
    out[:, 1::2] = _Q4_HI_LEVELS[packed]
    return _normalize_rows(out)


def _lut_cosine_q4(packed: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Fast LUT cosine similarity between ``packed (N, dim//2)`` and ``query (dim,)``."""
    n, half = packed.shape
    if n == 0:
        return np.zeros((0,), dtype=np.float32)
    dim = half * 2
    q = np.asarray(query, dtype=np.float32)
    q_norm = float(np.linalg.norm(q))
    if q_norm <= 1e-12:
        return np.zeros((n,), dtype=np.float32)
    q = q / q_norm

    from ._native import HAS_NATIVE, native_int4_affine_batch_sim

    if HAS_NATIVE:
        return native_int4_affine_batch_sim(q, packed, dim=dim)

    # Build (half, 256) float32 lookup table: lut[j, b] = q[2j]*lo(b) + q[2j+1]*hi(b)
    q_even = q[0::2, None]
    q_odd = q[1::2, None]
    lut = q_even * _Q4_LO_LEVELS[None, :] + q_odd * _Q4_HI_LEVELS[None, :]  # (half, 256)

    cols = np.arange(half, dtype=np.intp)[None, :]
    dots = lut[cols, packed].sum(axis=1)
    # Approximate unit-sphere scaling by sqrt(dim)
    return (dots / math.sqrt(dim)).astype(np.float32)


def _try_qfhr_module() -> Any | None:
    try:
        from . import qfhr  # type: ignore[attr-defined]

        return qfhr
    except Exception:
        return None


# ---------------------------------------------------------------------------
# MorphIndex
# ---------------------------------------------------------------------------

class MorphIndex:
    """Zero-GPU compositional, typo-tolerant & 4-bit qFHRR vector search index."""

    def __init__(
        self,
        tokenizer: Any | None = None,
        dim: int = 2048,
        mode: str = "osc",
        quantize_bits: int | None = None,
        backend: str = "numpy",
        seed: int = 0,
    ) -> None:
        if quantize_bits not in (None, 4, 16, 32):
            raise ValueError(f"quantize_bits must be None, 4, 16, or 32; got {quantize_bits}")
        self.dim = int(getattr(tokenizer, "dim", dim))
        self.mode = mode.lower()
        self.quantize_bits = quantize_bits
        self.backend = backend
        self.seed = int(seed)
        self.tokenizer = tokenizer

        self._encoder = _OSCIndexEncoder(dim=self.dim, mode=self.mode, seed=self.seed)
        self._qfhr = _try_qfhr_module() if quantize_bits == 4 else None

        self.items: list[str] = []
        self.metadata: list[dict[str, Any] | None] = []
        self._vectors: np.ndarray | None = None
        self._packed: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.items)

    @property
    def memory_bytes(self) -> int:
        """Exact vector storage footprint in bytes."""
        if self._packed is not None:
            return int(self._packed.nbytes)
        if self._vectors is not None:
            return int(self._vectors.nbytes)
        return 0

    def _encode_item(self, text: str) -> np.ndarray:
        return self._encoder.encode_text(text)

    def add(
        self,
        items: str | Sequence[str],
        metadata: dict[str, Any] | Sequence[dict[str, Any] | None] | None = None,
    ) -> "MorphIndex":
        """Index a single string or a sequence of strings/documents/identifiers."""
        if isinstance(items, str):
            item_list = [items]
            meta_list = [metadata] if not isinstance(metadata, (list, tuple)) else list(metadata)
        else:
            item_list = list(items)
            if metadata is None:
                meta_list = [None] * len(item_list)
            else:
                meta_list = list(metadata)  # type: ignore[arg-type]

        if not item_list:
            return self
        if len(meta_list) != len(item_list):
            raise ValueError("metadata length must match items length")

        vecs = np.stack([self._encode_item(it) for it in item_list], axis=0)
        vecs = _normalize_rows(vecs)

        self.items.extend(item_list)
        self.metadata.extend(meta_list)

        if self.quantize_bits == 4:
            packed_new = _pack_q4(vecs)
            self._packed = (
                packed_new
                if self._packed is None
                else np.concatenate([self._packed, packed_new], axis=0)
            )
        else:
            store_dtype = np.float16 if self.quantize_bits == 16 else np.float32
            vecs_typed = vecs.astype(store_dtype)
            self._vectors = (
                vecs_typed
                if self._vectors is None
                else np.concatenate([self._vectors, vecs_typed], axis=0)
            )
        return self

    add_texts = add
    add_many = add

    def _score_vector(self, query_vec: np.ndarray) -> np.ndarray:
        if len(self.items) == 0:
            return np.zeros((0,), dtype=np.float32)
        q = _normalize_rows(query_vec.reshape(1, -1))[0]
        if self.quantize_bits == 4:
            assert self._packed is not None
            return _lut_cosine_q4(self._packed, q)
        assert self._vectors is not None
        mat = self._vectors.astype(np.float32, copy=False)
        return (mat @ q).astype(np.float32)

    def _subspace_scores(
        self,
        probe_vec: np.ndarray,
        slot_mask: np.ndarray | None,
        top_k: int,
    ) -> np.ndarray:
        """Score index against a role-isolated probe, normalizing within the OSC slot."""
        raw_scores = self._score_vector(probe_vec)
        if slot_mask is None or len(self.items) == 0 or self.mode != "osc":
            return raw_scores

        # Re-normalize top candidates within the queried OSC frequency subspace
        cand_k = min(len(self.items), max(64, top_k * 12))
        cand_idx = np.argpartition(-raw_scores, cand_k - 1)[:cand_k]

        if self.quantize_bits == 4:
            assert self._packed is not None
            cand_vecs = _unpack_q4(self._packed[cand_idx])
        else:
            assert self._vectors is not None
            cand_vecs = self._vectors[cand_idx].astype(np.float32)

        cand_spec = np.fft.rfft(cand_vecs, axis=-1) * slot_mask[None, :]
        cand_slot = np.fft.irfft(cand_spec, n=self.dim, axis=-1).astype(np.float32)
        slot_norms = np.linalg.norm(cand_slot, axis=-1)

        probe_norm = _normalize_rows(probe_vec.reshape(1, -1))[0]
        dots = cand_slot @ probe_norm
        # Avoid dividing tiny noise slots up to 1.0; require meaningful energy in slot
        valid = slot_norms > 0.10
        sub_cos = np.where(valid, dots / np.maximum(slot_norms, 1e-8), raw_scores[cand_idx])

        out = raw_scores.copy()
        out[cand_idx] = sub_cos.astype(np.float32)
        return out

    def _top_k_results(self, scores: np.ndarray, top_k: int) -> list[SearchResult]:
        n = len(self.items)
        if n == 0 or top_k <= 0:
            return []
        k = min(int(top_k), n)
        top_idx = np.argpartition(-scores, k - 1)[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        return [
            SearchResult(
                index=int(i),
                text=self.items[int(i)],
                score=float(scores[int(i)]),
                metadata=self.metadata[int(i)],
            )
            for i in top_idx
        ]

    def search(self, query: str, top_k: int = 10) -> list[SearchResult]:
        """Compositional + typo-tolerant semantic-morphological search."""
        q_vec = self._encode_item(query)
        scores = self._score_vector(q_vec)
        return self._top_k_results(scores, top_k)

    def search_by_root(
        self,
        root_or_word: str,
        top_k: int = 10,
        is_root: bool = False,
    ) -> list[SearchResult]:
        """Unbind the root subspace and retrieve the entire morphological family."""
        if is_root:
            root = root_or_word.strip().lower()
        else:
            _, r, _ = segment(root_or_word)
            root = r or root_or_word.strip().lower()

        spec = self._encoder.slot_fft("root", root, typo_tolerant=True)
        probe = np.fft.irfft(spec, n=self.dim).astype(np.float32)
        probe = _normalize_rows(probe.reshape(1, -1))[0]
        mask = self._encoder.osc_masks["root"] if self.mode == "osc" else None
        scores = self._subspace_scores(probe, mask, top_k=top_k)
        return self._top_k_results(scores, top_k)

    def search_by_affix(
        self,
        prefix: str | None = None,
        suffix: str | None = None,
        top_k: int = 10,
    ) -> list[SearchResult]:
        """Unbind prefix/suffix subspaces to retrieve words sharing a derivational role."""
        if not prefix and not suffix:
            raise ValueError("search_by_affix requires at least one of prefix or suffix")

        spec = np.zeros(self._encoder.n_bins, dtype=np.complex128)
        mask = np.zeros(self._encoder.n_bins, dtype=np.float32)
        if prefix:
            spec += self._encoder.slot_fft("prefix", prefix.strip().lower(), typo_tolerant=False)
            mask += self._encoder.osc_masks["prefix"]
        if suffix:
            spec += self._encoder.slot_fft("suffix", suffix.strip().lower(), typo_tolerant=False)
            mask += self._encoder.osc_masks["suffix"]

        probe = np.fft.irfft(spec, n=self.dim).astype(np.float32)
        probe = _normalize_rows(probe.reshape(1, -1))[0]
        scores = self._subspace_scores(
            probe, mask if self.mode == "osc" else None, top_k=top_k
        )
        return self._top_k_results(scores, top_k)

    def search_analogy(
        self,
        base_word: str,
        set_prefix: str | None = None,
        set_suffix: str | None = None,
        strip_affixes: bool = False,
        top_k: int = 10,
    ) -> list[SearchResult]:
        """Perform algebraic vector surgery on ``base_word`` and search nearest matches."""
        vec = self._encoder.encode_word(base_word)
        spec = np.fft.rfft(vec)

        if self.mode == "osc":
            keep_mask = np.ones(self._encoder.n_bins, dtype=np.float32)
            if strip_affixes or set_prefix is not None:
                keep_mask *= 1.0 - self._encoder.osc_masks["prefix"]
            if strip_affixes or set_suffix is not None:
                keep_mask *= 1.0 - self._encoder.osc_masks["suffix"]
            spec = spec * keep_mask
        else:
            p, _, s = segment(base_word)
            if (strip_affixes or set_prefix is not None) and p:
                spec = spec - self._encoder.slot_fft("prefix", p, typo_tolerant=False)
            if (strip_affixes or set_suffix is not None) and s:
                spec = spec - self._encoder.slot_fft("suffix", s, typo_tolerant=False)

        if set_prefix:
            spec = spec + self._encoder.slot_fft("prefix", set_prefix.strip().lower(), typo_tolerant=False)
        if set_suffix:
            spec = spec + self._encoder.slot_fft("suffix", set_suffix.strip().lower(), typo_tolerant=False)

        edited = np.fft.irfft(spec, n=self.dim).astype(np.float32)
        edited = _normalize_rows(edited.reshape(1, -1))[0]
        scores = self._score_vector(edited)
        return self._top_k_results(scores, top_k)

    def save(self, path: str | Path) -> Path:
        """Persist index arrays, items, and config to a compact ``.npz`` file."""
        out_path = Path(path)
        if out_path.suffix != ".npz":
            out_path = out_path.with_suffix(".npz")

        config = {
            "dim": self.dim,
            "mode": self.mode,
            "quantize_bits": self.quantize_bits,
            "backend": self.backend,
            "seed": self.seed,
        }
        payload: dict[str, Any] = {
            "config_json": np.array(json.dumps(config)),
            "items_json": np.array(json.dumps(self.items)),
            "metadata_json": np.array(json.dumps(self.metadata)),
        }
        if self._packed is not None:
            payload["packed"] = self._packed
        if self._vectors is not None:
            payload["vectors"] = self._vectors

        np.savez_compressed(out_path, **payload)
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> "MorphIndex":
        """Load a ``MorphIndex`` previously saved with ``save()``."""
        in_path = Path(path)
        if not in_path.exists() and in_path.suffix != ".npz":
            in_path = in_path.with_suffix(".npz")

        with np.load(in_path, allow_pickle=False) as data:
            config = json.loads(str(data["config_json"].item()))
            items = json.loads(str(data["items_json"].item()))
            metadata = json.loads(str(data["metadata_json"].item()))

            idx = cls(
                dim=int(config["dim"]),
                mode=str(config["mode"]),
                quantize_bits=config["quantize_bits"],
                backend=str(config.get("backend", "numpy")),
                seed=int(config.get("seed", 0)),
            )
            idx.items = list(items)
            idx.metadata = list(metadata)
            if "packed" in data:
                idx._packed = data["packed"].copy()
            if "vectors" in data:
                idx._vectors = data["vectors"].copy()
        return idx


__all__ = [
    "MorphIndex",
    "SearchResult",
]
