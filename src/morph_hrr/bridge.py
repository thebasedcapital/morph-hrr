"""Pretrained LLM embedding bridge: GGUF/Safetensors loaders, zero-shot OOV synthesis, and table compression.

Solves the pretrained-model integration gap by bridging MorphHRR's compositional
vector space with real pretrained LLM embedding spaces (SmolLM2, Qwen3, Llama, etc.):
- Zero-dependency ``load_gguf_vocab`` (GGUF v2/v3 metadata parser)
- Zero-dependency ``load_safetensors_embeddings`` (BF16/F16/F32 loader)
- ``PretrainedEmbeddingBridge``:
  - Closed-form Ridge regression (or optional 2-layer PyTorch residual MLP)
  - Zero-shot OOV / typo / novel-word synthesis (``synthesize``)
  - Anchor-boosted morphological delta transfer (``synthesize_with_anchor`` / ``synthesize_hybrid``)
  - High-ratio embedding table compression (``compress_table``) keeping exact
    top-K frequent rows and replacing the remaining tail with the compact HRR
    projection (+ optional low-rank INT8 SVD residual).
"""
from __future__ import annotations

import json
import mmap
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .morphemes import segment

# ---------------------------------------------------------------------------
# Zero-dependency GGUF v2/v3 vocabulary loader
# ---------------------------------------------------------------------------

_GGUF_TYPE_SIZES: dict[int, tuple[str, int]] = {
    0: ("<B", 1),   # UINT8
    1: ("<b", 1),   # INT8
    2: ("<H", 2),   # UINT16
    3: ("<h", 2),   # INT16
    4: ("<I", 4),   # UINT32
    5: ("<i", 4),   # INT32
    6: ("<f", 4),   # FLOAT32
    7: ("<?", 1),   # BOOL
    10: ("<Q", 8),  # UINT64
    11: ("<q", 8),  # INT64
    12: ("<d", 8),  # FLOAT64
}


def _read_gguf_str(f: Any) -> str:
    (length,) = struct.unpack("<Q", f.read(8))
    return f.read(length).decode("utf-8", errors="replace")


def _skip_gguf_str(f: Any) -> None:
    (length,) = struct.unpack("<Q", f.read(8))
    f.seek(length, 1)


def _read_gguf_value(f: Any, vtype: int) -> Any:
    if vtype == 8:
        return _read_gguf_str(f)
    if vtype == 9:
        etype, length = struct.unpack("<IQ", f.read(12))
        if etype in _GGUF_TYPE_SIZES:
            fmt, sz = _GGUF_TYPE_SIZES[etype]
            raw = f.read(sz * length)
            return [val[0] for val in struct.iter_unpack(fmt, raw)]
        return [_read_gguf_value(f, etype) for _ in range(length)]
    if vtype in _GGUF_TYPE_SIZES:
        fmt, sz = _GGUF_TYPE_SIZES[vtype]
        return struct.unpack(fmt, f.read(sz))[0]
    raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def _skip_gguf_value(f: Any, vtype: int) -> None:
    if vtype == 8:
        _skip_gguf_str(f)
        return
    if vtype == 9:
        etype, length = struct.unpack("<IQ", f.read(12))
        if etype in _GGUF_TYPE_SIZES:
            _, sz = _GGUF_TYPE_SIZES[etype]
            f.seek(sz * length, 1)
        else:
            for _ in range(length):
                _skip_gguf_value(f, etype)
        return
    if vtype in _GGUF_TYPE_SIZES:
        _, sz = _GGUF_TYPE_SIZES[vtype]
        f.seek(sz, 1)
        return
    raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def load_gguf_vocab(gguf_path: str | Path) -> list[str]:
    """Extract ``tokenizer.ggml.tokens`` from a GGUF v2/v3 file with zero extra deps."""
    path = Path(gguf_path)
    with path.open("rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file ({path}): magic={magic!r}")
        version, _tensor_count, kv_count = struct.unpack("<IQQ", f.read(20))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} in {path}; expected 2 or 3.")

        for _ in range(kv_count):
            key = _read_gguf_str(f)
            (vtype,) = struct.unpack("<I", f.read(4))
            if key == "tokenizer.ggml.tokens":
                tokens = _read_gguf_value(f, vtype)
                if not isinstance(tokens, list):
                    raise ValueError(f"Expected list for tokenizer.ggml.tokens, got {type(tokens)}")
                return [str(t) for t in tokens]
            _skip_gguf_value(f, vtype)

    raise KeyError(f"'tokenizer.ggml.tokens' metadata key not found in {path}")


# ---------------------------------------------------------------------------
# Zero-dependency Safetensors embedding loader (BF16 / F16 / F32 / F64)
# ---------------------------------------------------------------------------

def load_safetensors_embeddings(
    safetensors_path: str | Path,
    tensor_name: str = "model.embed_tokens.weight",
) -> np.ndarray:
    """Load an embedding matrix from a ``.safetensors`` file as ``float32`` NumPy array."""
    path = Path(safetensors_path)
    with path.open("rb") as f:
        (header_len,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(header_len).decode("utf-8"))
        data_base = 8 + header_len

        if tensor_name not in header:
            candidates = [k for k in header if k != "__metadata__" and "embed" in k.lower()]
            raise KeyError(
                f"Tensor {tensor_name!r} not found in {path}. "
                f"Embedding-like tensors: {candidates[:10]}"
            )

        meta = header[tensor_name]
        dtype_str = str(meta["dtype"]).upper()
        shape = tuple(int(s) for s in meta["shape"])
        start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        nbytes = end - start

        f.seek(data_base + start)
        raw = f.read(nbytes)

    if dtype_str == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16)
        u32 = u16.astype(np.uint32) << 16
        arr = u32.view(np.float32).reshape(shape).copy()
        return arr
    if dtype_str == "F16":
        return np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
    if dtype_str == "F32":
        return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
    if dtype_str == "F64":
        return np.frombuffer(raw, dtype=np.float64).reshape(shape).astype(np.float32)
    raise ValueError(f"Unsupported safetensors dtype {dtype_str!r} for {tensor_name!r}")


# ---------------------------------------------------------------------------
# Fast Vectorized MorphHRR Token Feature Encoder (handles BPE/SPM markers)
# ---------------------------------------------------------------------------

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


def _parse_vocab_token(token: str) -> tuple[str, bool, bool, bool, bool]:
    """Extract cleaned surface text and BPE/SPM surface flags."""
    has_space = token.startswith(("Ġ", "▁", " "))
    stripped = token.lstrip("Ġ▁ ")
    if not stripped:
        stripped = token
    is_special = len(token) >= 3 and token.startswith("<") and token.endswith(">")
    is_cap = len(stripped) > 0 and stripped[0].isupper()
    is_upper = len(stripped) > 1 and stripped.isupper()
    return stripped, has_space, is_special, is_cap, is_upper


class _FastBatchMorphEncoder:
    """Vectorized MorphHRR / OSC token encoder for 50K–200K vocabularies."""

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

        self.prefix_role_fft = np.fft.rfft(_deterministic_unitary_np(self.dim, seed + 1_001))
        self.root_role_fft = np.fft.rfft(_deterministic_unitary_np(self.dim, seed + 1_002))
        self.suffix_role_fft = np.fft.rfft(_deterministic_unitary_np(self.dim, seed + 1_003))

        # Surface-feature unitary markers (space, special, capitalized, all-caps)
        self.space_vec = _deterministic_unitary_np(self.dim, seed + 2_001)
        self.special_vec = _deterministic_unitary_np(self.dim, seed + 2_002)
        self.cap_vec = _deterministic_unitary_np(self.dim, seed + 2_003)
        self.upper_vec = _deterministic_unitary_np(self.dim, seed + 2_004)

        perm = rng.permutation(max(1, self.n_bins - 1)) + 1
        s1 = len(perm) // 3
        s2 = (2 * len(perm)) // 3
        self.osc_masks = {
            "prefix": np.zeros(self.n_bins, dtype=np.float32),
            "root": np.zeros(self.n_bins, dtype=np.float32),
            "suffix": np.zeros(self.n_bins, dtype=np.float32),
        }
        self.osc_masks["prefix"][perm[:s1]] = 1.0
        self.osc_masks["root"][perm[s1:s2]] = 1.0
        self.osc_masks["suffix"][perm[s2:]] = 1.0
        self.osc_masks["root"][0] = 1.0

    def _batch_bytes_fft(self, strings: list[str], include_ngrams: bool = False) -> np.ndarray:
        """Vectorized byte-folding (plus optional char 2/3-gram bundle) in rfft space."""
        n = len(strings)
        out = np.zeros((n, self.n_bins), dtype=np.complex128)
        by_len: dict[int, list[tuple[int, bytes]]] = {}
        for idx, s in enumerate(strings):
            if not s:
                continue
            b = s.encode("utf-8", errors="replace")
            by_len.setdefault(len(b), []).append((idx, b))

        for length, items in by_len.items():
            indices = np.array([it[0] for it in items], dtype=np.int64)
            byte_mat = np.frombuffer(
                b"".join(it[1] for it in items), dtype=np.uint8
            ).reshape(len(items), length)
            acc = self.byte_ffts[byte_mat[:, 0]].copy()
            for pos in range(1, length):
                acc *= np.roll(self.byte_ffts[byte_mat[:, pos]], pos, axis=-1)

            if include_ngrams and length >= 2:
                gram_sum = np.zeros_like(acc)
                count = 0
                for pos in range(length - 1):
                    gram_sum += self.byte_ffts[byte_mat[:, pos]] * np.roll(
                        self.byte_ffts[byte_mat[:, pos + 1]], 1, axis=-1
                    )
                    count += 1
                if length >= 3:
                    for pos in range(length - 2):
                        gram_sum += (
                            self.byte_ffts[byte_mat[:, pos]]
                            * np.roll(self.byte_ffts[byte_mat[:, pos + 1]], 1, axis=-1)
                            * np.roll(self.byte_ffts[byte_mat[:, pos + 2]], 2, axis=-1)
                        )
                        count += 1
                if count > 0:
                    acc = 0.55 * acc + (0.45 / np.sqrt(float(count))) * gram_sum

            out[indices] = acc
        return out

    def encode_batch(self, tokens: Sequence[str]) -> np.ndarray:
        """Encode an arbitrary list of tokens into L2-normalized ``(N, dim)`` float32 array."""
        n = len(tokens)
        if n == 0:
            return np.zeros((0, self.dim), dtype=np.float32)

        parsed = [_parse_vocab_token(t) for t in tokens]
        prefixes: list[str] = []
        roots: list[str] = []
        suffixes: list[str] = []
        space_flags = np.zeros((n, 1), dtype=np.float32)
        special_flags = np.zeros((n, 1), dtype=np.float32)
        cap_flags = np.zeros((n, 1), dtype=np.float32)
        upper_flags = np.zeros((n, 1), dtype=np.float32)

        seg_cache: dict[str, tuple[str, str, str]] = {}
        for i, (clean, has_sp, is_spec, is_cap, is_up) in enumerate(parsed):
            space_flags[i, 0] = 1.0 if has_sp else -0.25
            special_flags[i, 0] = 1.0 if is_spec else 0.0
            cap_flags[i, 0] = 1.0 if is_cap else 0.0
            upper_flags[i, 0] = 1.0 if is_up else 0.0

            if is_spec:
                prefixes.append("")
                roots.append(clean)
                suffixes.append("")
                continue

            seg = seg_cache.get(clean)
            if seg is None:
                seg = segment(clean)
                if not seg[0] and not seg[1] and not seg[2]:
                    seg = ("", clean, "")
                seg_cache[clean] = seg
            p, r, s = seg
            prefixes.append(p)
            roots.append(r)
            suffixes.append(s)

        # Deduplicate strings before computing byte FFTs
        uniq_p = list(dict.fromkeys(prefixes))
        uniq_r = list(dict.fromkeys(roots))
        uniq_s = list(dict.fromkeys(suffixes))
        p_map = {s: i for i, s in enumerate(uniq_p)}
        r_map = {s: i for i, s in enumerate(uniq_r)}
        s_map = {s: i for i, s in enumerate(uniq_s)}

        p_ffts = self._batch_bytes_fft(uniq_p, include_ngrams=False) * self.prefix_role_fft
        r_ffts = self._batch_bytes_fft(uniq_r, include_ngrams=True) * self.root_role_fft
        s_ffts = self._batch_bytes_fft(uniq_s, include_ngrams=False) * self.suffix_role_fft

        if self.mode == "osc":
            p_ffts = p_ffts * self.osc_masks["prefix"]
            r_ffts = r_ffts * self.osc_masks["root"]
            s_ffts = s_ffts * self.osc_masks["suffix"]

        p_idx = np.array([p_map[p] for p in prefixes], dtype=np.int64)
        r_idx = np.array([r_map[r] for r in roots], dtype=np.int64)
        s_idx = np.array([s_map[s] for s in suffixes], dtype=np.int64)

        total_spec = p_ffts[p_idx] + r_ffts[r_idx] + s_ffts[s_idx]
        vecs = np.fft.irfft(total_spec, n=self.dim, axis=-1).astype(np.float32)

        # Fold subtle BPE/surface flags so "Ġapple", "Apple", "<|endoftext|>" remain distinguishable
        vecs += 0.15 * space_flags * self.space_vec
        vecs += 0.35 * special_flags * self.special_vec
        vecs += 0.12 * cap_flags * self.cap_vec
        vecs += 0.12 * upper_flags * self.upper_vec

        norms = np.linalg.norm(vecs, axis=-1, keepdims=True)
        vecs /= np.maximum(norms, 1e-8)
        return vecs


# ---------------------------------------------------------------------------
# Compressed Embedding Table Container
# ---------------------------------------------------------------------------

@dataclass
class CompressedEmbeddingTable:
    """Compact hybrid embedding table: exact top-K rows + MorphHRR tail synthesis."""

    keep_top_k: int
    top_embeddings: np.ndarray        # (K, d_model), float16
    top_indices: np.ndarray           # (K,)
    bridge: "PretrainedEmbeddingBridge"
    vocab_size: int
    d_model: int
    tokens: list[str]
    token_to_id: dict[str, int]
    residual_u: np.ndarray | None = None       # (N_tail, r) int8
    residual_u_scale: np.ndarray | None = None # (N_tail, 1) float16
    residual_vt: np.ndarray | None = None      # (r, d_model) float16
    tail_id_to_pos: dict[int, int] | None = None

    def lookup(self, token_or_id: str | int) -> np.ndarray:
        """Return embedding for a token ID, in-vocab token, or arbitrary OOV string."""
        if isinstance(token_or_id, int):
            idx = token_or_id
            if idx < self.keep_top_k:
                return self.top_embeddings[idx].astype(np.float32)
            tok = self.tokens[idx]
            vec = self.bridge.synthesize(tok)
            if (
                self.residual_u is not None
                and self.residual_u_scale is not None
                and self.residual_vt is not None
                and self.tail_id_to_pos is not None
            ):
                pos = self.tail_id_to_pos.get(idx)
                if pos is not None:
                    res = (
                        self.residual_u[pos].astype(np.float32)
                        * float(self.residual_u_scale[pos, 0])
                    ) @ self.residual_vt.astype(np.float32)
                    vec = vec + res
            return vec

        idx = self.token_to_id.get(token_or_id)
        if idx is not None:
            return self.lookup(idx)
        return self.bridge.synthesize(token_or_id)

    def reconstruct_tail(self, tail_tokens: Sequence[str] | None = None) -> np.ndarray:
        """Reconstruct all tail embeddings ``[keep_top_k:]`` in float32."""
        toks = self.tokens[self.keep_top_k :] if tail_tokens is None else list(tail_tokens)
        pred = self.bridge.synthesize_batch(toks)
        if (
            self.residual_u is not None
            and self.residual_u_scale is not None
            and self.residual_vt is not None
        ):
            res = (
                self.residual_u.astype(np.float32) * self.residual_u_scale.astype(np.float32)
            ) @ self.residual_vt.astype(np.float32)
            pred = pred + res
        return pred

    def compressed_bytes(self) -> int:
        total = int(self.top_embeddings.nbytes)
        if self.bridge._mlp is not None:
            total += int(sum(p.numel() * 2 for p in self.bridge._mlp.parameters()))
        else:
            if self.bridge.W is not None:
                # Store W in float16 for compact deployment
                total += int(self.bridge.W.size * 2)
            if self.bridge.mean_embedding is not None:
                total += int(self.bridge.mean_embedding.size * 2)
        if self.residual_u is not None:
            total += int(self.residual_u.nbytes)
        if self.residual_u_scale is not None:
            total += int(self.residual_u_scale.nbytes)
        if self.residual_vt is not None:
            total += int(self.residual_vt.nbytes)
        return total


# ---------------------------------------------------------------------------
# PretrainedEmbeddingBridge
# ---------------------------------------------------------------------------

class PretrainedEmbeddingBridge:
    """Cross-space bridge between MorphHRR vectors and pretrained LLM embeddings."""

    def __init__(
        self,
        tokenizer: Any | None = None,
        hrr_dim: int = 2048,
        mode: str = "osc",
        ridge_alpha: float = 1.0,
        residual_rank: int = 0,
        use_mlp: bool = False,
        seed: int = 0,
    ) -> None:
        self.hrr_dim = int(getattr(tokenizer, "dim", hrr_dim))
        self.mode = mode
        self.ridge_alpha = float(ridge_alpha)
        self.residual_rank = int(residual_rank)
        self.use_mlp = bool(use_mlp)
        self.seed = int(seed)

        self.tokenizer = tokenizer
        self._fast_encoder = _FastBatchMorphEncoder(dim=self.hrr_dim, mode=self.mode, seed=self.seed)

        self.W: np.ndarray | None = None
        self.mean_embedding: np.ndarray | None = None
        self.d_model: int | None = None
        self.tokens: list[str] = []
        self.token_to_id: dict[str, int] = {}
        self.clean_word_to_id: dict[str, int] = {}
        self.prefix_deltas: dict[str, np.ndarray] = {}
        self.suffix_deltas: dict[str, np.ndarray] = {}
        self._embeddings_ref: np.ndarray | None = None
        self._mlp: Any | None = None

    def encode_vocab_tokens(self, tokens: Sequence[str]) -> np.ndarray:
        """Encode vocabulary or OOV strings into ``(N, hrr_dim)`` MorphHRR vectors."""
        if self.tokenizer is not None and hasattr(self.tokenizer, "encode_batch"):
            try:
                return np.asarray(self.tokenizer.encode_batch(tokens), dtype=np.float32)
            except Exception:
                pass
        return self._fast_encoder.encode_batch(tokens)

    def _build_affix_deltas(self, tokens: Sequence[str], embeddings: np.ndarray) -> None:
        """Learn empirical pretrained embedding deltas for prefixes/suffixes from in-vocab pairs."""
        self.clean_word_to_id.clear()
        for idx, tok in enumerate(tokens):
            clean, has_sp, is_spec, _, _ = _parse_vocab_token(tok)
            if is_spec or not clean.isalpha():
                continue
            low = clean.lower()
            # Prefer space-prefixed lowercase surface forms as canonical word anchors
            prev = self.clean_word_to_id.get(low)
            if prev is None or (has_sp and clean == low):
                self.clean_word_to_id[low] = idx

        prefix_accum: dict[str, list[np.ndarray]] = {}
        suffix_accum: dict[str, list[np.ndarray]] = {}

        for idx, tok in enumerate(tokens):
            clean, _, is_spec, _, _ = _parse_vocab_token(tok)
            if is_spec or not clean.isalpha():
                continue
            p, r, s = segment(clean)
            if not r:
                continue
            if p and not s:
                base_id = self.clean_word_to_id.get(r)
                if base_id is not None and base_id != idx:
                    prefix_accum.setdefault(p, []).append(embeddings[idx] - embeddings[base_id])
            elif s and not p:
                base_id = self.clean_word_to_id.get(r)
                if base_id is not None and base_id != idx:
                    suffix_accum.setdefault(s, []).append(embeddings[idx] - embeddings[base_id])

        self.prefix_deltas = {
            p: np.mean(deltas, axis=0).astype(np.float32)
            for p, deltas in prefix_accum.items()
            if len(deltas) >= 2
        }
        self.suffix_deltas = {
            s: np.mean(deltas, axis=0).astype(np.float32)
            for s, deltas in suffix_accum.items()
            if len(deltas) >= 2
        }

    def _fit_mlp(
        self,
        X: np.ndarray,
        E: np.ndarray,
        epochs: int = 15,
        lr: float = 2e-3,
        batch_size: int = 1024,
    ) -> None:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        assert self.W is not None and self.mean_embedding is not None
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        d_model = E.shape[1]
        hidden = max(d_model, self.hrr_dim // 2)

        class _ResidualBridgeMLP(nn.Module):
            def __init__(self, in_dim: int, hid_dim: int, out_dim: int, w_init: np.ndarray, mean_init: np.ndarray):
                super().__init__()
                self.linear = nn.Linear(in_dim, out_dim, bias=True)
                with torch.no_grad():
                    self.linear.weight.copy_(torch.from_numpy(w_init.T))
                    self.linear.bias.copy_(torch.from_numpy(mean_init))
                self.mlp = nn.Sequential(
                    nn.LayerNorm(in_dim),
                    nn.Linear(in_dim, hid_dim),
                    nn.SiLU(),
                    nn.Linear(hid_dim, out_dim),
                )
                nn.init.zeros_(self.mlp[-1].weight)
                nn.init.zeros_(self.mlp[-1].bias)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.linear(x) + self.mlp(x)

        model = _ResidualBridgeMLP(self.hrr_dim, hidden, d_model, self.W, self.mean_embedding).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

        X_t = torch.from_numpy(X)
        E_t = torch.from_numpy(E)
        n = X.shape[0]
        rng = np.random.default_rng(self.seed)

        model.train()
        for _ in range(epochs):
            perm = torch.from_numpy(rng.permutation(n))
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                xb = X_t[idx].to(device)
                eb = E_t[idx].to(device)
                pred = model(xb)
                mse = F.mse_loss(pred, eb)
                cos = (1.0 - F.cosine_similarity(pred, eb, dim=-1)).mean()
                loss = mse + 0.5 * cos
                opt.zero_grad()
                loss.backward()
                opt.step()

        model.eval()
        self._mlp = model.cpu()

    def fit(
        self,
        tokens: Sequence[str],
        embeddings: np.ndarray,
        mask: np.ndarray | None = None,
        mlp_epochs: int = 15,
        mlp_lr: float = 2e-3,
        mlp_batch_size: int = 1024,
    ) -> "PretrainedEmbeddingBridge":
        """Fit the MorphHRR -> pretrained embedding projection on ``(tokens, embeddings)``."""
        emb = np.asarray(embeddings, dtype=np.float32)
        if len(tokens) != emb.shape[0]:
            raise ValueError(
                f"tokens length ({len(tokens)}) must match embeddings rows ({emb.shape[0]})"
            )

        if mask is not None:
            mask_arr = np.asarray(mask, dtype=bool)
            fit_tokens = [t for t, m in zip(tokens, mask_arr) if bool(m)]
            fit_emb = emb[mask_arr]
        else:
            fit_tokens = list(tokens)
            fit_emb = emb

        self.tokens = fit_tokens
        self.token_to_id = {t: i for i, t in enumerate(self.tokens)}
        self.d_model = int(emb.shape[1])
        self._embeddings_ref = fit_emb

        X = self.encode_vocab_tokens(fit_tokens)
        self.mean_embedding = fit_emb.mean(axis=0).astype(np.float32)
        E_centered = fit_emb - self.mean_embedding

        # Normal-equation Ridge regression: (X^T X + alpha I) W = X^T E_centered
        xtx = X.T @ X
        xtx[np.diag_indices_from(xtx)] += np.float32(self.ridge_alpha)
        xte = X.T @ E_centered
        self.W = np.linalg.solve(xtx, xte).astype(np.float32)

        self._build_affix_deltas(fit_tokens, fit_emb)

        if self.use_mlp:
            self._fit_mlp(X, fit_emb, epochs=mlp_epochs, lr=mlp_lr, batch_size=mlp_batch_size)
        else:
            self._mlp = None

        return self

    def synthesize_batch(self, words: Sequence[str]) -> np.ndarray:
        """Zero-shot synthesize pretrained-space embeddings for arbitrary words/OOVs."""
        if self.W is None or self.mean_embedding is None:
            raise RuntimeError("PretrainedEmbeddingBridge must be fit() before synthesize().")
        X = self.encode_vocab_tokens(words)
        if self._mlp is not None:
            import torch

            with torch.no_grad():
                return self._mlp(torch.from_numpy(X)).numpy().astype(np.float32)
        return (X @ self.W + self.mean_embedding).astype(np.float32)

    def synthesize(self, word: str) -> np.ndarray:
        """Zero-shot synthesize a single pretrained-space embedding for ``word``."""
        return self.synthesize_batch([word])[0]

    def synthesize_with_anchor(
        self,
        word: str,
        vocab_embeddings: np.ndarray | None = None,
        anchor_weight: float = 0.55,
    ) -> np.ndarray:
        """Anchor-boosted morphological synthesis with shrinkage toward zero-shot.

        If ``word``'s root exists in the pretrained vocabulary, starts from the
        exact pretrained root embedding, adds learned affix deltas (empirical
        affix delta when available, else projected MorphHRR delta), and applies
        norm-preserving convex shrinkage toward the zero-shot ``synthesize(word)``
        prediction. Falls back cleanly to zero-shot ``synthesize(word)`` when
        the root is OOV.
        """
        emb_table = vocab_embeddings if vocab_embeddings is not None else self._embeddings_ref
        if emb_table is None:
            return self.synthesize(word)

        clean, _, _, _, _ = _parse_vocab_token(word)
        p, r, s = segment(clean)
        root_key = (r or clean).lower()
        root_id = self.clean_word_to_id.get(root_key)
        if root_id is None:
            return self.synthesize(word)

        anchor_vec = np.asarray(emb_table[root_id], dtype=np.float32).copy()

        # Combine empirical affix delta (when available) or MorphHRR algebraic delta
        hrr_word = self.synthesize(word)
        hrr_root = self.synthesize(root_key)
        hrr_delta = hrr_word - hrr_root

        if p:
            anchor_vec += self.prefix_deltas[p] if p in self.prefix_deltas else 0.5 * hrr_delta
        if s:
            anchor_vec += self.suffix_deltas[s] if s in self.suffix_deltas else 0.5 * hrr_delta

        # Norm-preserving convex shrinkage on the hypersphere: keeps both
        # high mean cosine (when root drifts semantically) and sharp top-K
        # morphological neighborhood retrieval.
        a_norm = float(np.linalg.norm(anchor_vec))
        h_norm = float(np.linalg.norm(hrr_word))
        if a_norm > 1e-8 and h_norm > 1e-8:
            w_a = 0.80 if (not p and not s) else float(anchor_weight)
            blended = w_a * (anchor_vec / a_norm) + (1.0 - w_a) * (hrr_word / h_norm)
            b_norm = float(np.linalg.norm(blended))
            target_norm = w_a * a_norm + (1.0 - w_a) * h_norm
            return (blended * (target_norm / max(b_norm, 1e-8))).astype(np.float32)
        return anchor_vec.astype(np.float32)

    # Convenience alias
    synthesize_hybrid = synthesize_with_anchor

    def compress_table(
        self,
        tokens: Sequence[str],
        embeddings: np.ndarray,
        keep_top_k: int = 4096,
        residual_rank: int | None = None,
        eval_sample_size: int = 4096,
    ) -> dict[str, Any]:
        """Compress an embedding table by keeping exact top-K rows + MorphHRR tail synthesis.

        Returns a dict containing the ``CompressedEmbeddingTable`` under ``"table"``
        along with exact compression and reconstruction metrics.
        """
        emb = np.asarray(embeddings, dtype=np.float32)
        vocab_size, d_model = emb.shape
        k = min(int(keep_top_k), vocab_size)
        rank = self.residual_rank if residual_rank is None else int(residual_rank)

        if self.W is None or len(self.tokens) != vocab_size:
            self.fit(tokens, emb)

        top_embeddings = emb[:k].astype(np.float16)
        top_indices = np.arange(k, dtype=np.int32)

        tail_tokens = list(tokens[k:])
        tail_true = emb[k:]
        tail_pred = self.synthesize_batch(tail_tokens) if tail_tokens else np.zeros((0, d_model), dtype=np.float32)

        res_u_int8: np.ndarray | None = None
        res_u_scale: np.ndarray | None = None
        res_vt_f16: np.ndarray | None = None
        tail_id_to_pos: dict[int, int] | None = None

        if rank > 0 and len(tail_tokens) > rank:
            residual = tail_true - tail_pred
            # Fast randomized SVD (2 power iterations) for low-rank INT8 residual
            rng = np.random.default_rng(self.seed + 99)
            oversample = min(rank + 16, d_model)
            omega = rng.normal(size=(d_model, oversample)).astype(np.float32)
            y = residual @ omega
            for _ in range(2):
                q, _ = np.linalg.qr(y, mode="reduced")
                z = residual.T @ q
                qz, _ = np.linalg.qr(z, mode="reduced")
                y = residual @ qz
            q, _ = np.linalg.qr(y, mode="reduced")
            b = q.T @ residual
            ub, sb, vtb = np.linalg.svd(b, full_matrices=False)
            u_r = (q @ ub[:, :rank]) * sb[:rank]
            vt_r = vtb[:rank, :]

            row_max = np.maximum(np.max(np.abs(u_r), axis=1, keepdims=True), 1e-8)
            scale = row_max / 127.0
            res_u_int8 = np.clip(np.rint(u_r / scale), -127, 127).astype(np.int8)
            res_u_scale = scale.astype(np.float16)
            res_vt_f16 = vt_r.astype(np.float16)
            tail_id_to_pos = {idx: pos for pos, idx in enumerate(range(k, vocab_size))}

            tail_recon = tail_pred + (res_u_int8.astype(np.float32) * res_u_scale.astype(np.float32)) @ res_vt_f16.astype(np.float32)
        else:
            tail_recon = tail_pred

        table = CompressedEmbeddingTable(
            keep_top_k=k,
            top_embeddings=top_embeddings,
            top_indices=top_indices,
            bridge=self,
            vocab_size=vocab_size,
            d_model=d_model,
            tokens=list(tokens),
            token_to_id={t: i for i, t in enumerate(tokens)},
            residual_u=res_u_int8,
            residual_u_scale=res_u_scale,
            residual_vt=res_vt_f16,
            tail_id_to_pos=tail_id_to_pos,
        )

        # Evaluate tail reconstruction cosine & retrieval accuracy
        orig_bytes_fp32 = int(vocab_size * d_model * 4)
        orig_bytes_bf16 = int(vocab_size * d_model * 2)
        comp_bytes = table.compressed_bytes()

        if len(tail_tokens) > 0:
            t_norm = tail_true / np.maximum(np.linalg.norm(tail_true, axis=-1, keepdims=True), 1e-8)
            r_norm = tail_recon / np.maximum(np.linalg.norm(tail_recon, axis=-1, keepdims=True), 1e-8)
            cosines = np.sum(t_norm * r_norm, axis=-1)
            mean_cos = float(np.mean(cosines))
            median_cos = float(np.median(cosines))

            n_eval = min(int(eval_sample_size), len(tail_tokens))
            rng_eval = np.random.default_rng(self.seed + 123)
            eval_idx = rng_eval.choice(len(tail_tokens), size=n_eval, replace=False)
            sims = r_norm[eval_idx] @ t_norm.T  # (n_eval, n_tail)
            top10 = np.argpartition(-sims, kth=min(10, sims.shape[1] - 1), axis=1)[:, :10]
            # Exact sort within top-10 candidates
            top10_scores = np.take_along_axis(sims, top10, axis=1)
            order = np.argsort(-top10_scores, axis=1)
            top10_sorted = np.take_along_axis(top10, order, axis=1)

            top1_acc = float(np.mean(top10_sorted[:, 0] == eval_idx))
            top5_acc = float(np.mean(np.any(top10_sorted[:, :5] == eval_idx[:, None], axis=1)))
            top10_acc = float(np.mean(np.any(top10_sorted[:, :10] == eval_idx[:, None], axis=1)))
        else:
            mean_cos = median_cos = top1_acc = top5_acc = top10_acc = 1.0

        return {
            "table": table,
            "vocab_size": vocab_size,
            "d_model": d_model,
            "keep_top_k": k,
            "residual_rank": rank,
            "original_bytes_fp32": orig_bytes_fp32,
            "original_bytes_bf16": orig_bytes_bf16,
            "compressed_bytes": comp_bytes,
            "compression_ratio": orig_bytes_bf16 / max(comp_bytes, 1),
            "compression_ratio_vs_fp32": orig_bytes_fp32 / max(comp_bytes, 1),
            "compression_ratio_vs_bf16": orig_bytes_bf16 / max(comp_bytes, 1),
            "tail_mean_cosine": mean_cos,
            "tail_median_cosine": median_cos,
            "tail_top1_retrieval": top1_acc,
            "tail_top5_retrieval": top5_acc,
            "tail_top10_retrieval": top10_acc,
        }


__all__ = [
    "load_gguf_vocab",
    "load_safetensors_embeddings",
    "PretrainedEmbeddingBridge",
    "CompressedEmbeddingTable",
]
