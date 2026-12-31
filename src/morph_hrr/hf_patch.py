"""5-line drop-in HuggingFace OOV/typo healer & norm-matched compressed embedding adapter.

Works cleanly with any HuggingFace ``transformers`` ``PreTrainedModel`` (Llama,
Qwen2, Qwen3, SmolLM2, Gemma, Mistral) AND standalone with pure-PyTorch
``SmolLM2Model`` or any HF-compatible PyTorch ``nn.Module`` (zero hard
dependency on ``transformers``).

Provides:
- ``norm_match_embeddings(pred_emb, ref_norms)``: Rescales synthesized embedding
  rows to match reference L2 norms, preventing tied ``lm_head`` softmax collapse.
- ``MorphHRRHFEmbeddingWrapper``: Drop-in ``nn.Module`` wrapping an existing
  ``nn.Embedding`` or ``CompressedEmbeddingTable`` with norm-matched tail
  synthesis and ``.get_weight_matrix()`` for tied ``lm_head`` compatibility.
- ``patch_hf_model_oov(model, tokenizer, bridge, min_shatter_tokens=2, alpha=1.0)``:
  Reversible drop-in OOV/typo healer returning a ``PatchedModelHandle`` with
  ``.unpatch()``, ``.encode_healed_embeds(text)``, and ``.generate_healed(text)``.
"""
from __future__ import annotations

import inspect
import re
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

from .bridge import CompressedEmbeddingTable, PretrainedEmbeddingBridge, _parse_vocab_token
from .morphemes import segment, split_identifier

_SPAN_RE = re.compile(r" ?[A-Za-z_][A-Za-z0-9_]*| ?[0-9]+|\s+|[^\sA-Za-z0-9_]+")


# ---------------------------------------------------------------------------
# Norm-Matching Helpers
# ---------------------------------------------------------------------------


def norm_match_embeddings(
    pred_emb: torch.Tensor | np.ndarray,
    ref_norms: torch.Tensor | np.ndarray | float,
    eps: float = 1e-8,
) -> torch.Tensor | np.ndarray:
    """Match L2 norms of ``pred_emb`` rows to ``ref_norms``.

    Fixes tied-``lm_head`` softmax collapse caused by Ridge/bridge norm shrinkage
    or overshoot on synthesized tail embeddings.

    Parameters
    ----------
    pred_emb:
        Embedding vector ``(D,)`` or matrix ``(..., D)`` (NumPy array or PyTorch Tensor).
    ref_norms:
        Target L2 norm(s): scalar float, ``(N,)`` / ``(N, 1)`` per-row norms
        matching ``pred_emb.shape[:-1]``, or a 1D reference sample ``(M,)`` whose
        empirical mean norm is applied when ``M != N``.
    eps:
        Minimum norm clamp for numerical stability.
    """
    is_numpy = isinstance(pred_emb, np.ndarray)
    if is_numpy:
        pred_t = torch.from_numpy(np.asarray(pred_emb, dtype=np.float32))
    else:
        pred_t = pred_emb

    orig_dtype = pred_t.dtype
    pred_f = pred_t.float()
    cur_norms = pred_f.norm(dim=-1, keepdim=True).clamp(min=eps)

    if isinstance(ref_norms, (int, float)):
        target = torch.full_like(cur_norms, float(ref_norms))
    else:
        ref_t = (
            torch.from_numpy(np.asarray(ref_norms, dtype=np.float32))
            if isinstance(ref_norms, np.ndarray)
            else ref_norms.detach().float()
        ).to(device=pred_f.device)

        if ref_t.ndim == 0:
            target = torch.full_like(cur_norms, float(ref_t.item()))
        elif pred_f.ndim == 1:
            target = ref_t.mean().reshape(1)
        elif ref_t.shape == pred_f.shape[:-1]:
            target = ref_t.unsqueeze(-1)
        elif ref_t.shape == cur_norms.shape:
            target = ref_t
        elif ref_t.ndim == 1 and ref_t.shape[0] == pred_f.shape[0]:
            target = ref_t.view(-1, *([1] * (pred_f.ndim - 1)))
        else:
            target = torch.full_like(cur_norms, float(ref_t.mean().item()))

    matched = pred_f * (target / cur_norms)
    matched_out = matched.to(dtype=orig_dtype)
    if is_numpy:
        return matched_out.cpu().numpy().astype(np.float32, copy=False)
    return matched_out


def _build_freq_norm_profile(
    norms: torch.Tensor,
    start_idx: int,
    end_idx: int,
    num_buckets: int = 64,
) -> torch.Tensor:
    """Compute a compact per-frequency L2 norm profile over ``[start_idx, end_idx)``."""
    tail_len = max(0, end_idx - start_idx)
    if tail_len == 0:
        return torch.empty((0,), dtype=torch.float32)
    slice_norms = norms[start_idx:end_idx].detach().float().cpu()
    b = max(1, min(int(num_buckets), tail_len))
    chunks = torch.tensor_split(slice_norms, b)
    return torch.tensor([float(c.mean().item()) for c in chunks], dtype=torch.float32)


def _expand_freq_norm_profile(profile: torch.Tensor, length: int) -> torch.Tensor:
    """Expand a compact ``(B,)`` per-frequency norm profile to ``(length,)``."""
    if length <= 0:
        return torch.empty((0,), dtype=profile.dtype, device=profile.device)
    if profile.numel() == 0:
        return torch.ones((length,), dtype=profile.dtype, device=profile.device)
    if profile.numel() == 1:
        return profile.expand(length)
    # Smooth piecewise-linear interpolation across frequency rank buckets
    src_x = torch.linspace(0.0, float(length - 1), steps=profile.numel(), device=profile.device)
    dst_x = torch.arange(length, dtype=torch.float32, device=profile.device)
    idx_hi = torch.searchsorted(src_x, dst_x, right=True).clamp(1, profile.numel() - 1)
    idx_lo = idx_hi - 1
    denom = (src_x[idx_hi] - src_x[idx_lo]).clamp(min=1e-6)
    w = (dst_x - src_x[idx_lo]) / denom
    prof_f = profile.float()
    return prof_f[idx_lo] * (1.0 - w) + prof_f[idx_hi] * w


# ---------------------------------------------------------------------------
# MorphHRRHFEmbeddingWrapper
# ---------------------------------------------------------------------------


class MorphHRRHFEmbeddingWrapper(nn.Module):
    """Drop-in compressed embedding wrapper with norm-matched tail synthesis.

    Wraps either an existing ``nn.Embedding`` (plus ``PretrainedEmbeddingBridge``)
    or a ``CompressedEmbeddingTable``. Stores the top-K frequent head rows in
    compact precision and synthesizes tail rows on demand (or cached), matching
    each tail row's L2 norm to the empirical per-frequency norm profile of the
    original embedding table so tied ``lm_head`` logits do not collapse.
    """

    def __init__(
        self,
        embedding: nn.Embedding | CompressedEmbeddingTable,
        bridge: PretrainedEmbeddingBridge | None = None,
        keep_top_k: int = 4096,
        tokens: Sequence[str] | None = None,
        norm_match: bool = True,
        ref_norms: torch.Tensor | np.ndarray | Sequence[float] | None = None,
        norm_buckets: int = 64,
        dtype: torch.dtype | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        super().__init__()
        self.norm_match = bool(norm_match)
        self.norm_buckets = int(norm_buckets)

        if isinstance(embedding, CompressedEmbeddingTable):
            self.table: CompressedEmbeddingTable | None = embedding
            self.bridge = bridge if bridge is not None else embedding.bridge
            self.vocab_size = int(embedding.vocab_size)
            self.d_model = int(embedding.d_model)
            self.keep_top_k = min(int(embedding.keep_top_k), self.vocab_size)
            self.tokens = list(embedding.tokens)

            top_t = torch.from_numpy(embedding.top_embeddings.astype(np.float32))
            self._target_dtype = dtype if dtype is not None else torch.float32
            target_dev = torch.device(device) if device is not None else torch.device("cpu")
            top_t = top_t.to(dtype=self._target_dtype, device=target_dev)
            self.register_buffer("top_embeddings", top_t, persistent=True)

            if ref_norms is not None:
                rn = (
                    torch.as_tensor(ref_norms, dtype=torch.float32)
                    if not isinstance(ref_norms, torch.Tensor)
                    else ref_norms.detach().float()
                )
                if rn.numel() == self.vocab_size:
                    prof = _build_freq_norm_profile(
                        rn, self.keep_top_k, self.vocab_size, num_buckets=self.norm_buckets
                    )
                else:
                    prof = _build_freq_norm_profile(
                        rn.reshape(-1), 0, rn.numel(), num_buckets=self.norm_buckets
                    )
            else:
                # Estimate tail norm from the lowest-frequency quartile of top_embeddings
                top_norms = top_t.float().norm(dim=-1)
                tail_q_start = max(0, (3 * top_norms.numel()) // 4)
                est_norm = float(top_norms[tail_q_start:].mean().item()) if top_norms.numel() > 0 else 1.0
                prof = torch.tensor([est_norm], dtype=torch.float32)

            self.register_buffer("tail_norm_profile", prof.to(device=target_dev), persistent=True)
        elif isinstance(embedding, nn.Embedding):
            if bridge is None:
                raise ValueError("bridge is required when wrapping an nn.Embedding")
            self.table = None
            self.bridge = bridge
            w = embedding.weight.detach()
            self.vocab_size, self.d_model = int(w.shape[0]), int(w.shape[1])
            self.keep_top_k = min(int(keep_top_k), self.vocab_size)
            self._target_dtype = dtype if dtype is not None else w.dtype
            target_dev = torch.device(device) if device is not None else w.device

            if tokens is not None:
                if len(tokens) != self.vocab_size:
                    raise ValueError(
                        f"tokens length ({len(tokens)}) != vocab_size ({self.vocab_size})"
                    )
                self.tokens = list(tokens)
            elif len(bridge.tokens) == self.vocab_size:
                self.tokens = list(bridge.tokens)
            else:
                self.tokens = [f"tok_{i}" for i in range(self.vocab_size)]

            if bridge.W is None:
                bridge.fit(self.tokens, w.float().cpu().numpy())

            top_t = w[: self.keep_top_k].to(dtype=self._target_dtype, device=target_dev).clone()
            self.register_buffer("top_embeddings", top_t, persistent=True)

            if ref_norms is not None:
                rn = (
                    torch.as_tensor(ref_norms, dtype=torch.float32)
                    if not isinstance(ref_norms, torch.Tensor)
                    else ref_norms.detach().float()
                )
            else:
                rn = w.float().norm(dim=-1)

            if rn.numel() == self.vocab_size:
                prof = _build_freq_norm_profile(
                    rn, self.keep_top_k, self.vocab_size, num_buckets=self.norm_buckets
                )
            else:
                prof = _build_freq_norm_profile(
                    rn.reshape(-1), 0, rn.numel(), num_buckets=self.norm_buckets
                )
            self.register_buffer("tail_norm_profile", prof.to(device=target_dev), persistent=True)
        else:
            raise TypeError(
                f"Expected nn.Embedding or CompressedEmbeddingTable, got {type(embedding).__name__}"
            )

        self._tail_weight_cache: torch.Tensor | None = None
        self._full_weight_cache: torch.Tensor | None = None

    @property
    def num_embeddings(self) -> int:
        return self.vocab_size

    @property
    def embedding_dim(self) -> int:
        return self.d_model

    def _synthesize_tail_matrix(self) -> torch.Tensor:
        device = self.top_embeddings.device
        dtype = self.top_embeddings.dtype
        tail_len = self.vocab_size - self.keep_top_k
        if tail_len <= 0:
            return torch.empty((0, self.d_model), dtype=dtype, device=device)

        if self._tail_weight_cache is not None and (
            self._tail_weight_cache.device == device and self._tail_weight_cache.dtype == dtype
        ):
            return self._tail_weight_cache

        if self.table is not None:
            tail_np = self.table.reconstruct_tail(self.tokens[self.keep_top_k :])
        else:
            tail_np = self.bridge.synthesize_batch(self.tokens[self.keep_top_k :])

        tail_t = torch.from_numpy(tail_np).to(dtype=dtype, device=device)
        if self.norm_match and self.tail_norm_profile.numel() > 0:
            target_norms = _expand_freq_norm_profile(self.tail_norm_profile, tail_len)
            tail_t = norm_match_embeddings(tail_t, target_norms)  # type: ignore[assignment]

        self._tail_weight_cache = tail_t
        return tail_t

    def get_weight_matrix(self) -> torch.Tensor:
        """Return full ``(vocab_size, d_model)`` matrix for tied ``lm_head`` compatibility."""
        device = self.top_embeddings.device
        dtype = self.top_embeddings.dtype
        if self._full_weight_cache is not None and (
            self._full_weight_cache.device == device and self._full_weight_cache.dtype == dtype
        ):
            return self._full_weight_cache

        tail_t = self._synthesize_tail_matrix()
        full = torch.cat((self.top_embeddings, tail_t), dim=0)
        self._full_weight_cache = full
        return full

    @property
    def weight(self) -> torch.Tensor:
        """Drop-in ``nn.Embedding.weight`` compatibility property."""
        return self.get_weight_matrix()

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        device = self.top_embeddings.device
        dtype = self.top_embeddings.dtype
        flat = input_ids.reshape(-1)
        is_tail = flat >= self.keep_top_k
        out = torch.empty((flat.numel(), self.d_model), dtype=dtype, device=device)

        head_mask = ~is_tail
        if head_mask.any():
            out[head_mask] = self.top_embeddings[flat[head_mask]]

        if is_tail.any():
            tail_mat = self._synthesize_tail_matrix()
            tail_pos = (flat[is_tail] - self.keep_top_k).clamp(0, max(0, tail_mat.shape[0] - 1))
            out[is_tail] = tail_mat[tail_pos]

        return out.view(*input_ids.shape, self.d_model)

    def compressed_bytes(self) -> int:
        """Total compressed footprint in bytes (top-K + bridge + norm profile)."""
        total = int(self.top_embeddings.numel() * 2)  # FP16 deployment footprint
        total += int(self.tail_norm_profile.numel() * 2)
        if self.table is not None:
            total = int(self.table.compressed_bytes()) + int(self.tail_norm_profile.numel() * 2)
        elif self.bridge.W is not None:
            total += int(self.bridge.W.size * 2)
            if self.bridge.mean_embedding is not None:
                total += int(self.bridge.mean_embedding.size * 2)
        return total


# ---------------------------------------------------------------------------
# Universal Tokenizer & Model Discovery Helpers (Zero transformers dep)
# ---------------------------------------------------------------------------


class _WordHoloIndex:
    """Fast MorphHRR char 1/2/3-gram holographic recovery index over clean vocab words."""

    def __init__(self, words: Sequence[str], dim: int = 512, seed: int = 0) -> None:
        self.words = list(words)
        self.dim = int(dim)
        self.seed = int(seed)
        self._gram_cache: dict[str, np.ndarray] = {}
        self.matrix = self._encode_many(self.words)

    @staticmethod
    def _fnv1a(s: str) -> int:
        h = 2166136261
        for b in s.encode("utf-8", errors="replace"):
            h ^= b
            h = (h * 16777619) & 0xFFFFFFFF
        return h

    def _gram_vec(self, gram: str) -> np.ndarray:
        v = self._gram_cache.get(gram)
        if v is not None:
            return v
        rng = np.random.default_rng(self.seed + 70_000 + self._fnv1a(gram))
        vec = rng.normal(size=self.dim).astype(np.float32)
        vec /= max(float(np.linalg.norm(vec)), 1e-8)
        self._gram_cache[gram] = vec
        return vec

    def _encode_one(self, word: str) -> np.ndarray:
        low = word.lower()
        padded = f"^{low}$"
        acc = np.zeros(self.dim, dtype=np.float32)
        for ch in low:
            acc += 0.45 * self._gram_vec(f"1:{ch}")
        for i in range(len(padded) - 1):
            acc += 0.85 * self._gram_vec(f"2:{padded[i:i+2]}")
        for i in range(len(padded) - 2):
            acc += 1.00 * self._gram_vec(f"3:{padded[i:i+3]}")
        if len(low) >= 2:
            acc += 0.65 * self._gram_vec(f"edge:{low[0]}:{low[-1]}")
        norm = float(np.linalg.norm(acc))
        return acc / norm if norm > 1e-8 else acc

    def _encode_many(self, words: Sequence[str]) -> np.ndarray:
        if not words:
            return np.zeros((0, self.dim), dtype=np.float32)
        mat = np.stack([self._encode_one(w) for w in words], axis=0)
        norms = np.linalg.norm(mat, axis=-1, keepdims=True)
        return (mat / np.maximum(norms, 1e-8)).astype(np.float32)

    @staticmethod
    def _edit_dist(a: str, b: str) -> int:
        prev = list(range(len(b) + 1))
        for ca in a:
            curr = [prev[0] + 1]
            for j, cb in enumerate(b, 1):
                cost = 0 if ca == cb else 1
                curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
            prev = curr
        return prev[-1]

    def search_best(self, query: str, top_k: int = 48) -> tuple[str, float, int] | None:
        if len(self.words) == 0:
            return None
        q_vec = self._encode_one(query)
        sims = self.matrix @ q_vec
        k = min(top_k, len(self.words))
        cand_idx = np.argpartition(-sims, kth=k - 1)[:k]
        q_low = query.lower()
        best_word = self.words[int(cand_idx[0])]
        best_cos = float(sims[int(cand_idx[0])])
        best_ed = self._edit_dist(q_low, best_word)
        best_score = -1e9
        for idx in cand_idx:
            w = self.words[int(idx)]
            cos = float(sims[int(idx)])
            ed = self._edit_dist(q_low, w)
            len_ratio = min(len(w), len(q_low)) / float(max(len(w), len(q_low), 1))
            bonus = 0.25 / (1.0 + float(ed)) + 0.15 * len_ratio
            if w and q_low and w[0] == q_low[0]:
                bonus += 0.08
            if w and q_low and w[-1] == q_low[-1]:
                bonus += 0.05
            score = cos + bonus
            if score > best_score:
                best_score = score
                best_word = w
                best_cos = cos
                best_ed = ed
        return best_word, best_cos, best_ed


def _get_embed_module(model: Any) -> nn.Module:
    if hasattr(model, "get_input_embeddings") and callable(model.get_input_embeddings):
        emb = model.get_input_embeddings()
        if emb is not None:
            return emb
    if hasattr(model, "embed_tokens"):
        return model.embed_tokens
    if hasattr(model, "model") and hasattr(model.model, "embed_tokens"):
        return model.model.embed_tokens
    if hasattr(model, "transformer") and hasattr(model.transformer, "wte"):
        return model.transformer.wte
    raise ValueError(
        f"Could not locate input embedding layer on {type(model).__name__}"
    )


def _get_embed_weight(embed_mod: nn.Module) -> torch.Tensor:
    if hasattr(embed_mod, "get_weight_matrix") and callable(embed_mod.get_weight_matrix):
        return embed_mod.get_weight_matrix()
    if hasattr(embed_mod, "weight"):
        return embed_mod.weight
    raise ValueError(
        f"Embedding layer {type(embed_mod).__name__} exposes neither weight nor get_weight_matrix()"
    )


def _detect_space_marker(bridge: PretrainedEmbeddingBridge, tokenizer: Any) -> str:
    tokens = bridge.tokens
    if not tokens and hasattr(tokenizer, "get_vocab") and callable(tokenizer.get_vocab):
        tokens = list(tokenizer.get_vocab().keys())
    elif not tokens and hasattr(tokenizer, "tokens"):
        tokens = list(tokenizer.tokens)
    for t in tokens[:4096]:
        if isinstance(t, str) and t.startswith("▁"):
            return "▁"
        if isinstance(t, str) and t.startswith("Ġ"):
            return "Ġ"
    return "Ġ"


def _encode_no_special(tokenizer: Any, text: str) -> list[int]:
    if not text:
        return []
    fn = tokenizer.encode
    try:
        sig = inspect.signature(fn)
        if "add_special_tokens" in sig.parameters:
            return [int(x) for x in fn(text, add_special_tokens=False)]
        if "add_bos" in sig.parameters:
            return [int(x) for x in fn(text, add_bos=False)]
    except (TypeError, ValueError):
        pass
    return [int(x) for x in fn(text)]


def _decode_ids(tokenizer: Any, ids: Sequence[int]) -> str:
    if not hasattr(tokenizer, "decode"):
        return " ".join(str(i) for i in ids)
    try:
        sig = inspect.signature(tokenizer.decode)
        if "skip_special_tokens" in sig.parameters:
            return str(tokenizer.decode(list(ids), skip_special_tokens=True))
    except (TypeError, ValueError):
        pass
    return str(tokenizer.decode(list(ids)))


def _special_regex(tokenizer: Any) -> re.Pattern[str] | None:
    specials: list[str] = []
    if hasattr(tokenizer, "all_special_tokens"):
        specials = [str(s) for s in tokenizer.all_special_tokens if s]
    elif hasattr(tokenizer, "special_tokens"):
        specials = [str(s) for s in tokenizer.special_tokens if s]
    if not specials:
        return None
    escaped = sorted((re.escape(s) for s in set(specials)), key=len, reverse=True)
    return re.compile("(" + "|".join(escaped) + ")")


def _tokenize_prompt_spans(tokenizer: Any, text: str) -> list[tuple[str, list[int], bool]]:
    """Split ``text`` into ``(span_text, token_ids, is_special)`` for any tokenizer."""
    if not text:
        return []
    spec_re = _special_regex(tokenizer)
    segments = spec_re.split(text) if spec_re is not None else [text]

    out: list[tuple[str, list[int], bool]] = []
    special_set: set[str] = set()
    if hasattr(tokenizer, "all_special_tokens"):
        special_set = set(str(s) for s in tokenizer.all_special_tokens)
    elif hasattr(tokenizer, "special_tokens"):
        special_set = set(str(s) for s in tokenizer.special_tokens)

    # Check if HF fast tokenizer supports offset_mapping for exact context tokenization
    use_offsets = bool(getattr(tokenizer, "is_fast", False))
    for seg in segments:
        if not seg:
            continue
        if seg in special_set:
            if hasattr(tokenizer, "convert_tokens_to_ids"):
                tid = int(tokenizer.convert_tokens_to_ids(seg))
            elif hasattr(tokenizer, "token_to_id"):
                tid = int(tokenizer.token_to_id.get(seg, getattr(tokenizer, "unk_token_id", 0)))
            else:
                ids = _encode_no_special(tokenizer, seg)
                tid = ids[0] if ids else 0
            out.append((seg, [tid], True))
            continue

        raw_spans = [m.group(0) for m in _SPAN_RE.finditer(seg)]
        if use_offsets:
            try:
                enc = tokenizer(seg, return_offsets_mapping=True, add_special_tokens=False)
                full_ids = [int(x) for x in enc["input_ids"]]
                offsets = list(enc["offset_mapping"])
                pos = 0
                tok_cursor = 0
                for sp in raw_spans:
                    sp_start = pos
                    sp_end = pos + len(sp)
                    pos = sp_end
                    sp_ids: list[int] = []
                    while tok_cursor < len(offsets):
                        ts, te = offsets[tok_cursor]
                        if te <= sp_start:
                            tok_cursor += 1
                            continue
                        if ts >= sp_end:
                            break
                        sp_ids.append(full_ids[tok_cursor])
                        tok_cursor += 1
                    out.append((sp, sp_ids, False))
                continue
            except Exception:
                use_offsets = False

        for sp in raw_spans:
            out.append((sp, _encode_no_special(tokenizer, sp), False))
    return out


# ---------------------------------------------------------------------------
# PatchedModelHandle & patch_hf_model_oov
# ---------------------------------------------------------------------------


@dataclass
class PatchedModelHandle:
    """Reversible handle returned by ``patch_hf_model_oov``."""

    model: Any
    tokenizer: Any
    bridge: PretrainedEmbeddingBridge
    min_shatter_tokens: int
    alpha: float
    target_rms: float
    space_marker: str
    _embed_module: nn.Module
    _word_index: _WordHoloIndex
    _orig_forward: Any
    _orig_generate: Any | None
    is_patched: bool = True
    last_heal_info: dict[str, Any] | None = None

    def calibrate_norm(self, vec: torch.Tensor) -> torch.Tensor:
        """Match ``vec`` RMS norm to the empirical RMS norm of ``embed_tokens``."""
        vec_f = vec.float()
        cur_rms = vec_f.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-8)
        scale = float(self.target_rms) / cur_rms
        return (vec_f * scale).to(dtype=vec.dtype, device=vec.device)

    def _synthesize_word_vector(self, clean: str, has_space: bool) -> tuple[np.ndarray, dict[str, Any]]:
        prefix = self.space_marker if has_space else ""
        parts = split_identifier(clean)
        emb_ref = self.bridge._embeddings_ref

        # Compound code identifier (e.g. snake_case / camelCase with >= 2 meaningful parts)
        if len(parts) > 1:
            part_vecs: list[np.ndarray] = []
            for idx, part in enumerate(parts):
                p_surf = (prefix if idx == 0 else "") + part
                part_vecs.append(self.bridge.synthesize_hybrid(p_surf, vocab_embeddings=emb_ref))
            vec_np = np.mean(np.stack(part_vecs, axis=0), axis=0).astype(np.float32)
            return vec_np, {
                "method": "compound_identifier_hybrid",
                "parts": parts,
                "matched_word": None,
            }

        low = clean.lower()
        bpe_surface = prefix + clean
        p, r, s = segment(low)
        hit = self._word_index.search_best(low)

        def _anchor_on_vocab(matched_word: str) -> np.ndarray:
            surf_word = matched_word.capitalize() if clean[0].isupper() else matched_word
            surf = prefix + surf_word
            tok_id = self.bridge.token_to_id.get(surf)
            if tok_id is None:
                tok_id = self.bridge.clean_word_to_id.get(matched_word)
            if tok_id is not None and emb_ref is not None and tok_id < emb_ref.shape[0]:
                anchor_vec = emb_ref[tok_id].astype(np.float32)
                delta = self.bridge.synthesize(bpe_surface) - self.bridge.synthesize(surf)
                return (anchor_vec + 0.15 * delta).astype(np.float32)
            return self.bridge.synthesize_hybrid(surf, vocab_embeddings=emb_ref)

        has_valid_morph = bool(r and len(r) >= 4 and r in self.bridge.clean_word_to_id)
        is_valid_prefixed_morph = has_valid_morph and bool(p) and (
            hit is None or not hit[0].startswith(p)
        )
        max_ed = max(2, len(low) // 3)

        if hit is not None and hit[1] >= 0.65 and hit[2] <= 2 and not is_valid_prefixed_morph:
            matched_word, holo_sim, ed = hit
            vec_np = _anchor_on_vocab(matched_word)
            meta = {
                "method": "morph_hrr_recovery+synthesize_hybrid",
                "segmented": (p, r, s),
                "matched_word": matched_word,
                "holo_sim": round(holo_sim, 4),
                "edit_distance": ed,
            }
        elif has_valid_morph:
            vec_np = self.bridge.synthesize_hybrid(bpe_surface, vocab_embeddings=emb_ref)
            meta = {
                "method": "direct_synthesize_hybrid",
                "segmented": (p, r, s),
                "matched_word": None,
            }
        elif hit is not None and hit[1] >= 0.45 and hit[2] <= max_ed:
            matched_word, holo_sim, ed = hit
            vec_np = _anchor_on_vocab(matched_word)
            meta = {
                "method": "morph_hrr_recovery+synthesize_hybrid",
                "segmented": (p, r, s),
                "matched_word": matched_word,
                "holo_sim": round(holo_sim, 4),
                "edit_distance": ed,
            }
        else:
            vec_np = self.bridge.synthesize_hybrid(bpe_surface, vocab_embeddings=emb_ref)
            meta = {
                "method": "zeroshot_synthesize_hybrid",
                "segmented": (p, r, s),
                "matched_word": None,
            }
        return vec_np, meta

    @torch.no_grad()
    def encode_healed_embeds(
        self,
        text: str,
        return_info: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        """Encode ``text`` into ``inputs_embeds``, healing shattered OOV/typo spans."""
        embed_w = _get_embed_weight(self._embed_module)
        device = embed_w.device
        dtype = embed_w.dtype

        spans = _tokenize_prompt_spans(self.tokenizer, text)
        embed_rows: list[torch.Tensor] = []
        bpe_count = 0
        healed_spans: list[dict[str, Any]] = []

        for span_text, span_ids, is_special in spans:
            bpe_count += len(span_ids)
            clean = span_text.lstrip(" ")
            has_alpha = any(c.isalpha() for c in clean)
            should_heal = (
                (not is_special)
                and has_alpha
                and len(clean) >= 4
                and len(span_ids) >= self.min_shatter_tokens
            )

            if should_heal and len(span_ids) > 0:
                has_space = span_text.startswith(" ")
                vec_np, meta = self._synthesize_word_vector(clean, has_space=has_space)
                healed_t = torch.from_numpy(vec_np).to(dtype=dtype, device=device)

                if self.alpha < 1.0:
                    id_t = torch.tensor(span_ids, dtype=torch.long, device=device)
                    orig_mean = embed_w[id_t].mean(dim=0)
                    healed_t = (1.0 - self.alpha) * orig_mean + self.alpha * healed_t

                healed_t = self.calibrate_norm(healed_t)
                embed_rows.append(healed_t)
                healed_spans.append(
                    {
                        "span": span_text,
                        "clean": clean,
                        "original_token_ids": list(span_ids),
                        "original_token_count": len(span_ids),
                        **meta,
                    }
                )
            else:
                for tid in span_ids:
                    if 0 <= tid < embed_w.shape[0]:
                        embed_rows.append(embed_w[tid])

        if not embed_rows:
            bos_id = getattr(self.tokenizer, "bos_token_id", 0) or 0
            embed_rows.append(embed_w[int(bos_id)])

        inputs_embeds = torch.stack(embed_rows, dim=0).unsqueeze(0)
        healed_count = int(inputs_embeds.shape[1])
        info = {
            "bpe_token_count": bpe_count,
            "healed_token_count": healed_count,
            "tokens_saved": bpe_count - healed_count,
            "healed_spans": healed_spans,
            "target_rms": round(self.target_rms, 6),
        }
        self.last_heal_info = info
        if return_info:
            return inputs_embeds, info
        return inputs_embeds

    @torch.no_grad()
    def generate_healed(
        self,
        text: str,
        max_new_tokens: int = 32,
        return_tokens: bool = False,
        **kwargs: Any,
    ) -> str | tuple[str, list[int]]:
        """Generate text from ``text`` using healed single-vector ``inputs_embeds``."""
        inputs_embeds = self.encode_healed_embeds(text)
        device = inputs_embeds.device
        eos_id = getattr(self.tokenizer, "eos_token_id", None)

        # Standard HuggingFace PreTrainedModel path (uses .generate when available)
        if self._orig_generate is not None and hasattr(self.model, "config"):
            attn_mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.long, device=device)
            gen_ids_t = self._orig_generate(
                inputs_embeds=inputs_embeds,
                attention_mask=attn_mask,
                max_new_tokens=max_new_tokens,
                **kwargs,
            )
            gen_ids = [int(x) for x in gen_ids_t[0].tolist()]
            decoded = _decode_ids(self.tokenizer, gen_ids)
            return (decoded, gen_ids) if return_tokens else decoded

        # Pure-PyTorch SmolLM2Model or mock HF-compatible nn.Module autoregressive loop
        embed_w = _get_embed_weight(self._embed_module)
        cur_embeds = inputs_embeds
        generated_ids: list[int] = []
        has_forward_embeds = hasattr(self.model, "forward_embeds") and callable(
            self.model.forward_embeds
        )
        temperature = float(kwargs.get("temperature", 0.0))

        for _ in range(int(max_new_tokens)):
            if has_forward_embeds:
                logits = self.model.forward_embeds(cur_embeds)
            else:
                attn_mask = torch.ones(cur_embeds.shape[:2], dtype=torch.long, device=device)
                try:
                    out = self.model(inputs_embeds=cur_embeds, attention_mask=attn_mask)
                except TypeError:
                    out = self.model(inputs_embeds=cur_embeds)
                logits = out.logits if hasattr(out, "logits") else out

            next_logits = logits[0, -1].float()
            if temperature > 0.0:
                probs = torch.softmax(next_logits / temperature, dim=-1)
                next_id = int(torch.multinomial(probs, num_samples=1).item())
            else:
                next_id = int(next_logits.argmax().item())

            generated_ids.append(next_id)
            if eos_id is not None and next_id == int(eos_id):
                break
            next_emb = embed_w[next_id].view(1, 1, -1)
            cur_embeds = torch.cat((cur_embeds, next_emb), dim=1)

        decoded = _decode_ids(self.tokenizer, generated_ids)
        return (decoded, generated_ids) if return_tokens else decoded

    def unpatch(self) -> None:
        """Restore the original model methods and remove patch attributes."""
        if not self.is_patched:
            return
        self.model.forward = self._orig_forward
        if self._orig_generate is not None:
            self.model.generate = self._orig_generate
        for attr in ("_morph_hrr_patch", "encode_healed_embeds", "generate_healed"):
            if hasattr(self.model, attr):
                try:
                    delattr(self.model, attr)
                except AttributeError:
                    pass
        self.is_patched = False

    def __enter__(self) -> "PatchedModelHandle":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.unpatch()


def patch_hf_model_oov(
    model: Any,
    tokenizer: Any,
    bridge: PretrainedEmbeddingBridge,
    min_shatter_tokens: int = 2,
    alpha: float = 1.0,
) -> PatchedModelHandle:
    """Attach a reversible MorphHRR OOV & typo healer to any HF or PyTorch LM.

    Works with HuggingFace ``PreTrainedModel`` (Llama, Qwen2, Qwen3, SmolLM2,
    Gemma, Mistral), ``SmolLM2Model``, and any mock HF-style ``nn.Module``.
    """
    if hasattr(model, "_morph_hrr_patch") and isinstance(model._morph_hrr_patch, PatchedModelHandle):
        model._morph_hrr_patch.unpatch()

    embed_mod = _get_embed_module(model)
    embed_w = _get_embed_weight(embed_mod).detach()

    # Ensure bridge has reference embeddings for anchor synthesis
    if bridge._embeddings_ref is None:
        bridge._embeddings_ref = embed_w.float().cpu().numpy()

    # Calibrate target RMS norm on real alpha vocabulary rows (excluding special/pad outliers)
    if bridge.clean_word_to_id:
        idx_list = [i for i in bridge.clean_word_to_id.values() if 0 <= i < embed_w.shape[0]]
        ref_rows = embed_w[idx_list] if idx_list else embed_w
    else:
        ref_rows = embed_w
    row_rms = ref_rows.float().pow(2).mean(dim=-1).sqrt()
    valid_rms = row_rms[row_rms > 1e-6]
    target_rms = float(valid_rms.mean().item()) if valid_rms.numel() > 0 else float(row_rms.mean().item())

    # Build holographic word-recovery index over bridge clean vocabulary
    vocab_words = [w for w in bridge.clean_word_to_id.keys() if len(w) >= 3]
    if not vocab_words and hasattr(tokenizer, "get_vocab") and callable(tokenizer.get_vocab):
        seen: set[str] = set()
        for tok in tokenizer.get_vocab().keys():
            clean, _, is_spec, _, _ = _parse_vocab_token(str(tok))
            if not is_spec and clean.isalpha() and clean.islower() and len(clean) >= 3 and clean not in seen:
                seen.add(clean)
                vocab_words.append(clean)
    word_index = _WordHoloIndex(vocab_words, dim=512, seed=bridge.seed)

    orig_forward = model.forward
    orig_generate = getattr(model, "generate", None)
    space_marker = _detect_space_marker(bridge, tokenizer)

    handle = PatchedModelHandle(
        model=model,
        tokenizer=tokenizer,
        bridge=bridge,
        min_shatter_tokens=max(2, int(min_shatter_tokens)),
        alpha=float(alpha),
        target_rms=target_rms,
        space_marker=space_marker,
        _embed_module=embed_mod,
        _word_index=word_index,
        _orig_forward=orig_forward,
        _orig_generate=orig_generate,
    )

    def _patched_forward(*args: Any, healed_text: str | None = None, **kwargs: Any) -> Any:
        if healed_text is not None:
            kwargs["inputs_embeds"] = handle.encode_healed_embeds(healed_text)
            kwargs.pop("input_ids", None)
        return orig_forward(*args, **kwargs)

    model.forward = _patched_forward
    model._morph_hrr_patch = handle
    model.encode_healed_embeds = handle.encode_healed_embeds
    model.generate_healed = handle.generate_healed
    return handle


__all__ = [
    "norm_match_embeddings",
    "MorphHRRHFEmbeddingWrapper",
    "PatchedModelHandle",
    "patch_hf_model_oov",
]
