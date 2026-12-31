#!/usr/bin/env python3
"""Single-GPU Teacher-Student KL + Typo/OOV Distillation for HuggingFace Causal LLMs.

Transforms any popular HuggingFace causal LLM (e.g., ``Qwen/Qwen3-0.6B``,
``Qwen/Qwen2.5-0.5B-Instruct``, ``HuggingFaceTB/SmolLM2-360M-Instruct``,
``HuggingFaceTB/SmolLM2-1.7B-Instruct``, ``meta-llama/Llama-3.2-1B-Instruct``)
into a drop-in ``<Model>-MorphHRR`` model with a 5x-10x smaller embedding table
and intrinsic continuous OOV/typo healing.

Pipeline:
  Step 1: Fit ``PretrainedEmbeddingBridge`` on teacher embeddings ``E (V, d_model)``,
          initializing a hybrid embedder (exact top-K head + MorphHRR ``osc``
          + Residual SwiGLU MLP + Clifford-Torus affix residual + per-row
          norm-matching scale that solves tied ``lm_head`` norm shift).
  Step 2: Freeze teacher backbone; distill via forward KL divergence on clean text
          plus 30% batch Typo/OOV Healing Consistency Loss (and optional r=16 LoRA
          on ``q_proj``, ``v_proj``, ``o_proj``).
  Step 3: Run automated Before/After evaluation (compression, clean PPL/KL/Top-1,
          naive vs norm-matched tied ``lm_head`` KL, typo/OOV recovery, and
          morphology/character probing accuracy) and save checkpoint + JSON report.

Supports ``--dry_run`` using a tiny local synthetic Transformer with zero network
or HuggingFace downloads.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure local src/ is importable if PYTHONPATH wasn't explicitly set
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from morph_hrr.bridge import PretrainedEmbeddingBridge, _parse_vocab_token
from morph_hrr.morphemes import PREFIXES, SUFFIXES, segment
from morph_hrr.nn import (
    DEFAULT_TOP_MORPHEMES,
    CliffordTorusEmbedding,
    _deterministic_unitary_np,
    torch_bind,
)


# ---------------------------------------------------------------------------
# Helpers: Typo Corruption & Probing Pairs
# ---------------------------------------------------------------------------

_VOWELS = "aeiou"
_NEIGHBOR_CHAR = {
    "a": "s", "b": "n", "c": "v", "d": "f", "e": "r", "f": "g", "g": "h",
    "h": "j", "i": "o", "j": "k", "k": "l", "l": "k", "m": "n", "n": "m",
    "o": "p", "p": "o", "q": "w", "r": "t", "s": "d", "t": "y", "u": "i",
    "v": "c", "w": "e", "x": "z", "y": "u", "z": "x",
}

BUILTIN_CORPUS: list[str] = [
    "Photosynthesis converts sunlight into chemical energy inside plant chloroplasts while releasing oxygen.",
    "The engineer disconnected the malfunctioning sensor and reconnected the calibrated microprocessor.",
    "Gradient descent optimization gradually reduces training error across non-linear neural network layers.",
    "Although the city library stood on the corner for a century, its reading room remained remarkably peaceful.",
    "Superconductors carry electric current with zero electrical resistance below their critical transition temperature.",
    "Deoxyribonucleic acid encodes hereditary instructions across complementary nucleotide strands.",
    "During the Industrial Revolution, steam engines mechanized textile manufacturing and railway transport.",
    "Central banks manage monetary policy by adjusting short-term interest rates and credit conditions.",
    "Neurons communicate across microscopic synapses using electrical impulses and chemical neurotransmitters.",
    "def binary_search(nums: list[int], target: int) -> int:\n    lo, hi = 0, len(nums) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if nums[mid] == target:\n            return mid\n        lo, hi = (mid + 1, hi) if nums[mid] < target else (lo, mid - 1)\n    return -1\n",
    "def cosine_similarity(u: list[float], v: list[float]) -> float:\n    dot = sum(a * b for a, b in zip(u, v))\n    nu = sum(a * a for a in u) ** 0.5\n    nv = sum(b * b for b in v) ** 0.5\n    return 0.0 if nu == 0.0 or nv == 0.0 else dot / (nu * nv)\n",
    "Unserializable configuration objects must be normalized before checkpoint serialization completes.",
    "The university students walked across the campus toward the mathematics and computer science laboratory.",
    "Atmospheric rivers transport concentrated corridors of tropical moisture toward coastal mountain ranges.",
]

EVAL_TYPO_PROMPTS: list[dict[str, str]] = [
    {"clean": "The cat was running quickly across the", "corrupt": "The cat was runnnning quickly across the", "target": "runnnning"},
    {"clean": "She felt very unhappy after losing her", "corrupt": "She felt very unhapppy after losing her", "target": "unhapppy"},
    {"clean": "The computer was disconnected from the", "corrupt": "The computer was disconectted from the", "target": "disconectted"},
    {"clean": "The engineer connected the sensor to the", "corrupt": "The engineer connectted the sensor to the", "target": "connectted"},
    {"clean": "Gradient descent optimization reduces the training", "corrupt": "Gradient descent optimizaton reduces the training", "target": "optimizaton"},
    {"clean": "The students walked onto the university", "corrupt": "The students walked onto the univeristy", "target": "univeristy"},
    {"clean": "Python is a popular programming language for", "corrupt": "Python is a popular programming langauge for", "target": "langauge"},
    {"clean": "The nurse brought medicine into the hospital", "corrupt": "The nurse brought medicine into the hospittal", "target": "hospittal"},
    {"clean": "The thermometer measures water temperature in", "corrupt": "The thermometer measures water temperatuer in", "target": "temperatuer"},
    {"clean": "These two algorithms produce completely different", "corrupt": "These two algorithms produce completely diffrent", "target": "diffrent"},
    {"clean": "The children borrowed books from the library", "corrupt": "The children borrowed books from the libraryy", "target": "libraryy"},
    {"clean": "Calculus is an important branch of mathematics", "corrupt": "Calculus is an important branch of mathematicss", "target": "mathematicss"},
]


def corrupt_word_realistic(word: str, rng: np.random.Generator) -> str:
    """Apply a realistic 1-2 character typo to an alphabetic word (len >= 4)."""
    if len(word) < 4 or not word.isalpha():
        return word
    chars = list(word)
    op = int(rng.integers(0, 4))
    idx = int(rng.integers(1, max(2, len(chars) - 1)))
    if op == 0:
        # Repeat interior character (e.g. running -> runnning)
        chars.insert(idx, chars[idx])
    elif op == 1 and len(chars) >= 5:
        # Adjacent transposition (e.g. university -> univeristy)
        j = min(idx + 1, len(chars) - 1)
        chars[idx], chars[j] = chars[j], chars[idx]
    elif op == 2 and len(chars) >= 6:
        # Interior deletion (e.g. different -> diffrent)
        chars.pop(idx)
    else:
        # Keyboard neighbor substitution
        ch = chars[idx].lower()
        repl = _NEIGHBOR_CHAR.get(ch, "e")
        chars[idx] = repl.upper() if chars[idx].isupper() else repl
    out = "".join(chars)
    return out if out != word else word + word[-1]


# ---------------------------------------------------------------------------
# LoRA Adapter (zero external dependency on peft)
# ---------------------------------------------------------------------------

class LoRALinear(nn.Module):
    """Lightweight toggleable LoRA wrapper around an existing ``nn.Linear``."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0, dropout: float = 0.05) -> None:
        super().__init__()
        self.base = base
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / max(self.r, 1)
        self.enabled = True

        for p in self.base.parameters():
            p.requires_grad_(False)

        dtype = base.weight.dtype
        device = base.weight.device
        self.lora_A = nn.Linear(base.in_features, self.r, bias=False, dtype=dtype, device=device)
        self.lora_B = nn.Linear(self.r, base.out_features, bias=False, dtype=dtype, device=device)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.enabled and self.r > 0:
            delta = self.lora_B(self.lora_A(self.drop(x))) * self.scaling
            out = out + delta.to(out.dtype)
        return out

    def merge_into_base(self) -> nn.Linear:
        """Fold LoRA weights directly into ``base.weight`` for zero-overhead export."""
        with torch.no_grad():
            delta = (self.lora_B.weight.float() @ self.lora_A.weight.float()) * self.scaling
            self.base.weight.data.add_(delta.to(self.base.weight.dtype))
        return self.base


def attach_lora_modules(
    model: nn.Module,
    target_names: Sequence[str] = ("q_proj", "v_proj", "o_proj"),
    r: int = 16,
    alpha: float = 32.0,
) -> list[LoRALinear]:
    """Replace matching ``nn.Linear`` layers with ``LoRALinear`` wrappers."""
    attached: list[LoRALinear] = []
    target_set = set(target_names)
    for parent in model.modules():
        for child_name, child in list(parent.named_children()):
            if child_name in target_set and isinstance(child, nn.Linear):
                wrapped = LoRALinear(child, r=r, alpha=alpha)
                setattr(parent, child_name, wrapped)
                attached.append(wrapped)
    return attached


def merge_and_unwrap_lora(model: nn.Module) -> None:
    """Merge all ``LoRALinear`` adapters back into plain ``nn.Linear`` layers."""
    for parent in model.modules():
        for child_name, child in list(parent.named_children()):
            if isinstance(child, LoRALinear):
                setattr(parent, child_name, child.merge_into_base())


@contextmanager
def lora_disabled(lora_modules: Sequence[LoRALinear]) -> Iterator[None]:
    """Temporarily disable LoRA deltas so the single backbone acts as the exact teacher."""
    prev = [m.enabled for m in lora_modules]
    try:
        for m in lora_modules:
            m.enabled = False
        yield
    finally:
        for m, state in zip(lora_modules, prev):
            m.enabled = state


# ---------------------------------------------------------------------------
# Differentiable MorphHRR Student Embedder (with Per-Row Norm Matching)
# ---------------------------------------------------------------------------

class _SwiGLUResidualBlock(nn.Module):
    """Pre-norm residual SwiGLU MLP block with zero-init output projection."""

    def __init__(self, d_model: int, hidden_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.w_gate_up = nn.Linear(d_model, 2 * hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)
        nn.init.zeros_(self.w_down.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        gate, up = self.w_gate_up(h).chunk(2, dim=-1)
        return x + self.w_down(F.silu(gate) * up)


class MorphHRRStudentEmbedder(nn.Module):
    """Hybrid compressed embedding module with norm-matched tied ``lm_head`` support.

    Architecture:
    - Exact head rows for ``id < keep_top_k`` (plus optional exact special tokens).
    - Tail tokens (``id >= keep_top_k``) and arbitrary OOV strings:
      1. Base MorphHRR ``osc`` representation ``x_hrr`` (``dim=hrr_dim``)
      2. Learnable Clifford-Torus affix residual (``CliffordTorusEmbedding``)
         bound to prefix/suffix role vectors
      3. Ridge-initialized Linear ``hrr_dim -> d_model`` + 2-block Residual SwiGLU MLP
      4. Per-row norm-matching scale ``row_norm * exp(log_scale)`` so synthesized
         tail embeddings match teacher norms for tied ``lm_head`` compatibility.
    """

    def __init__(
        self,
        vocab_tokens: Sequence[str],
        bridge: PretrainedEmbeddingBridge,
        teacher_embeddings: np.ndarray,
        keep_top_k: int = 8192,
        special_ids: Sequence[int] = (),
        mlp_hidden_dim: int | None = None,
        use_clifford: bool = True,
        norm_match: bool = True,
        seed: int = 0,
    ) -> None:
        super().__init__()
        assert bridge.W is not None and bridge.mean_embedding is not None
        self.vocab_tokens = list(vocab_tokens)
        self.vocab_size = len(self.vocab_tokens)
        self.d_model = int(teacher_embeddings.shape[1])
        self.hrr_dim = int(bridge.hrr_dim)
        self.mode = str(bridge.mode)
        self.keep_top_k = min(int(keep_top_k), self.vocab_size)
        self.n_tail = self.vocab_size - self.keep_top_k
        self.use_clifford = bool(use_clifford)
        self.norm_match = bool(norm_match)
        self.seed = int(seed)
        self._bridge = bridge

        # 1. Exact head rows [0:K] + special token overrides >= K
        top_t = torch.from_numpy(teacher_embeddings[: self.keep_top_k].astype(np.float32))
        self.register_buffer("top_embeddings", top_t)

        tail_specials = sorted({int(i) for i in special_ids if self.keep_top_k <= int(i) < self.vocab_size})
        self.special_id_to_pos: dict[int, int] = {tid: pos for pos, tid in enumerate(tail_specials)}
        if tail_specials:
            sp_idx = torch.tensor(tail_specials, dtype=torch.long)
            sp_emb = torch.from_numpy(teacher_embeddings[tail_specials].astype(np.float32))
        else:
            sp_idx = torch.zeros(0, dtype=torch.long)
            sp_emb = torch.zeros((0, self.d_model), dtype=torch.float32)
        self.register_buffer("special_ids", sp_idx)
        self.register_buffer("special_embeddings", sp_emb)

        # 2. Precompute base MorphHRR vectors + affix IDs for tail vocabulary
        tail_toks = self.vocab_tokens[self.keep_top_k :]
        if tail_toks:
            tail_hrr_np = bridge.encode_vocab_tokens(tail_toks)
            tail_hrr_t = torch.from_numpy(tail_hrr_np.astype(np.float32))
            tail_norms_np = np.linalg.norm(teacher_embeddings[self.keep_top_k :], axis=-1).astype(np.float32)
            tail_norms_t = torch.from_numpy(np.maximum(tail_norms_np, 1e-4))
            mean_tail_norm = float(np.mean(tail_norms_np))
        else:
            tail_hrr_t = torch.zeros((0, self.hrr_dim), dtype=torch.float32)
            tail_norms_t = torch.zeros(0, dtype=torch.float32)
            mean_tail_norm = float(np.mean(np.linalg.norm(teacher_embeddings, axis=-1)))

        self.register_buffer("tail_hrr", tail_hrr_t, persistent=False)
        self.register_buffer("tail_target_norms", tail_norms_t)
        self.register_buffer("mean_tail_norm", torch.tensor(mean_tail_norm, dtype=torch.float32))

        # 3. Clifford-Torus affix residual
        morphemes = DEFAULT_TOP_MORPHEMES
        self.morpheme_vocab = morphemes
        self.morpheme_to_id: dict[str, int] = {m: i for i, m in enumerate(morphemes)}
        p_ids, s_ids = self._compute_affix_ids(tail_toks)
        self.register_buffer("tail_prefix_ids", p_ids, persistent=False)
        self.register_buffer("tail_suffix_ids", s_ids, persistent=False)

        self.register_buffer(
            "prefix_role",
            torch.from_numpy(_deterministic_unitary_np(self.hrr_dim, self.seed + 1_001)),
        )
        self.register_buffer(
            "suffix_role",
            torch.from_numpy(_deterministic_unitary_np(self.hrr_dim, self.seed + 1_003)),
        )
        if self.use_clifford:
            self.morpheme_emb = CliffordTorusEmbedding(
                num_embeddings=len(morphemes), dim=self.hrr_dim, seed=self.seed + 777
            )
            self.morpheme_gate = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        else:
            self.morpheme_emb = None
            self.morpheme_gate = None

        # 4. Ridge-initialized linear projection + 2-block zero-init Residual SwiGLU
        hid = int(mlp_hidden_dim or min(max(self.d_model, (self.d_model * 4) // 3), 1536))
        self.mlp_hidden_dim = hid
        self.linear = nn.Linear(self.hrr_dim, self.d_model, bias=True)
        with torch.no_grad():
            self.linear.weight.copy_(torch.from_numpy(bridge.W.T))
            self.linear.bias.copy_(torch.from_numpy(bridge.mean_embedding))
        self.swiglu_1 = _SwiGLUResidualBlock(self.d_model, hid)
        self.swiglu_2 = _SwiGLUResidualBlock(self.d_model, hid)

        # 5. Per-row norm-matching scales + global OOV norm scale
        self.tail_log_scale = nn.Parameter(torch.zeros(max(self.n_tail, 1), dtype=torch.float32))
        self.global_tail_log_scale = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

        # Cached full tail embeddings for fast background rows in tied lm_head
        self.register_buffer("cached_tail_embeddings", torch.zeros((self.n_tail, self.d_model)), persistent=False)
        self._cache_valid = False

    def move_to(self, device: torch.device, compute_dtype: torch.dtype) -> "MorphHRRStudentEmbedder":
        """Move embedder to ``device`` while keeping Clifford phases & norm scales in FP32."""
        self.to(device=device)
        self.top_embeddings = self.top_embeddings.to(dtype=compute_dtype)
        self.special_embeddings = self.special_embeddings.to(dtype=compute_dtype)
        self.linear = self.linear.to(dtype=compute_dtype)
        self.swiglu_1 = self.swiglu_1.to(dtype=compute_dtype)
        self.swiglu_2 = self.swiglu_2.to(dtype=compute_dtype)
        self.cached_tail_embeddings = self.cached_tail_embeddings.to(dtype=compute_dtype)
        return self

    def _compute_affix_ids(self, tokens: Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
        p_ids: list[int] = []
        s_ids: list[int] = []
        for tok in tokens:
            clean, _, is_spec, _, _ = _parse_vocab_token(tok)
            if is_spec or not clean:
                p_ids.append(0)
                s_ids.append(0)
                continue
            p, _, s = segment(clean)
            p_ids.append(self.morpheme_to_id.get(p, 0) if p else 0)
            s_ids.append(self.morpheme_to_id.get(s, 0) if s else 0)
        return (
            torch.tensor(p_ids, dtype=torch.long),
            torch.tensor(s_ids, dtype=torch.long),
        )

    def _project_from_hrr(
        self,
        hrr_vecs: torch.Tensor,
        prefix_ids: torch.Tensor | None = None,
        suffix_ids: torch.Tensor | None = None,
        target_norms: torch.Tensor | None = None,
        row_log_scales: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dtype = self.linear.weight.dtype
        x = hrr_vecs.to(dtype)

        if self.use_clifford and self.morpheme_emb is not None and self.morpheme_gate is not None:
            if prefix_ids is not None or suffix_ids is not None:
                res = torch.zeros_like(x, dtype=torch.float32)
                if prefix_ids is not None:
                    pm = (prefix_ids > 0).unsqueeze(-1).float()
                    res = res + pm * torch_bind(self.morpheme_emb(prefix_ids), self.prefix_role)
                if suffix_ids is not None:
                    sm = (suffix_ids > 0).unsqueeze(-1).float()
                    res = res + sm * torch_bind(self.morpheme_emb(suffix_ids), self.suffix_role)
                gate = torch.tanh(self.morpheme_gate) * 0.25
                x = F.normalize(x.float() + gate * res, p=2, dim=-1, eps=1e-6).to(dtype)

        h = self.linear(x)
        h = self.swiglu_1(h)
        h = self.swiglu_2(h)

        if self.norm_match:
            norms_base = self.mean_tail_norm if target_norms is None else target_norms
            g_scale = torch.exp(torch.clamp(self.global_tail_log_scale, -1.5, 1.5))
            if row_log_scales is not None:
                scale = norms_base * torch.exp(torch.clamp(row_log_scales, -1.5, 1.5)) * g_scale
            else:
                scale = norms_base * g_scale
            h_dir = F.normalize(h.float(), p=2, dim=-1, eps=1e-6)
            h = (h_dir * scale.float().unsqueeze(-1)).to(dtype)
        return h

    def forward_tail_indices(self, tail_offsets: torch.Tensor) -> torch.Tensor:
        """Synthesize differentiable embeddings for tail offsets ``tid - keep_top_k``."""
        hrr = self.tail_hrr[tail_offsets]
        p_ids = self.tail_prefix_ids[tail_offsets]
        s_ids = self.tail_suffix_ids[tail_offsets]
        norms = self.tail_target_norms[tail_offsets]
        r_logs = self.tail_log_scale[tail_offsets]
        out = self._project_from_hrr(hrr, p_ids, s_ids, target_norms=norms, row_log_scales=r_logs)

        # Keep exact rows for any special tokens whose ID >= keep_top_k
        if self.special_ids.numel() > 0:
            full_ids = tail_offsets + self.keep_top_k
            for pos, sp_tid in enumerate(self.special_ids.tolist()):
                mask = full_ids == sp_tid
                if mask.any():
                    out = torch.where(
                        mask.unsqueeze(-1),
                        self.special_embeddings[pos].to(out.dtype),
                        out,
                    )
        return out

    def forward_strings(self, words: Sequence[str]) -> torch.Tensor:
        """Differentiable continuous MorphHRR synthesis for arbitrary OOV/typo strings."""
        device = self.linear.weight.device
        hrr_np = self._bridge.encode_vocab_tokens(words)
        hrr_t = torch.from_numpy(hrr_np).to(device=device)
        p_ids, s_ids = self._compute_affix_ids(words)
        return self._project_from_hrr(
            hrr_t,
            p_ids.to(device=device),
            s_ids.to(device=device),
            target_norms=None,
            row_log_scales=None,
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Embed ``input_ids`` using exact top-K head + differentiable MorphHRR tail."""
        device = self.top_embeddings.device
        dtype = self.linear.weight.dtype
        flat = input_ids.reshape(-1)
        out = torch.empty((flat.numel(), self.d_model), dtype=dtype, device=device)

        is_tail = flat >= self.keep_top_k
        head_mask = ~is_tail
        if head_mask.any():
            out[head_mask] = self.top_embeddings[flat[head_mask]].to(dtype)

        if is_tail.any():
            tail_offsets = flat[is_tail] - self.keep_top_k
            uniq_off, inv = torch.unique(tail_offsets, return_inverse=True)
            synth = self.forward_tail_indices(uniq_off)
            out[is_tail] = synth[inv]

        return out.view(*input_ids.shape, self.d_model)

    @torch.no_grad()
    def refresh_tail_cache(self, chunk_size: int = 8192) -> None:
        """Materialize full tail embedding cache in chunks (no gradients)."""
        if self.n_tail == 0:
            self._cache_valid = True
            return
        dtype = self.linear.weight.dtype
        if self.cached_tail_embeddings.dtype != dtype:
            self.cached_tail_embeddings = self.cached_tail_embeddings.to(dtype)
        for start in range(0, self.n_tail, chunk_size):
            end = min(start + chunk_size, self.n_tail)
            idx = torch.arange(start, end, dtype=torch.long, device=self.top_embeddings.device)
            self.cached_tail_embeddings[start:end] = self.forward_tail_indices(idx)
        self._cache_valid = True

    def full_lm_head_weight(self, active_tail_offsets: torch.Tensor | None = None) -> torch.Tensor:
        """Build tied ``lm_head`` weight with live gradients on ``active_tail_offsets``."""
        dtype = self.linear.weight.dtype
        if not self._cache_valid:
            self.refresh_tail_cache()

        if self.n_tail == 0:
            return self.top_embeddings.to(dtype)

        tail_mat = self.cached_tail_embeddings.detach().to(dtype)
        if active_tail_offsets is not None and active_tail_offsets.numel() > 0:
            uniq_off = torch.unique(active_tail_offsets)
            live_rows = self.forward_tail_indices(uniq_off)
            tail_mat = tail_mat.clone()
            tail_mat[uniq_off] = live_rows
        return torch.cat([self.top_embeddings.to(dtype), tail_mat], dim=0)

    def compressed_footprint_bytes(self) -> int:
        """Deployment storage size in FP16/BF16 (top-K head + bridge + MLP + norms)."""
        total = int(self.top_embeddings.numel() * 2)
        total += int(self.special_embeddings.numel() * 2)
        total += int(self.linear.weight.numel() * 2 + self.linear.bias.numel() * 2)
        for block in (self.swiglu_1, self.swiglu_2):
            total += int(sum(p.numel() * 2 for p in block.parameters()))
        if self.use_clifford and self.morpheme_emb is not None:
            total += int(self.morpheme_emb.phases.numel() * 2)
        if self.norm_match:
            total += int(self.tail_target_norms.numel() * 2)
            total += int(self.tail_log_scale.numel() * 2)
        return total


# ---------------------------------------------------------------------------
# Tiny Synthetic Transformer for --dry_run (Zero Internet / Zero HF Deps)
# ---------------------------------------------------------------------------

class _TinyRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.float().pow(2).mean(-1, keepdim=True)
        return (x.float() * torch.rsqrt(var + self.eps)).to(x.dtype) * self.weight


class _TinyBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.input_layernorm = _TinyRMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.post_attention_layernorm = _TinyRMSNorm(d_model)
        self.gate_proj = nn.Linear(d_model, d_model * 2, bias=False)
        self.up_proj = nn.Linear(d_model, d_model * 2, bias=False)
        self.down_proj = nn.Linear(d_model * 2, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h = self.input_layernorm(x)
        q = self.q_proj(h).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o_proj(att.transpose(1, 2).contiguous().view(b, t, d))
        h2 = self.post_attention_layernorm(x)
        x = x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x


class TinyCausalLM(nn.Module):
    """Minimal Llama/Qwen-compatible causal LM used by ``--dry_run``."""

    def __init__(self, vocab_size: int, d_model: int = 128, n_layers: int = 2, n_heads: int = 4) -> None:
        super().__init__()
        self.config = argparse.Namespace(
            model_type="tiny_morph_hrr_dryrun",
            vocab_size=vocab_size,
            hidden_size=d_model,
            num_hidden_layers=n_layers,
            num_attention_heads=n_heads,
            tie_word_embeddings=True,
        )
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([_TinyBlock(d_model, n_heads) for _ in range(n_layers)])
        self.norm = _TinyRMSNorm(d_model)

    def forward_hidden(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
        h = inputs_embeds
        for layer in self.layers:
            h = layer(h)
        return self.norm(h)

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        lm_head_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if inputs_embeds is None:
            assert input_ids is not None
            inputs_embeds = self.embed_tokens(input_ids)
        h = self.forward_hidden(inputs_embeds)
        head_w = self.embed_tokens.weight if lm_head_weight is None else lm_head_weight
        return F.linear(h, head_w)


def _build_synthetic_dryrun_setup(
    vocab_size: int = 1024,
    keep_top_k: int = 256,
    d_model: int = 128,
    seed: int = 42,
) -> tuple[TinyCausalLM, list[str], dict[str, int], list[list[int]], list[list[int]]]:
    """Build a synthetic teacher LLM with realistic morphological structure & varying norms."""
    rng = np.random.default_rng(seed)

    head_words = [
        "<bos>", "<eos>", "<pad>", "Ġthe", "Ġa", "Ġan", "Ġis", "Ġwas", "Ġare", "Ġto", "Ġof",
        "Ġin", "Ġfrom", "Ġacross", "Ġand", "Ġfor", "Ġon", "Ġby", "Ġwith", "Ġafter", "Ġbefore",
        "Ġcat", "Ġdog", "Ġshe", "Ġhe", "Ġthey", "Ġfelt", "Ġvery", "Ġquickly", "Ġslowly",
        "Ġher", "Ġhis", "Ġtheir", "Ġnew", "Ġold", "Ġcomputer", "Ġsensor", "Ġengineer",
        "Ġstudents", "Ġwalked", "Ġonto", "Ġinto", "Ġbooks", "Ġwater", "Ġtwo", "Ġpopular",
        "Ġimportant", "Ġbranch", "Ġchildren", "Ġborrowed", "Ġnurse", "Ġbrought", "Ġmedicine",
        "Ġstreet", "Ġjob", "Ġinternet", "Ġcampus", "Ġdata", "Ġroom", "Ġdegrees", "Ġresults",
        "Ġyesterday", "Ġerror", "Ġtraining", "Ġdescent", "Ġgradient", "Ġpython", "Ġdef",
        "Ġreturn", "Ġwhile", "Ġif", "Ġelse", "Ġlist", "Ġint", "Ġfloat", "Ġbool", "Ġtrue", "Ġfalse",
        "Ġhappy", "Ġconnect", "Ġrun", "Ġcompute", "Ġserial", "Ġquantize", "Ġoptimize",
        "Ġuniversity", "Ġlanguage", "Ġprogramming", "Ġhospital", "Ġtemperature", "Ġdifferent",
        "Ġlibrary", "Ġmathematics", "Ġalgorithm", "Ġalgorithms", "Ġproduce", "Ġcompletely",
        "Ġmeasures", "Ġchocolate", "Ġgovernment", "Ġelephant", "Ġnetwork", "Ġfloor", "Ġmain",
        "Ġlosing", "Ġcalculus", "Ġthermometer", "Ġbaker", "Ġmelted", "Ġparliament", "Ġpassed",
    ]
    tail_words = [
        "Ġunhappy", "Ġhappiness", "Ġhappily", "Ġdisconnected", "Ġconnected", "Ġreconnected",
        "Ġconnecting", "Ġdisconnect", "Ġrunning", "Ġrunner", "Ġrecomputing", "Ġcomputed",
        "Ġunserializable", "Ġserializable", "Ġserialized", "Ġunquantizable", "Ġquantized",
        "Ġoptimization", "Ġoptimized", "Ġoptimizers", "Ġmicroprocessor", "Ġsuperconductor",
        "Ġsuperconductors", "Ġphotosynthesis", "Ġneurotransmitter", "Ġneurotransmitters",
        "Ġchloroplasts", "Ġcalibrated", "Ġcalibration", "Ġmalfunctioning", "Ġmechanized",
        "Ġtransform", "Ġtransformation", "Ġtransformed", "Ġrebuilding", "Ġuncalibrated",
        "Ġpretraining", "Ġdistillation", "Ġholographic", "Ġmorphological", "Ġcompositional",
    ]
    vocab: list[str] = list(head_words)
    while len(vocab) < keep_top_k:
        vocab.append(f"Ġheadtok{len(vocab)}")
    vocab.extend(tail_words)

    roots = ["port", "form", "struct", "tract", "scrib", "spect", "graph", "log", "phon", "tele", "bio", "micro"]
    while len(vocab) < vocab_size:
        r = roots[len(vocab) % len(roots)]
        p = PREFIXES[len(vocab) % len(PREFIXES)] if (len(vocab) % 3 == 0) else ""
        s = SUFFIXES[len(vocab) % len(SUFFIXES)] if (len(vocab) % 2 == 0) else ""
        vocab.append(f"Ġ{p}{r}{s}{len(vocab)}")
    vocab = vocab[:vocab_size]
    tok_to_id = {t: i for i, t in enumerate(vocab)}

    # Build compositional + realistic varying-norm embedding table (norms 0.6..2.2)
    teacher = TinyCausalLM(vocab_size=vocab_size, d_model=d_model, n_layers=2, n_heads=4)
    root_vecs: dict[str, np.ndarray] = {}
    prefix_vecs: dict[str, np.ndarray] = {}
    suffix_vecs: dict[str, np.ndarray] = {}

    emb_np = np.zeros((vocab_size, d_model), dtype=np.float32)
    for i, tok in enumerate(vocab):
        clean, _, is_spec, _, _ = _parse_vocab_token(tok)
        if is_spec:
            v = rng.normal(0, 0.08, size=d_model).astype(np.float32)
            emb_np[i] = v
            continue
        p, r, s = segment(clean.lower())
        r_key = r or clean.lower()
        if r_key not in root_vecs:
            rv = rng.normal(0, 1.0, size=d_model).astype(np.float32)
            rv /= max(float(np.linalg.norm(rv)), 1e-8)
            root_vecs[r_key] = rv
        v = root_vecs[r_key].copy()
        if p:
            if p not in prefix_vecs:
                pv = rng.normal(0, 0.35, size=d_model).astype(np.float32)
                prefix_vecs[p] = pv
            v = v + prefix_vecs[p]
        if s:
            if s not in suffix_vecs:
                sv = rng.normal(0, 0.35, size=d_model).astype(np.float32)
                suffix_vecs[s] = sv
            v = v + suffix_vecs[s]
        v = v + rng.normal(0, 0.08, size=d_model).astype(np.float32)
        # Assign realistic token-dependent L2 norms (real LLMs often have larger tail norms for rare tokens)
        target_norm = (1.10 if i < keep_top_k else 1.85) * float(rng.uniform(0.80, 1.25))
        v = v / max(float(np.linalg.norm(v)), 1e-8) * target_norm
        emb_np[i] = v

    with torch.no_grad():
        teacher.embed_tokens.weight.copy_(torch.from_numpy(emb_np))
        for p in teacher.parameters():
            if p is not teacher.embed_tokens.weight and p.ndim >= 2:
                nn.init.normal_(p, std=0.05)

    # Build realistic sequences containing both head and tail words
    templates = [
        ["Ġthe", "Ġcat", "Ġwas", "Ġrunning", "Ġquickly", "Ġacross", "Ġthe", "Ġstreet"],
        ["Ġshe", "Ġfelt", "Ġvery", "Ġunhappy", "Ġafter", "Ġlosing", "Ġher", "Ġjob"],
        ["Ġthe", "Ġcomputer", "Ġwas", "Ġdisconnected", "Ġfrom", "Ġthe", "Ġinternet"],
        ["Ġthe", "Ġengineer", "Ġconnected", "Ġthe", "Ġsensor", "Ġto", "Ġthe", "Ġcomputer"],
        ["Ġgradient", "Ġdescent", "Ġoptimization", "Ġreduces", "Ġthe", "Ġtraining", "Ġerror"],
        ["Ġthe", "Ġstudents", "Ġwalked", "Ġonto", "Ġthe", "Ġuniversity", "Ġcampus"],
        ["Ġpython", "Ġis", "Ġa", "Ġpopular", "Ġprogramming", "Ġlanguage", "Ġfor", "Ġdata"],
        ["Ġthe", "Ġnurse", "Ġbrought", "Ġmedicine", "Ġinto", "Ġthe", "Ġhospital", "Ġroom"],
        ["Ġthe", "Ġthermometer", "Ġmeasures", "Ġwater", "Ġtemperature", "Ġin", "Ġdegrees"],
        ["Ġthese", "Ġtwo", "Ġalgorithms", "Ġproduce", "Ġcompletely", "Ġdifferent", "Ġresults"],
        ["Ġthe", "Ġchildren", "Ġborrowed", "Ġbooks", "Ġfrom", "Ġthe", "Ġlibrary", "Ġyesterday"],
        ["Ġcalculus", "Ġis", "Ġan", "Ġimportant", "Ġbranch", "Ġof", "Ġmathematics"],
        ["Ġthe", "Ġcalibrated", "Ġmicroprocessor", "Ġreconnected", "Ġthe", "Ġsuperconductor", "Ġnetwork"],
        ["Ġholographic", "Ġmorphological", "Ġdistillation", "Ġtransformed", "Ġthe", "Ġunserializable", "Ġdata"],
    ]

    def _encode_words(ws: Sequence[str]) -> list[int]:
        return [tok_to_id.get(w, keep_top_k + (abs(hash(w)) % max(1, vocab_size - keep_top_k))) for w in ws]

    train_seqs: list[list[int]] = []
    for k in range(80):
        s1 = _encode_words(templates[k % len(templates)])
        s2 = _encode_words(templates[(k + 3) % len(templates)])
        s3 = _encode_words(templates[(k + 7) % len(templates)])
        seq = ([0] + s1 + s2 + s3)[:32]
        train_seqs.append(seq)

    eval_seqs: list[list[int]] = []
    for k in range(16):
        s1 = _encode_words(templates[(k + 1) % len(templates)])
        s2 = _encode_words(templates[(k + 5) % len(templates)])
        eval_seqs.append(([0] + s1 + s2)[:24])

    # Briefly train synthetic teacher so logits are sharp & realistic (non-uniform)
    teacher.train()
    teacher_opt = torch.optim.AdamW([p for n, p in teacher.named_parameters() if "embed_tokens" not in n], lr=5e-3)
    tr_arr = torch.tensor([s[:24] + [2] * max(0, 24 - len(s)) for s in train_seqs[:32]], dtype=torch.long)
    for _ in range(50):
        teacher_opt.zero_grad()
        logits = teacher(tr_arr)[:, :-1]
        loss = F.cross_entropy(logits.reshape(-1, vocab_size), tr_arr[:, 1:].reshape(-1))
        loss.backward()
        teacher_opt.step()
    teacher.eval()

    return teacher, vocab, tok_to_id, train_seqs, eval_seqs


# ---------------------------------------------------------------------------
# HuggingFace Backbone Abstraction & Dataset Preparation
# ---------------------------------------------------------------------------

def _get_hf_backbone_and_hidden(
    model: nn.Module,
    inputs_embeds: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run causal transformer backbone from ``inputs_embeds`` returning post-norm hidden states."""
    if isinstance(model, TinyCausalLM):
        return model.forward_hidden(inputs_embeds)
    inner = getattr(model, "model", None)
    if inner is None:
        inner = getattr(model, "transformer", None)
    if inner is None:
        raise RuntimeError(f"Unsupported HF model architecture: {type(model).__name__}")
    out = inner(inputs_embeds=inputs_embeds, attention_mask=attention_mask, use_cache=False)
    return out.last_hidden_state


def _extract_hf_vocab(tokenizer: Any, vocab_size: int) -> list[str]:
    """Extract exact length-``vocab_size`` token list (handles padded Qwen vocab sizes)."""
    toks: list[str] = []
    n_tok = len(tokenizer)
    for i in range(vocab_size):
        if i < n_tok:
            t = tokenizer.convert_ids_to_tokens(i)
            toks.append(str(t) if t is not None else f"<|tok_{i}|>")
        else:
            toks.append(f"<|extra_{i}|>")
    return toks


def _prepare_text_sequences(
    tokenizer: Any,
    dataset_name: str,
    train_file: str | None,
    seq_len: int,
    max_train_seqs: int,
    max_eval_seqs: int,
    seed: int,
) -> tuple[list[list[int]], list[list[int]]]:
    """Load & tokenize training/eval sequences from local file, HF datasets, or built-in corpus."""
    train_texts: list[str] = []
    eval_texts: list[str] = []

    if train_file:
        raw = Path(train_file).read_text(encoding="utf-8")
        lines = [ln.strip() for ln in raw.splitlines() if len(ln.strip()) >= 30]
        split = max(1, int(0.9 * len(lines)))
        train_texts, eval_texts = lines[:split], lines[split:] or lines[-4:]
    elif dataset_name and dataset_name != "builtin":
        try:
            from datasets import load_dataset

            if dataset_name == "wikitext":
                ds_tr = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
                ds_ev = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")
                train_texts = [x["text"] for x in ds_tr if len(x["text"].strip()) >= 40]
                eval_texts = [x["text"] for x in ds_ev if len(x["text"].strip()) >= 40]
            else:
                ds_tr = load_dataset(dataset_name, split="train")
                text_col = "text" if "text" in ds_tr.column_names else ds_tr.column_names[0]
                all_txt = [str(x[text_col]) for x in ds_tr if len(str(x[text_col]).strip()) >= 40]
                split = max(1, int(0.9 * len(all_txt)))
                train_texts, eval_texts = all_txt[:split], all_txt[split:]
        except Exception as exc:
            print(f"[Warn] Failed to load dataset {dataset_name!r} ({exc}); falling back to builtin corpus.")
            train_texts = BUILTIN_CORPUS * 8
            eval_texts = BUILTIN_CORPUS[:6]
    else:
        train_texts = BUILTIN_CORPUS * 8
        eval_texts = BUILTIN_CORPUS[:6]

    def _pack(texts: Sequence[str], max_seqs: int) -> list[list[int]]:
        buf: list[int] = []
        seqs: list[list[int]] = []
        eos = getattr(tokenizer, "eos_token_id", None)
        for txt in texts:
            ids = tokenizer.encode(txt, add_special_tokens=False)
            if not ids:
                continue
            buf.extend(ids)
            if eos is not None:
                buf.append(int(eos))
            while len(buf) >= seq_len:
                seqs.append(buf[:seq_len])
                buf = buf[seq_len:]
                if len(seqs) >= max_seqs:
                    return seqs
        if len(buf) >= 16 and len(seqs) < max_seqs:
            seqs.append(buf)
        return seqs

    rng = random.Random(seed)
    rng.shuffle(train_texts)
    tr_seqs = _pack(train_texts, max_train_seqs)
    ev_seqs = _pack(eval_texts, max_eval_seqs)
    return tr_seqs, ev_seqs


# ---------------------------------------------------------------------------
# Evaluation Helpers
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_language_model(
    backbone: nn.Module,
    teacher_embed_weight: torch.Tensor,
    teacher_lm_head_weight: torch.Tensor,
    student_embedder: MorphHRRStudentEmbedder,
    eval_seqs: Sequence[list[int]],
    lora_modules: Sequence[LoRALinear],
    tied_lm_head: bool = True,
    norm_match_override: bool | None = None,
) -> dict[str, Any]:
    """Compare Teacher vs MorphHRR Student on clean eval sequences."""
    device = teacher_embed_weight.device
    orig_norm_flag = student_embedder.norm_match
    if norm_match_override is not None:
        student_embedder.norm_match = norm_match_override
        student_embedder.refresh_tail_cache()
    elif not student_embedder._cache_valid:
        student_embedder.refresh_tail_cache()

    student_lm_head = (
        student_embedder.full_lm_head_weight(active_tail_offsets=None)
        if tied_lm_head
        else teacher_lm_head_weight
    )

    t_nll = s_nll = total_kl = 0.0
    total_agree = total_toks = 0
    tail_in_kl = 0.0
    tail_in_agree = tail_in_cnt = 0

    student_embedder.eval()
    for seq in eval_seqs:
        if len(seq) < 4:
            continue
        ids = torch.tensor([seq], dtype=torch.long, device=device)

        with lora_disabled(lora_modules):
            t_emb = F.embedding(ids, teacher_embed_weight)
            t_hid = _get_hf_backbone_and_hidden(backbone, t_emb)[:, :-1]
            t_logits = F.linear(t_hid, teacher_lm_head_weight)[0].float()

        s_emb = student_embedder(ids)
        s_hid = _get_hf_backbone_and_hidden(backbone, s_emb)[:, :-1]
        s_logits = F.linear(s_hid, student_lm_head)[0].float()

        targets = ids[0, 1:]
        prev_ids = ids[0, :-1]

        t_lp = F.log_softmax(t_logits, dim=-1)
        s_lp = F.log_softmax(s_logits, dim=-1)
        t_nll += float(F.nll_loss(t_lp, targets, reduction="sum").item())
        s_nll += float(F.nll_loss(s_lp, targets, reduction="sum").item())

        kl_pos = torch.sum(t_lp.exp() * (t_lp - s_lp), dim=-1)
        agree_pos = s_logits.argmax(dim=-1) == t_logits.argmax(dim=-1)
        total_kl += float(kl_pos.sum().item())
        total_agree += int(agree_pos.sum().item())
        total_toks += int(targets.numel())

        tail_mask = prev_ids >= student_embedder.keep_top_k
        if tail_mask.any():
            tail_in_kl += float(kl_pos[tail_mask].sum().item())
            tail_in_agree += int(agree_pos[tail_mask].sum().item())
            tail_in_cnt += int(tail_mask.sum().item())

    if norm_match_override is not None:
        student_embedder.norm_match = orig_norm_flag
        student_embedder.refresh_tail_cache()

    n = max(total_toks, 1)
    t_ppl = math.exp(min(t_nll / n, 20.0))
    s_ppl = math.exp(min(s_nll / n, 20.0))
    return {
        "n_tokens": total_toks,
        "teacher_ppl": round(t_ppl, 4),
        "student_ppl": round(s_ppl, 4),
        "ppl_delta": round(s_ppl - t_ppl, 4),
        "top1_agreement": round(total_agree / n, 4),
        "mean_kl": round(total_kl / n, 4),
        "tail_input_tokens": tail_in_cnt,
        "tail_input_mean_kl": round(tail_in_kl / max(tail_in_cnt, 1), 4) if tail_in_cnt else 0.0,
        "tail_input_top1_agreement": round(tail_in_agree / max(tail_in_cnt, 1), 4) if tail_in_cnt else 1.0,
    }


@torch.no_grad()
def evaluate_typo_oov_healing(
    backbone: nn.Module,
    teacher_embed_weight: torch.Tensor,
    teacher_lm_head_weight: torch.Tensor,
    student_embedder: MorphHRRStudentEmbedder,
    vocab_tokens: Sequence[str],
    tok_to_id: dict[str, int],
    lora_modules: Sequence[LoRALinear],
    tokenizer: Any | None = None,
    tied_lm_head: bool = True,
) -> dict[str, Any]:
    """Measure Typo/OOV healing: Clean Teacher vs Shattered Typo vs MorphHRR-Healed Student."""
    device = teacher_embed_weight.device
    if not student_embedder._cache_valid:
        student_embedder.refresh_tail_cache()
    student_lm_head = (
        student_embedder.full_lm_head_weight(active_tail_offsets=None)
        if tied_lm_head
        else teacher_lm_head_weight
    )

    shattered_kl = 0.0
    healed_kl = 0.0
    shattered_agree = 0
    healed_agree = 0
    n_cases = 0

    for case in EVAL_TYPO_PROMPTS:
        clean_prompt = case["clean"]
        corrupt_prompt = case["corrupt"]
        target_typo = case["target"]

        if tokenizer is not None:
            clean_ids = tokenizer.encode(clean_prompt, add_special_tokens=False)
            corrupt_ids = tokenizer.encode(corrupt_prompt, add_special_tokens=False)
            if not clean_ids or not corrupt_ids:
                continue
            # Build healed sequence: encode prefix before target_typo, then inject target_typo as 1 vec, then suffix
            idx_pos = corrupt_prompt.find(target_typo)
            if idx_pos < 0:
                continue
            prefix_txt = corrupt_prompt[:idx_pos]
            suffix_txt = corrupt_prompt[idx_pos + len(target_typo) :]
            had_space = prefix_txt.endswith(" ")
            if had_space:
                prefix_txt = prefix_txt[:-1]
            p_ids = tokenizer.encode(prefix_txt, add_special_tokens=False) if prefix_txt else []
            s_ids = tokenizer.encode(suffix_txt, add_special_tokens=False) if suffix_txt else []
            typo_surface = ("Ġ" if had_space else "") + target_typo
        else:
            words_c = clean_prompt.lower().split()
            clean_ids = [tok_to_id.get("Ġ" + w) for w in words_c]
            if any(x is None for x in clean_ids):
                continue
            clean_ids = [int(x) for x in clean_ids]  # type: ignore[arg-type]
            # Simulate BPE shattering for the typo word by splitting into character/subword IDs
            words_cor = corrupt_prompt.lower().split()
            corrupt_ids = []
            typo_idx = -1
            for wi, w in enumerate(words_cor):
                tid = tok_to_id.get("Ġ" + w)
                if tid is not None:
                    corrupt_ids.append(tid)
                else:
                    typo_idx = wi
                    # Split into 2-char sub-chunks fallback
                    for c_pos in range(0, len(w), 2):
                        sub = ("Ġ" if c_pos == 0 else "") + w[c_pos : c_pos + 2]
                        corrupt_ids.append(tok_to_id.get(sub, 3 + (abs(hash(sub)) % 60)))
            if typo_idx < 0:
                continue
            p_ids = clean_ids[:typo_idx]
            s_ids = clean_ids[typo_idx + 1 :]
            typo_surface = "Ġ" + target_typo

        c_t = torch.tensor([clean_ids], dtype=torch.long, device=device)
        b_t = torch.tensor([corrupt_ids], dtype=torch.long, device=device)

        with lora_disabled(lora_modules):
            t_logits = F.linear(
                _get_hf_backbone_and_hidden(backbone, F.embedding(c_t, teacher_embed_weight)),
                teacher_lm_head_weight,
            )[0, -1].float()
            sh_logits = F.linear(
                _get_hf_backbone_and_hidden(backbone, F.embedding(b_t, teacher_embed_weight)),
                teacher_lm_head_weight,
            )[0, -1].float()

        # MorphHRR-healed continuous embedding for the typo word
        parts: list[torch.Tensor] = []
        if p_ids:
            parts.append(student_embedder(torch.tensor([p_ids], dtype=torch.long, device=device)))
        parts.append(student_embedder.forward_strings([typo_surface]).unsqueeze(0))
        if s_ids:
            parts.append(student_embedder(torch.tensor([s_ids], dtype=torch.long, device=device)))
        healed_embeds = torch.cat(parts, dim=1)
        h_logits = F.linear(
            _get_hf_backbone_and_hidden(backbone, healed_embeds),
            student_lm_head,
        )[0, -1].float()

        t_lp = F.log_softmax(t_logits, dim=-1)
        sh_lp = F.log_softmax(sh_logits, dim=-1)
        h_lp = F.log_softmax(h_logits, dim=-1)
        t_p = t_lp.exp()

        shattered_kl += float(torch.sum(t_p * (t_lp - sh_lp)).item())
        healed_kl += float(torch.sum(t_p * (t_lp - h_lp)).item())
        t_top1 = int(t_logits.argmax().item())
        shattered_agree += int(int(sh_logits.argmax().item()) == t_top1)
        healed_agree += int(int(h_logits.argmax().item()) == t_top1)
        n_cases += 1

    n = max(n_cases, 1)
    return {
        "n_cases": n_cases,
        "bpe_shattered_mean_kl": round(shattered_kl / n, 4),
        "morph_hrr_healed_mean_kl": round(healed_kl / n, 4),
        "kl_reduction": round((shattered_kl - healed_kl) / n, 4),
        "bpe_shattered_top1_recovery": round(shattered_agree / n, 4),
        "morph_hrr_healed_top1_recovery": round(healed_agree / n, 4),
    }


@torch.no_grad()
def evaluate_morphology_probing(
    teacher_embed_weight: torch.Tensor,
    student_embedder: MorphHRRStudentEmbedder,
    vocab_tokens: Sequence[str],
) -> dict[str, Any]:
    """Measure exact character/morphology probing cosine & retrieval accuracy on tail tokens."""
    device = teacher_embed_weight.device
    if student_embedder.n_tail == 0:
        return {"n_tail": 0, "mean_cosine": 1.0, "top1_retrieval": 1.0, "top5_retrieval": 1.0}

    n_probe = min(512, student_embedder.n_tail)
    offsets = torch.linspace(0, student_embedder.n_tail - 1, steps=n_probe, dtype=torch.long, device=device)
    true_rows = teacher_embed_weight[offsets + student_embedder.keep_top_k].float()
    pred_rows = student_embedder.forward_tail_indices(offsets).float()

    t_norm = F.normalize(true_rows, p=2, dim=-1)
    p_norm = F.normalize(pred_rows, p=2, dim=-1)
    cosines = (t_norm * p_norm).sum(dim=-1)

    # Probe against all sampled tail embeddings (and check norm ratio)
    sims = p_norm @ t_norm.T
    top5 = torch.topk(sims, k=min(5, n_probe), dim=-1).indices
    targets = torch.arange(n_probe, device=device)
    top1_acc = float((top5[:, 0] == targets).float().mean().item())
    top5_acc = float((top5 == targets.unsqueeze(-1)).any(dim=-1).float().mean().item())

    true_norms = torch.norm(true_rows, dim=-1)
    pred_norms = torch.norm(pred_rows, dim=-1)
    norm_rel_err = float(((pred_norms - true_norms).abs() / true_norms.clamp(min=1e-6)).mean().item())

    return {
        "n_probed_tail_tokens": n_probe,
        "mean_cosine": round(float(cosines.mean().item()), 4),
        "top1_retrieval": round(top1_acc, 4),
        "top5_retrieval": round(top5_acc, 4),
        "mean_norm_rel_error": round(norm_rel_err, 4),
    }


# ---------------------------------------------------------------------------
# Training Loop (Step 1 + Step 2 + Step 3)
# ---------------------------------------------------------------------------

def _make_typo_batch(
    batch_ids: torch.Tensor,
    vocab_tokens: Sequence[str],
    student_embedder: MorphHRRStudentEmbedder,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, list[tuple[int, int, str]]]:
    """Corrupt 1-2 eligible word tokens per sequence and return continuous replacement specs."""
    bsz, seq_len = batch_ids.shape
    replacements: list[tuple[int, int, str]] = []
    for b in range(bsz):
        candidates: list[tuple[int, str]] = []
        for t in range(1, max(1, seq_len - 2)):
            tid = int(batch_ids[b, t].item())
            tok = vocab_tokens[tid]
            clean, has_sp, is_spec, _, _ = _parse_vocab_token(tok)
            if not is_spec and clean.isalpha() and len(clean) >= 5:
                candidates.append((t, ("Ġ" if has_sp else "") + corrupt_word_realistic(clean, rng)))
        if candidates:
            n_pick = min(len(candidates), 2)
            picked = rng.choice(len(candidates), size=n_pick, replace=False)
            for idx in picked:
                pos, corrupt_tok = candidates[int(idx)]
                replacements.append((b, pos, corrupt_tok))
    return batch_ids, replacements


def run_distillation(args: argparse.Namespace) -> dict[str, Any]:
    t_start = time.perf_counter()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    use_bf16 = bool(args.bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float32
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Setup] dry_run={args.dry_run}, device={device}, dtype={compute_dtype}, model_id={args.model_id}")

    # -----------------------------------------------------------------------
    # Load Teacher Model & Tokenizer (or synthetic TinyCausalLM in --dry_run)
    # -----------------------------------------------------------------------
    tokenizer: Any = None
    if args.dry_run:
        keep_top_k = min(args.keep_top_k, 512)
        hrr_dim = min(args.hrr_dim, 256)
        dry_mlp_hid = args.mlp_hidden_dim or 128
        backbone, vocab_tokens, tok_to_id, train_seqs, eval_seqs = _build_synthetic_dryrun_setup(
            vocab_size=4096, keep_top_k=keep_top_k, d_model=128, seed=args.seed
        )
        backbone = backbone.to(device=device, dtype=compute_dtype)
        teacher_embed_weight = backbone.embed_tokens.weight.detach().clone()
        teacher_lm_head_weight = teacher_embed_weight
        tied_lm_head = True
        special_ids: list[int] = [0, 1, 2]
        model_name_short = "TinyDryRun-MorphHRR"
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        keep_top_k = args.keep_top_k
        hrr_dim = args.hrr_dim
        dry_mlp_hid = args.mlp_hidden_dim
        tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            torch_dtype=compute_dtype,
            trust_remote_code=True,
        ).to(device)
        model.eval()
        if args.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()

        backbone = model
        in_emb = model.get_input_embeddings().weight
        out_emb = model.get_output_embeddings().weight
        tied_lm_head = bool(getattr(model.config, "tie_word_embeddings", False)) or (
            in_emb.data_ptr() == out_emb.data_ptr()
        )
        teacher_embed_weight = in_emb.detach().clone()
        teacher_lm_head_weight = teacher_embed_weight if tied_lm_head else out_emb.detach().clone()
        vocab_size = int(teacher_embed_weight.shape[0])
        vocab_tokens = _extract_hf_vocab(tokenizer, vocab_size)
        tok_to_id = {t: i for i, t in enumerate(vocab_tokens)}
        special_ids = list(getattr(tokenizer, "all_special_ids", []) or [])
        train_seqs, eval_seqs = _prepare_text_sequences(
            tokenizer=tokenizer,
            dataset_name=args.dataset,
            train_file=args.train_file,
            seq_len=args.seq_len,
            max_train_seqs=args.max_train_seqs,
            max_eval_seqs=args.max_eval_seqs,
            seed=args.seed,
        )
        model_name_short = f"{args.model_id.split('/')[-1]}-MorphHRR"

    # Freeze all teacher backbone parameters
    for p in backbone.parameters():
        p.requires_grad_(False)

    # -----------------------------------------------------------------------
    # Step 1: Fit PretrainedEmbeddingBridge & Norm-Matched Student Embedder
    # -----------------------------------------------------------------------
    print("[Step 1] Fitting PretrainedEmbeddingBridge (Ridge + MorphHRR osc + per-row norm match)...")
    t_step1 = time.perf_counter()
    emb_np = teacher_embed_weight.detach().float().cpu().numpy()
    vocab_size, d_model = emb_np.shape

    bridge = PretrainedEmbeddingBridge(
        hrr_dim=hrr_dim, mode="osc", ridge_alpha=args.ridge_alpha, seed=args.seed
    )
    bridge.fit(vocab_tokens, emb_np)

    student_embedder = MorphHRRStudentEmbedder(
        vocab_tokens=vocab_tokens,
        bridge=bridge,
        teacher_embeddings=emb_np,
        keep_top_k=keep_top_k,
        special_ids=special_ids,
        mlp_hidden_dim=dry_mlp_hid,
        use_clifford=not args.no_clifford,
        norm_match=True,
        seed=args.seed,
    ).move_to(device=device, compute_dtype=compute_dtype)

    lora_modules: list[LoRALinear] = []
    if args.use_lora:
        lora_modules = attach_lora_modules(
            backbone,
            target_names=("q_proj", "v_proj", "o_proj"),
            r=args.lora_r,
            alpha=float(args.lora_r * 2),
        )
        print(f"[Step 1] Attached LoRA (r={args.lora_r}) to {len(lora_modules)} projections.")

    step1_sec = time.perf_counter() - t_step1
    orig_bf16_mb = (vocab_size * d_model * 2) / (1024 * 1024)
    orig_fp32_mb = (vocab_size * d_model * 4) / (1024 * 1024)
    comp_mb = student_embedder.compressed_footprint_bytes() / (1024 * 1024)
    comp_ratio_bf16 = orig_bf16_mb / max(comp_mb, 1e-6)
    print(
        f"[Step 1] Embedding {orig_bf16_mb:.2f} MB (BF16) -> {comp_mb:.2f} MB "
        f"({comp_ratio_bf16:.2f}x compression) in {step1_sec:.2f}s"
    )

    # Before-distillation evaluation (including naive un-norm-matched vs norm-matched tied lm_head!)
    before_naive_tied = evaluate_language_model(
        backbone,
        teacher_embed_weight,
        teacher_lm_head_weight,
        student_embedder,
        eval_seqs,
        lora_modules,
        tied_lm_head=tied_lm_head,
        norm_match_override=False,
    )
    before_norm_matched = evaluate_language_model(
        backbone,
        teacher_embed_weight,
        teacher_lm_head_weight,
        student_embedder,
        eval_seqs,
        lora_modules,
        tied_lm_head=tied_lm_head,
        norm_match_override=True,
    )
    before_typo = evaluate_typo_oov_healing(
        backbone,
        teacher_embed_weight,
        teacher_lm_head_weight,
        student_embedder,
        vocab_tokens,
        tok_to_id,
        lora_modules,
        tokenizer=tokenizer,
        tied_lm_head=tied_lm_head,
    )
    before_morph = evaluate_morphology_probing(teacher_embed_weight, student_embedder, vocab_tokens)
    print(
        f"[Before] Tied KL: naive={before_naive_tied['mean_kl']:.4f} vs "
        f"norm_matched={before_norm_matched['mean_kl']:.4f} | "
        f"PPL={before_norm_matched['student_ppl']:.2f} | Typo KL={before_typo['morph_hrr_healed_mean_kl']:.4f}"
    )

    # -----------------------------------------------------------------------
    # Step 2: Teacher-Student KL Distillation + 30% Typo/OOV Healing Loss
    # -----------------------------------------------------------------------
    wandb_run = None
    if args.wandb_project:
        try:
            import wandb

            wandb_run = wandb.init(project=args.wandb_project, name=model_name_short, config=vars(args))
        except Exception as exc:
            print(f"[Warn] wandb init failed ({exc}); continuing without wandb.")

    trainable_params = [p for p in student_embedder.parameters() if p.requires_grad]
    for lm in lora_modules:
        trainable_params.extend([p for p in lm.parameters() if p.requires_grad])

    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.steps if args.steps > 0 else (40 if args.dry_run else 600)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_steps), eta_min=args.lr * 0.05)

    rng = np.random.default_rng(args.seed + 99)
    n_train = len(train_seqs)
    batch_size = min(args.batch_size, max(1, n_train))
    temp = float(args.temperature)
    refresh_every = max(1, args.cache_refresh_steps)

    student_embedder.train()
    for lm in lora_modules:
        lm.train()

    loss_history: list[float] = []
    clean_kl_history: list[float] = []
    typo_kl_history: list[float] = []

    print(f"[Step 2] Running {total_steps} distillation steps (batch={batch_size}, grad_accum={args.grad_accum}, typo_prob={args.typo_prob})...")
    t_step2 = time.perf_counter()

    for step in range(1, total_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss_val = 0.0
        step_clean_kl = 0.0
        step_typo_kl = 0.0
        n_typo_sub = 0

        if (step - 1) % refresh_every == 0:
            student_embedder.refresh_tail_cache()

        for _ in range(args.grad_accum):
            idx_sel = rng.integers(0, n_train, size=batch_size)
            max_len = max(len(train_seqs[int(i)]) for i in idx_sel)
            pad_id = special_ids[0] if special_ids else 0
            batch_mat = np.full((batch_size, max_len), pad_id, dtype=np.int64)
            attn_mat = np.zeros((batch_size, max_len), dtype=np.int64)
            for bi, si in enumerate(idx_sel):
                s = train_seqs[int(si)]
                batch_mat[bi, : len(s)] = s
                attn_mat[bi, : len(s)] = 1
            batch_ids = torch.from_numpy(batch_mat).to(device)
            attn_mask = torch.from_numpy(attn_mat).to(device)

            # Teacher forward pass (no LoRA, exact teacher embeddings)
            with torch.no_grad(), lora_disabled(lora_modules):
                t_emb = F.embedding(batch_ids, teacher_embed_weight)
                t_hid = _get_hf_backbone_and_hidden(backbone, t_emb, attention_mask=attn_mask if not args.dry_run else None)
                t_logits = F.linear(t_hid[:, :-1], teacher_lm_head_weight).float() / temp
                t_lp = F.log_softmax(t_logits, dim=-1)
                top_teacher_ids = torch.topk(t_logits, k=min(16, vocab_size), dim=-1).indices

            # Collect active tail token offsets for tied lm_head gradient flow
            active_ids = torch.cat([batch_ids.reshape(-1), top_teacher_ids.reshape(-1)])
            active_tail_off = active_ids[active_ids >= keep_top_k] - keep_top_k
            s_lm_head = (
                student_embedder.full_lm_head_weight(active_tail_offsets=active_tail_off)
                if tied_lm_head
                else teacher_lm_head_weight
            )

            # Clean forward KL loss
            s_emb = student_embedder(batch_ids)
            s_hid = _get_hf_backbone_and_hidden(backbone, s_emb, attention_mask=attn_mask if not args.dry_run else None)
            s_logits = F.linear(s_hid[:, :-1], s_lm_head).float() / temp
            s_lp = F.log_softmax(s_logits, dim=-1)

            valid_mask = attn_mask[:, 1:].float()
            kl_per_pos = torch.sum(t_lp.exp() * (t_lp - s_lp), dim=-1) * (temp * temp)
            clean_kl = (kl_per_pos * valid_mask).sum() / valid_mask.sum().clamp(min=1.0)
            loss = clean_kl

            # Random-tail embedding anchor regularizer (prevents rare unseen tail tokens from drifting)
            if args.embed_anchor_weight > 0.0 and student_embedder.n_tail > 0:
                n_anc = min(256, student_embedder.n_tail)
                anc_off = torch.from_numpy(
                    rng.integers(0, student_embedder.n_tail, size=n_anc, dtype=np.int64)
                ).to(device)
                anc_pred = student_embedder.forward_tail_indices(anc_off).float()
                anc_true = teacher_embed_weight[anc_off + keep_top_k].float()
                anc_mse = F.mse_loss(anc_pred, anc_true)
                anc_cos = (1.0 - F.cosine_similarity(anc_pred, anc_true, dim=-1)).mean()
                loss = loss + args.embed_anchor_weight * (anc_mse + 0.5 * anc_cos)

            # 30% batch Typo/OOV Healing Consistency Loss
            typo_kl_val = 0.0
            if float(rng.random()) < args.typo_prob:
                _, repls = _make_typo_batch(batch_ids, vocab_tokens, student_embedder, rng)
                if repls:
                    typo_strings = [r[2] for r in repls]
                    typo_vecs = student_embedder.forward_strings(typo_strings)
                    s_emb_typo = s_emb.clone()
                    for k_i, (b_i, pos_i, _) in enumerate(repls):
                        s_emb_typo[b_i, pos_i] = typo_vecs[k_i]
                    s_hid_t = _get_hf_backbone_and_hidden(
                        backbone, s_emb_typo, attention_mask=attn_mask if not args.dry_run else None
                    )
                    s_logits_t = F.linear(s_hid_t[:, :-1], s_lm_head).float() / temp
                    s_lp_t = F.log_softmax(s_logits_t, dim=-1)
                    kl_typo_pos = torch.sum(t_lp.exp() * (t_lp - s_lp_t), dim=-1) * (temp * temp)
                    typo_kl = (kl_typo_pos * valid_mask).sum() / valid_mask.sum().clamp(min=1.0)
                    loss = loss + args.typo_loss_weight * typo_kl
                    typo_kl_val = float(typo_kl.item())
                    n_typo_sub += 1

            (loss / float(args.grad_accum)).backward()
            step_loss_val += float(loss.item()) / float(args.grad_accum)
            step_clean_kl += float(clean_kl.item()) / float(args.grad_accum)
            if typo_kl_val > 0.0:
                step_typo_kl += typo_kl_val

        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()
        scheduler.step()

        loss_history.append(step_loss_val)
        clean_kl_history.append(step_clean_kl)
        if n_typo_sub > 0:
            typo_kl_history.append(step_typo_kl / n_typo_sub)

        if wandb_run is not None:
            wandb_run.log({"step": step, "loss": step_loss_val, "clean_kl": step_clean_kl})
        if step == 1 or step % max(1, total_steps // 8) == 0 or step == total_steps:
            print(
                f"  step {step:4d}/{total_steps} | loss={step_loss_val:.4f} "
                f"| clean_kl={step_clean_kl:.4f} | lr={scheduler.get_last_lr()[0]:.2e}",
                flush=True,
            )

    step2_sec = time.perf_counter() - t_step2
    student_embedder.eval()
    student_embedder.refresh_tail_cache()
    for lm in lora_modules:
        lm.eval()

    # -----------------------------------------------------------------------
    # Step 3: Automated After-Distillation Evaluation & Checkpoint Saving
    # -----------------------------------------------------------------------
    after_norm_matched = evaluate_language_model(
        backbone,
        teacher_embed_weight,
        teacher_lm_head_weight,
        student_embedder,
        eval_seqs,
        lora_modules,
        tied_lm_head=tied_lm_head,
        norm_match_override=True,
    )
    after_typo = evaluate_typo_oov_healing(
        backbone,
        teacher_embed_weight,
        teacher_lm_head_weight,
        student_embedder,
        vocab_tokens,
        tok_to_id,
        lora_modules,
        tokenizer=tokenizer,
        tied_lm_head=tied_lm_head,
    )
    after_morph = evaluate_morphology_probing(teacher_embed_weight, student_embedder, vocab_tokens)

    print(
        f"[After]  Tied KL={after_norm_matched['mean_kl']:.4f} | "
        f"PPL={after_norm_matched['student_ppl']:.2f} (teacher={after_norm_matched['teacher_ppl']:.2f}) | "
        f"Top1={after_norm_matched['top1_agreement']:.4f} | "
        f"Typo KL={after_typo['morph_hrr_healed_mean_kl']:.4f} (shattered={after_typo['bpe_shattered_mean_kl']:.4f}) | "
        f"Morph Top1={after_morph['top1_retrieval']:.4f}"
    )

    # Save checkpoint artifacts
    if lora_modules:
        merge_and_unwrap_lora(backbone)

    # 1. morph_hrr_bridge.npz (compact bridge parameters + vocab + norms)
    np.savez_compressed(
        out_dir / "morph_hrr_bridge.npz",
        vocab_tokens=np.array(vocab_tokens, dtype=object),
        top_embeddings=student_embedder.top_embeddings.detach().cpu().to(torch.float16).numpy(),
        special_ids=student_embedder.special_ids.detach().cpu().numpy(),
        special_embeddings=student_embedder.special_embeddings.detach().cpu().to(torch.float16).numpy(),
        tail_target_norms=student_embedder.tail_target_norms.detach().cpu().to(torch.float16).numpy(),
        tail_log_scale=student_embedder.tail_log_scale.detach().cpu().to(torch.float16).numpy(),
        mean_tail_norm=np.array([float(student_embedder.mean_tail_norm.item())], dtype=np.float32),
        global_tail_log_scale=np.array([float(student_embedder.global_tail_log_scale.item())], dtype=np.float32),
        ridge_w=bridge.W.astype(np.float16),
        mean_embedding=bridge.mean_embedding.astype(np.float16),
        keep_top_k=np.array([keep_top_k], dtype=np.int64),
        hrr_dim=np.array([hrr_dim], dtype=np.int64),
        seed=np.array([args.seed], dtype=np.int64),
    )

    # 2. Student embedder MLP/Clifford weights + backbone state dict
    embed_state = {
        k: v.detach().cpu()
        for k, v in student_embedder.state_dict().items()
        if any(
            k.startswith(pfx)
            for pfx in ("linear.", "swiglu_1.", "swiglu_2.", "morpheme_emb.", "morpheme_gate", "prefix_role", "suffix_role")
        )
    }
    backbone_state = {
        k: v.detach().cpu()
        for k, v in backbone.state_dict().items()
        if "embed_tokens" not in k and "lm_head" not in k
    }
    torch.save(
        {
            "embed_state": embed_state,
            "backbone_state": backbone_state,
            "tied_lm_head": tied_lm_head,
            "dry_run": bool(args.dry_run),
            "base_model_id": args.model_id,
        },
        out_dir / "checkpoint.pt",
    )

    # Save tokenizer files if real HF tokenizer was loaded
    if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(out_dir)

    base_config_dict: dict[str, Any]
    if hasattr(backbone, "config") and hasattr(backbone.config, "to_dict"):
        base_config_dict = backbone.config.to_dict()
    else:
        base_config_dict = vars(backbone.config)

    morph_meta = {
        "base_model_id": args.model_id,
        "dry_run": bool(args.dry_run),
        "vocab_size": vocab_size,
        "d_model": d_model,
        "keep_top_k": keep_top_k,
        "hrr_dim": hrr_dim,
        "mode": "osc",
        "mlp_hidden_dim": student_embedder.mlp_hidden_dim,
        "use_clifford": student_embedder.use_clifford,
        "norm_match": True,
        "tied_lm_head": tied_lm_head,
        "seed": args.seed,
        "base_config": base_config_dict,
    }
    (out_dir / "morph_config.json").write_text(json.dumps(morph_meta, indent=2), encoding="utf-8")

    report: dict[str, Any] = {
        "model_id": args.model_id,
        "output_model_name": model_name_short,
        "dry_run": bool(args.dry_run),
        "device": str(device),
        "dtype": str(compute_dtype),
        "compression": {
            "vocab_size": vocab_size,
            "d_model": d_model,
            "keep_top_k": keep_top_k,
            "hrr_dim": hrr_dim,
            "original_bf16_mb": round(orig_bf16_mb, 3),
            "original_fp32_mb": round(orig_fp32_mb, 3),
            "compressed_mb": round(comp_mb, 3),
            "compression_ratio_vs_bf16": round(comp_ratio_bf16, 2),
            "compression_ratio_vs_fp32": round(orig_fp32_mb / max(comp_mb, 1e-6), 2),
        },
        "training": {
            "steps": total_steps,
            "initial_loss": round(loss_history[0], 4) if loss_history else 0.0,
            "final_loss": round(loss_history[-1], 4) if loss_history else 0.0,
            "initial_clean_kl": round(clean_kl_history[0], 4) if clean_kl_history else 0.0,
            "final_clean_kl": round(clean_kl_history[-1], 4) if clean_kl_history else 0.0,
            "initial_typo_kl": round(typo_kl_history[0], 4) if typo_kl_history else 0.0,
            "final_typo_kl": round(typo_kl_history[-1], 4) if typo_kl_history else 0.0,
            "lora_enabled": bool(args.use_lora),
            "lora_r": args.lora_r if args.use_lora else 0,
            "step1_sec": round(step1_sec, 2),
            "step2_sec": round(step2_sec, 2),
            "total_sec": round(time.perf_counter() - t_start, 2),
        },
        "before_distillation": {
            "tied_naive_no_norm_match": before_naive_tied,
            "tied_norm_matched": before_norm_matched,
            "typo_oov_healing": before_typo,
            "morphology_probing": before_morph,
        },
        "after_distillation": {
            "tied_norm_matched": after_norm_matched,
            "typo_oov_healing": after_typo,
            "morphology_probing": after_morph,
        },
    }
    (out_dir / "eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    if wandb_run is not None:
        wandb_run.finish()
    print(f"[Done] Saved checkpoint & eval_report.json to {out_dir}")
    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Distill a HuggingFace causal LLM into a MorphHRR drop-in model.")
    p.add_argument("--model_id", type=str, default="Qwen/Qwen3-0.6B", help="Base HuggingFace model ID.")
    p.add_argument("--output_dir", type=str, default="./morph_hrr_ckpt", help="Checkpoint output directory.")
    p.add_argument("--keep_top_k", type=int, default=8192, help="Exact head rows to preserve.")
    p.add_argument("--hrr_dim", type=int, default=2048, help="MorphHRR holographic dimension.")
    p.add_argument("--mlp_hidden_dim", type=int, default=None, help="SwiGLU hidden dimension (auto if None).")
    p.add_argument("--ridge_alpha", type=float, default=1.0, help="Ridge regularization for bridge init.")
    p.add_argument("--no_clifford", action="store_true", help="Disable Clifford-Torus affix residual.")
    p.add_argument("--use_lora", action="store_true", default=True, help="Attach r=16 LoRA on q_proj/v_proj/o_proj.")
    p.add_argument("--no_lora", dest="use_lora", action="store_false", help="Disable LoRA adapters.")
    p.add_argument("--lora_r", type=int, default=16, help="LoRA rank.")
    p.add_argument("--steps", type=int, default=0, help="Distillation steps (0 = 40 dry_run, 600 full).")
    p.add_argument("--batch_size", type=int, default=2, help="Micro-batch size.")
    p.add_argument("--grad_accum", type=int, default=4, help="Gradient accumulation steps.")
    p.add_argument("--seq_len", type=int, default=256, help="Sequence length for packing.")
    p.add_argument("--lr", type=float, default=3e-4, help="Peak learning rate.")
    p.add_argument("--weight_decay", type=float, default=1e-4, help="AdamW weight decay.")
    p.add_argument("--temperature", type=float, default=1.0, help="KL distillation temperature.")
    p.add_argument("--typo_prob", type=float, default=0.30, help="Fraction of batches with Typo/OOV loss.")
    p.add_argument("--typo_loss_weight", type=float, default=0.5, help="Weight on Typo/OOV healing KL.")
    p.add_argument("--embed_anchor_weight", type=float, default=0.25, help="Weight on random-tail embedding anchor loss.")
    p.add_argument("--cache_refresh_steps", type=int, default=20, help="Refresh background tied lm_head tail cache every N steps.")
    p.add_argument("--dataset", type=str, default="wikitext", help="HF dataset name ('wikitext', 'builtin', etc.).")
    p.add_argument("--train_file", type=str, default=None, help="Optional local UTF-8 text file for distillation.")
    p.add_argument("--max_train_seqs", type=int, default=1024, help="Maximum packed training sequences.")
    p.add_argument("--max_eval_seqs", type=int, default=64, help="Maximum packed eval sequences.")
    p.add_argument("--bf16", action="store_true", default=True, help="Use BF16 mixed precision on CUDA.")
    p.add_argument("--no_bf16", dest="bf16", action="store_false", help="Force FP32.")
    p.add_argument("--gradient_checkpointing", action="store_true", help="Enable HF gradient checkpointing.")
    p.add_argument("--wandb_project", type=str, default=None, help="Optional Weights & Biases project name.")
    p.add_argument("--device", type=str, default="auto", help="Device ('auto', 'cuda', 'cpu').")
    p.add_argument("--seed", type=int, default=42, help="Random seed.")
    p.add_argument("--dry_run", action="store_true", help="Run full pipeline on a tiny synthetic Transformer (zero downloads).")
    return p.parse_args(argv)


if __name__ == "__main__":
    run_distillation(parse_args())
