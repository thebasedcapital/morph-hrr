#!/usr/bin/env python3
"""Package a trained MorphHRR checkpoint into a ready-to-push HuggingFace Hub repo.

Exports:
- ``configuration_morph_hrr.py`` (``MorphHRRConfig`` for ``trust_remote_code=True``)
- ``modeling_morph_hrr.py`` (``MorphHRRForCausalLM`` drop-in ``AutoModelForCausalLM`` wrapper)
- ``config.json``
- ``morph_hrr_bridge.npz``
- ``model.safetensors``
- ``README.md`` (polished HF Model Card with verified metrics table)
- Tokenizer files (copied from checkpoint dir when present)

Supports ``--push_to_hub <org/repo>`` and ``--dry_run``.
"""
from __future__ import annotations

import argparse
import ast
import json
import shutil
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))


# ---------------------------------------------------------------------------
# Zero-Dependency Safetensors Writer & Header Inspector
# ---------------------------------------------------------------------------

_TORCH_TO_SAFETENSORS_DTYPE: dict[torch.dtype, str] = {
    torch.float32: "F32",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.int64: "I64",
    torch.int32: "I32",
    torch.int16: "I16",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.bool: "BOOL",
}


def save_safetensors_dict(tensors: dict[str, torch.Tensor], out_path: Path) -> None:
    """Write a ``.safetensors`` file using ``safetensors`` if available, else pure Python."""
    try:
        from safetensors.torch import save_file

        save_file({k: v.contiguous() for k, v in tensors.items()}, str(out_path))
        return
    except ImportError:
        pass

    header: dict[str, Any] = {"__metadata__": {"format": "pt", "generator": "morph-hrr"}}
    chunks: list[bytes] = []
    offset = 0

    for name in sorted(tensors.keys()):
        t = tensors[name].detach().cpu().contiguous()
        st_dtype = _TORCH_TO_SAFETENSORS_DTYPE.get(t.dtype)
        if st_dtype is None:
            t = t.float()
            st_dtype = "F32"
        if t.dtype == torch.bfloat16:
            raw = t.view(torch.uint16).numpy().tobytes()
        else:
            raw = t.numpy().tobytes()
        nbytes = len(raw)
        header[name] = {
            "dtype": st_dtype,
            "shape": list(t.shape),
            "data_offsets": [offset, offset + nbytes],
        }
        chunks.append(raw)
        offset += nbytes

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad

    with out_path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for ch in chunks:
            f.write(ch)


def read_safetensors_header(path: Path) -> dict[str, Any]:
    """Read and validate the JSON header of a ``.safetensors`` file."""
    with path.open("rb") as f:
        (hlen,) = struct.unpack("<Q", f.read(8))
        return json.loads(f.read(hlen).decode("utf-8"))


# ---------------------------------------------------------------------------
# Remote-Code Templates: configuration_morph_hrr.py & modeling_morph_hrr.py
# ---------------------------------------------------------------------------

CONFIGURATION_MORPH_HRR_PY = '''"""HuggingFace PretrainedConfig for MorphHRR compressed causal LMs."""
from __future__ import annotations

from typing import Any

try:
    from transformers import PretrainedConfig
except ImportError:  # pragma: no cover
    class PretrainedConfig:  # type: ignore[no-redef]
        def __init__(self, **kwargs: Any) -> None:
            for k, v in kwargs.items():
                setattr(self, k, v)


class MorphHRRConfig(PretrainedConfig):
    """Configuration class for ``MorphHRRForCausalLM`` (``trust_remote_code=True``)."""

    model_type = "morph_hrr"

    def __init__(
        self,
        base_model_id: str = "Qwen/Qwen3-0.6B",
        base_config: dict[str, Any] | None = None,
        vocab_size: int = 151936,
        hidden_size: int = 1024,
        keep_top_k: int = 8192,
        hrr_dim: int = 2048,
        mode: str = "osc",
        mlp_hidden_dim: int = 1365,
        use_clifford: bool = True,
        norm_match: bool = True,
        tied_lm_head: bool = True,
        seed: int = 42,
        bridge_filename: str = "morph_hrr_bridge.npz",
        **kwargs: Any,
    ) -> None:
        self.base_model_id = str(base_model_id)
        self.base_config = dict(base_config or {})
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.keep_top_k = int(keep_top_k)
        self.hrr_dim = int(hrr_dim)
        self.mode = str(mode)
        self.mlp_hidden_dim = int(mlp_hidden_dim)
        self.use_clifford = bool(use_clifford)
        self.norm_match = bool(norm_match)
        self.tied_lm_head = bool(tied_lm_head)
        self.seed = int(seed)
        self.bridge_filename = str(bridge_filename)
        super().__init__(vocab_size=self.vocab_size, hidden_size=self.hidden_size, **kwargs)
'''


MODELING_MORPH_HRR_PY = '''"""HuggingFace AutoModelForCausalLM wrapper for MorphHRR distilled models."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from transformers import AutoConfig, AutoModelForCausalLM, GenerationMixin, PreTrainedModel
    from transformers.modeling_outputs import CausalLMOutputWithPast
except ImportError:  # pragma: no cover
    AutoConfig = None
    AutoModelForCausalLM = None
    GenerationMixin = object
    PreTrainedModel = nn.Module
    CausalLMOutputWithPast = dict

from .configuration_morph_hrr import MorphHRRConfig


def _segment_word(word: str) -> tuple[str, str, str]:
    try:
        from morph_hrr.morphemes import segment

        return segment(word)
    except ImportError:
        prefixes = ("un", "re", "dis", "pre", "mis", "non", "over", "under", "inter", "trans", "super", "micro")
        suffixes = ("ization", "ation", "able", "ible", "ment", "ness", "less", "fully", "ing", "ed", "er", "ly", "es", "s")
        low = word.lower()
        p, s = "", ""
        for cand in prefixes:
            if low.startswith(cand) and len(low) - len(cand) >= 3:
                p = cand
                low = low[len(cand) :]
                break
        for cand in suffixes:
            if low.endswith(cand) and len(low) - len(cand) >= 3:
                s = cand
                low = low[: -len(cand)]
                break
        return p, low, s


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


def _torch_bind(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    dim = a.shape[-1]
    return torch.fft.irfft(torch.fft.rfft(a.float(), dim=-1) * torch.fft.rfft(b.float(), dim=-1), n=dim, dim=-1)


class _CliffordTorusAffine(nn.Module):
    def __init__(self, num_embeddings: int, dim: int, seed: int = 0) -> None:
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.dim = int(dim)
        self.is_even = (self.dim % 2) == 0
        n_phases = (self.dim // 2 - 1) if self.is_even else (self.dim // 2)
        self.phases = nn.Parameter(torch.zeros(self.num_embeddings, n_phases, dtype=torch.float32))
        gen = torch.Generator().manual_seed(seed)
        self.register_buffer("dc_sign", torch.randint(0, 2, (self.num_embeddings, 1), generator=gen).float() * 2.0 - 1.0)
        if self.is_even:
            self.register_buffer("nyq_sign", torch.randint(0, 2, (self.num_embeddings, 1), generator=gen).float() * 2.0 - 1.0)

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        ph = self.phases[indices].float()
        dc_s = self.dc_sign[indices].float()
        dc = torch.complex(dc_s, torch.zeros_like(dc_s))
        interior = torch.complex(torch.cos(ph), torch.sin(ph))
        if self.is_even:
            nyq_s = self.nyq_sign[indices].float()
            nyq = torch.complex(nyq_s, torch.zeros_like(nyq_s))
            spec = torch.cat([dc, interior, nyq], dim=-1)
        else:
            spec = torch.cat([dc, interior], dim=-1)
        return torch.fft.irfft(spec, n=self.dim, dim=-1)


class _SwiGLUResidualBlock(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.w_gate_up = nn.Linear(d_model, 2 * hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        gate, up = self.w_gate_up(h).chunk(2, dim=-1)
        return x + self.w_down(F.silu(gate) * up)


class MorphHRREmbedderRuntime(nn.Module):
    """Runtime compressed embedding module reconstructed from ``morph_hrr_bridge.npz``."""

    def __init__(self, config: MorphHRRConfig) -> None:
        super().__init__()
        self.config = config
        self.d_model = config.hidden_size
        self.hrr_dim = config.hrr_dim
        self.keep_top_k = config.keep_top_k
        self.vocab_size = config.vocab_size
        self.n_tail = max(0, self.vocab_size - self.keep_top_k)

        self.linear = nn.Linear(self.hrr_dim, self.d_model, bias=True)
        self.swiglu_1 = _SwiGLUResidualBlock(self.d_model, config.mlp_hidden_dim)
        self.swiglu_2 = _SwiGLUResidualBlock(self.d_model, config.mlp_hidden_dim)

        self.register_buffer("prefix_role", torch.zeros(self.hrr_dim, dtype=torch.float32))
        self.register_buffer("suffix_role", torch.zeros(self.hrr_dim, dtype=torch.float32))
        if config.use_clifford:
            try:
                from morph_hrr.nn import DEFAULT_TOP_MORPHEMES
            except ImportError:
                DEFAULT_TOP_MORPHEMES = ("<none>", "un", "re", "dis", "pre", "mis", "non", "over", "under", "inter", "trans", "super", "micro", "ing", "ed", "er", "ly", "tion", "ation", "ment", "ness", "able", "ible", "less", "ous", "ive", "al", "es", "s")

            self.morpheme_vocab = DEFAULT_TOP_MORPHEMES
            self.morpheme_to_id = {m: i for i, m in enumerate(self.morpheme_vocab)}
            self.morpheme_emb = _CliffordTorusAffine(len(self.morpheme_vocab), self.hrr_dim, seed=config.seed + 777)
            self.morpheme_gate = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        else:
            self.morpheme_vocab = ()
            self.morpheme_to_id = {}
            self.morpheme_emb = None
            self.morpheme_gate = None

        self.register_buffer("top_embeddings", torch.zeros((self.keep_top_k, self.d_model), dtype=torch.float16))
        self.register_buffer("special_ids", torch.zeros(0, dtype=torch.long))
        self.register_buffer("special_embeddings", torch.zeros((0, self.d_model), dtype=torch.float16))
        self.register_buffer("tail_target_norms", torch.ones(max(self.n_tail, 1), dtype=torch.float16))
        self.register_buffer("tail_log_scale", torch.zeros(max(self.n_tail, 1), dtype=torch.float16))
        self.register_buffer("mean_tail_norm", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("global_tail_log_scale", torch.tensor(0.0, dtype=torch.float32))

        self.vocab_tokens: list[str] = []
        self._encoder: Any = None
        self._lm_head_cache: torch.Tensor | None = None

    def load_bridge_npz(self, npz_path: str | Path) -> None:
        data = np.load(npz_path, allow_pickle=True)
        self.vocab_tokens = [str(t) for t in data["vocab_tokens"].tolist()]
        self.top_embeddings = torch.from_numpy(data["top_embeddings"]).to(self.linear.weight.device)
        sp_ids = torch.from_numpy(data["special_ids"]).long().to(self.linear.weight.device)
        sp_emb = torch.from_numpy(data["special_embeddings"]).to(self.linear.weight.device)
        self.special_ids = sp_ids
        self.special_embeddings = sp_emb
        self.tail_target_norms = torch.from_numpy(data["tail_target_norms"]).to(self.linear.weight.device)
        self.tail_log_scale = torch.from_numpy(data["tail_log_scale"]).to(self.linear.weight.device)
        self.mean_tail_norm = torch.tensor(float(data["mean_tail_norm"][0]), dtype=torch.float32, device=self.linear.weight.device)
        self.global_tail_log_scale = torch.tensor(float(data["global_tail_log_scale"][0]), dtype=torch.float32, device=self.linear.weight.device)

        try:
            from morph_hrr.bridge import _FastBatchMorphEncoder

            self._encoder = _FastBatchMorphEncoder(dim=self.hrr_dim, mode=self.config.mode, seed=self.config.seed)
        except ImportError:
            self._encoder = None
        self._lm_head_cache = None

    def _encode_tokens_np(self, tokens: Sequence[str]) -> np.ndarray:
        if self._encoder is not None:
            return self._encoder.encode_batch(tokens)
        raise RuntimeError("morph_hrr is required to encode tail/OOV tokens on the fly (`pip install morph-hrr`).")

    def synthesize_strings(self, tokens: Sequence[str], target_norms: torch.Tensor | None = None, row_logs: torch.Tensor | None = None) -> torch.Tensor:
        device = self.linear.weight.device
        dtype = self.linear.weight.dtype
        x = torch.from_numpy(self._encode_tokens_np(tokens)).to(device=device, dtype=dtype)

        if self.morpheme_emb is not None and self.morpheme_gate is not None:
            p_ids, s_ids = [], []
            for tok in tokens:
                clean = tok.lstrip("Ġ▁ ")
                p, _, s = _segment_word(clean)
                p_ids.append(self.morpheme_to_id.get(p, 0) if p else 0)
                s_ids.append(self.morpheme_to_id.get(s, 0) if s else 0)
            pt = torch.tensor(p_ids, dtype=torch.long, device=device)
            st = torch.tensor(s_ids, dtype=torch.long, device=device)
            res = (pt > 0).unsqueeze(-1).float() * _torch_bind(self.morpheme_emb(pt), self.prefix_role.float())
            res = res + (st > 0).unsqueeze(-1).float() * _torch_bind(self.morpheme_emb(st), self.suffix_role.float())
            x = F.normalize(x.float() + torch.tanh(self.morpheme_gate.float()) * 0.25 * res, p=2, dim=-1, eps=1e-6).to(dtype)

        h = self.swiglu_2(self.swiglu_1(self.linear(x)))
        if self.config.norm_match:
            nb = self.mean_tail_norm if target_norms is None else target_norms.float()
            gs = torch.exp(torch.clamp(self.global_tail_log_scale, -1.5, 1.5))
            sc = nb * (torch.exp(torch.clamp(row_logs.float(), -1.5, 1.5)) if row_logs is not None else 1.0) * gs
            h = (F.normalize(h.float(), p=2, dim=-1, eps=1e-6) * sc.unsqueeze(-1)).to(dtype)
        return h

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        device = self.linear.weight.device
        dtype = self.linear.weight.dtype
        flat = input_ids.reshape(-1)
        out = torch.empty((flat.numel(), self.d_model), dtype=dtype, device=device)
        is_tail = flat >= self.keep_top_k
        head_mask = ~is_tail
        if head_mask.any():
            out[head_mask] = self.top_embeddings[flat[head_mask]].to(dtype)
        if is_tail.any():
            tail_ids = flat[is_tail]
            uniq_ids, inv = torch.unique(tail_ids, return_inverse=True)
            offsets = uniq_ids - self.keep_top_k
            toks = [self.vocab_tokens[int(i.item())] for i in uniq_ids]
            synth = self.synthesize_strings(
                toks,
                target_norms=self.tail_target_norms[offsets],
                row_logs=self.tail_log_scale[offsets],
            )
            for pos, sp_tid in enumerate(self.special_ids.tolist()):
                m = uniq_ids == sp_tid
                if m.any():
                    synth[m] = self.special_embeddings[pos].to(dtype)
            out[is_tail] = synth[inv]
        return out.view(*input_ids.shape, self.d_model)

    @torch.no_grad()
    def get_lm_head_weight(self, chunk_size: int = 8192) -> torch.Tensor:
        if self._lm_head_cache is not None and self._lm_head_cache.device == self.linear.weight.device:
            return self._lm_head_cache
        dtype = self.linear.weight.dtype
        device = self.linear.weight.device
        head = self.top_embeddings.to(dtype=dtype, device=device)
        if self.n_tail == 0:
            self._lm_head_cache = head
            return head
        parts = [head]
        for start in range(0, self.n_tail, chunk_size):
            end = min(start + chunk_size, self.n_tail)
            toks = self.vocab_tokens[self.keep_top_k + start : self.keep_top_k + end]
            norms = self.tail_target_norms[start:end]
            rlogs = self.tail_log_scale[start:end]
            parts.append(self.synthesize_strings(toks, target_norms=norms, row_logs=rlogs))
        full = torch.cat(parts, dim=0)
        for pos, sp_tid in enumerate(self.special_ids.tolist()):
            full[sp_tid] = self.special_embeddings[pos].to(dtype=dtype, device=device)
        self._lm_head_cache = full
        return full


class MorphHRRForCausalLM(PreTrainedModel, GenerationMixin):  # type: ignore[misc]
    """Drop-in HuggingFace CausalLM powered by MorphHRR compressed embeddings."""

    config_class = MorphHRRConfig
    _keys_to_ignore_on_load_missing = [
        r"backbone\\..*embed_tokens\\.weight",
        r"backbone\\.lm_head\\.weight",
    ]

    def __init__(self, config: MorphHRRConfig) -> None:
        super().__init__(config)
        self.morph_embedder = MorphHRREmbedderRuntime(config)
        self.backbone: nn.Module | None = None
        if AutoConfig is not None and AutoModelForCausalLM is not None and config.base_config:
            mt = config.base_config.get("model_type")
            if mt:
                base_cfg = AutoConfig.for_model(
                    mt, **{k: v for k, v in config.base_config.items() if k != "model_type"}
                )
                self.backbone = AutoModelForCausalLM.from_config(base_cfg)
                if hasattr(self.backbone, "set_input_embeddings"):
                    self.backbone.set_input_embeddings(self.morph_embedder)

    def get_input_embeddings(self) -> nn.Module:
        return self.morph_embedder

    def encode_oov(self, word: str) -> torch.Tensor:
        """Synthesize a single continuous embedding vector for any OOV/typo word."""
        return self.morph_embedder.synthesize_strings([word])[0]

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str | Path, *args: Any, **kwargs: Any) -> "MorphHRRForCausalLM":
        model = super().from_pretrained(pretrained_model_name_or_path, *args, **kwargs)
        p = Path(pretrained_model_name_or_path)
        npz_path = p / model.config.bridge_filename
        if not npz_path.exists():
            from huggingface_hub import hf_hub_download

            npz_path = Path(hf_hub_download(str(pretrained_model_name_or_path), model.config.bridge_filename))
        model.morph_embedder.load_bridge_npz(npz_path)
        return model

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        **kwargs: Any,
    ) -> CausalLMOutputWithPast:
        if inputs_embeds is None:
            assert input_ids is not None
            inputs_embeds = self.morph_embedder(input_ids)
        assert self.backbone is not None, "Backbone model is not initialized."
        inner = getattr(self.backbone, "model", getattr(self.backbone, "transformer", self.backbone))
        out = inner(inputs_embeds=inputs_embeds, attention_mask=attention_mask, **kwargs)
        logits = F.linear(out.last_hidden_state, self.morph_embedder.get_lm_head_weight())
        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        return CausalLMOutputWithPast(loss=loss, logits=logits, past_key_values=getattr(out, "past_key_values", None))
'''


# ---------------------------------------------------------------------------
# Model Card Generator
# ---------------------------------------------------------------------------

def build_model_card(
    morph_cfg: dict[str, Any],
    report: dict[str, Any],
    repo_id: str | None = None,
) -> str:
    base_id = morph_cfg.get("base_model_id", "Qwen/Qwen3-0.6B")
    model_name = repo_id or f"thebasedcapital/{base_id.split('/')[-1]}-MorphHRR"
    comp = report.get("compression", {})
    after = report.get("after_distillation", {})
    tied = after.get("tied_norm_matched", {})
    typo = after.get("typo_oov_healing", {})
    morph = after.get("morphology_probing", {})
    train_info = report.get("training", {})

    return f"""---
library_name: transformers
pipeline_tag: text-generation
base_model: {base_id}
tags:
  - morph-hrr
  - holographic-embeddings
  - distillation
  - oov-healing
  - compression
license: mit
---

# {model_name}

**MorphHRR** distilled version of [`{base_id}`](https://huggingface.co/{base_id}), replacing the large tail vocabulary embedding matrix with a compact **compositional Holographic Reduced Representation (`osc`) + Residual SwiGLU + Clifford-Torus affix residual + per-row norm-matching** synthesizer trained via teacher-student KL distillation and typo/OOV healing consistency.

- **Repository & Paper/Code:** [github.com/thebasedcapital/morph-hrr](https://github.com/thebasedcapital/morph-hrr)

## Verified Evaluation Metrics

| Metric | Value |
| --- | --- |
| Vocabulary / Hidden Dim | `{comp.get("vocab_size", "N/A")}` × `{comp.get("d_model", "N/A")}` (keep top-K = `{comp.get("keep_top_k", "N/A")}`) |
| Embedding Table Size (BF16) | `{comp.get("original_bf16_mb", "N/A")} MB` → **`{comp.get("compressed_mb", "N/A")} MB`** (**{comp.get("compression_ratio_vs_bf16", "N/A")}×** vs BF16, **{comp.get("compression_ratio_vs_fp32", "N/A")}×** vs FP32) |
| Teacher vs Student Perplexity (Tied `lm_head`) | `{tied.get("teacher_ppl", "N/A")}` → `{tied.get("student_ppl", "N/A")}` (`Δ = {tied.get("ppl_delta", "N/A")}`) |
| Clean Top-1 Agreement / Mean KL | `{tied.get("top1_agreement", "N/A")}` / `{tied.get("mean_kl", "N/A")}` |
| Typo/OOV Mean KL (Shattered → MorphHRR Healed) | `{typo.get("bpe_shattered_mean_kl", "N/A")}` → **`{typo.get("morph_hrr_healed_mean_kl", "N/A")}`** |
| Typo/OOV Top-1 Recovery (Shattered → Healed) | `{typo.get("bpe_shattered_top1_recovery", "N/A")}` → **`{typo.get("morph_hrr_healed_top1_recovery", "N/A")}`** |
| Tail Morphology Probing (Cosine / Top-1 / Top-5) | `{morph.get("mean_cosine", "N/A")}` / `{morph.get("top1_retrieval", "N/A")}` / `{morph.get("top5_retrieval", "N/A")}` |
| Distillation Steps / Final Loss | `{train_info.get("steps", "N/A")}` steps / `{train_info.get("final_loss", "N/A")}` |

## Quickstart (3 Lines)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "{model_name}"
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, trust_remote_code=True).cuda()

inputs = tokenizer("The engineer disconnected the malfunctioning sensor and", return_tensors="pt").to("cuda")
out = model.generate(**inputs, max_new_tokens=32)
print(tokenizer.decode(out[0], skip_special_tokens=True))
```

## Architecture Highlights

1. **Exact Head + Holographic Tail (`{comp.get("keep_top_k", 8192)}` + OSC `{comp.get("hrr_dim", 2048)}`)**: Frequent tokens keep exact FP16/BF16 rows while rare tail tokens and arbitrary OOV strings are synthesized from morphological `prefix + root + suffix` Orthogonal Subspace Carving vectors.
2. **Per-Row Norm-Matching for Tied `lm_head`**: Preserves teacher per-token L2 norms (`row_norm * exp(log_scale)`) so the compressed embedding table works natively as a tied output projection without softmax norm-shift collapse.
3. **Continuous Typo/OOV Healing**: Trained with 30% batch Typo/OOV Consistency Loss so noisy or BPE-shattered words map smoothly onto the clean semantic manifold.
"""


# ---------------------------------------------------------------------------
# Export Pipeline
# ---------------------------------------------------------------------------

_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
    "added_tokens.json",
)


def export_hf_repository(
    checkpoint_dir: Path,
    out_dir: Path,
    push_to_hub: str | None = None,
    private: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)

    morph_cfg = json.loads((checkpoint_dir / "morph_config.json").read_text(encoding="utf-8"))
    eval_report = json.loads((checkpoint_dir / "eval_report.json").read_text(encoding="utf-8"))
    ckpt = torch.load(checkpoint_dir / "checkpoint.pt", map_location="cpu", weights_only=False)

    # 1. Copy morph_hrr_bridge.npz & tokenizer files
    shutil.copy2(checkpoint_dir / "morph_hrr_bridge.npz", out_dir / "morph_hrr_bridge.npz")
    copied_tok_files: list[str] = []
    for fname in _TOKENIZER_FILES:
        src = checkpoint_dir / fname
        if src.exists():
            shutil.copy2(src, out_dir / fname)
            copied_tok_files.append(fname)

    # 2. Build unified model.safetensors (morph_embedder.* + backbone.*)
    tensors: dict[str, torch.Tensor] = {}
    for k, v in ckpt.get("embed_state", {}).items():
        tensors[f"morph_embedder.{k}"] = v
    for k, v in ckpt.get("backbone_state", {}).items():
        tensors[f"backbone.{k}"] = v
    safetensors_path = out_dir / "model.safetensors"
    save_safetensors_dict(tensors, safetensors_path)

    # 3. Write configuration_morph_hrr.py & modeling_morph_hrr.py
    (out_dir / "configuration_morph_hrr.py").write_text(CONFIGURATION_MORPH_HRR_PY, encoding="utf-8")
    (out_dir / "modeling_morph_hrr.py").write_text(MODELING_MORPH_HRR_PY, encoding="utf-8")

    # 4. Write HuggingFace config.json with auto_map
    hf_config = {
        "architectures": ["MorphHRRForCausalLM"],
        "model_type": "morph_hrr",
        "auto_map": {
            "AutoConfig": "configuration_morph_hrr.MorphHRRConfig",
            "AutoModelForCausalLM": "modeling_morph_hrr.MorphHRRForCausalLM",
        },
        "base_model_id": morph_cfg["base_model_id"],
        "base_config": morph_cfg["base_config"],
        "vocab_size": morph_cfg["vocab_size"],
        "hidden_size": morph_cfg["d_model"],
        "keep_top_k": morph_cfg["keep_top_k"],
        "hrr_dim": morph_cfg["hrr_dim"],
        "mode": morph_cfg["mode"],
        "mlp_hidden_dim": morph_cfg["mlp_hidden_dim"],
        "use_clifford": morph_cfg["use_clifford"],
        "norm_match": morph_cfg["norm_match"],
        "tied_lm_head": morph_cfg["tied_lm_head"],
        "seed": morph_cfg["seed"],
        "bridge_filename": "morph_hrr_bridge.npz",
        "torch_dtype": "bfloat16",
    }
    (out_dir / "config.json").write_text(json.dumps(hf_config, indent=2), encoding="utf-8")
    shutil.copy2(checkpoint_dir / "eval_report.json", out_dir / "eval_report.json")

    # 5. Write polished HF Model Card README.md
    readme_txt = build_model_card(morph_cfg, eval_report, repo_id=push_to_hub)
    (out_dir / "README.md").write_text(readme_txt, encoding="utf-8")

    # Validate generated files locally
    for py_name in ("configuration_morph_hrr.py", "modeling_morph_hrr.py"):
        ast.parse((out_dir / py_name).read_text(encoding="utf-8"), filename=py_name)
    st_header = read_safetensors_header(safetensors_path)
    n_tensors = sum(1 for k in st_header if k != "__metadata__")

    if push_to_hub:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id=push_to_hub, exist_ok=True, private=private)
        api.upload_folder(
            folder_path=str(out_dir),
            repo_id=push_to_hub,
            commit_message=f"Upload {push_to_hub} (MorphHRR distilled from {morph_cfg['base_model_id']})",
        )
        print(f"[Hub] Pushed exported repository to https://huggingface.co/{push_to_hub}")

    files = sorted(p.name for p in out_dir.iterdir() if p.is_file())
    summary = {
        "out_dir": str(out_dir),
        "files": files,
        "safetensors_tensor_count": n_tensors,
        "safetensors_mb": round(safetensors_path.stat().st_size / (1024 * 1024), 3),
        "bridge_npz_mb": round((out_dir / "morph_hrr_bridge.npz").stat().st_size / (1024 * 1024), 3),
        "copied_tokenizer_files": copied_tok_files,
        "pushed_to_hub": push_to_hub,
    }
    print(f"[Export] Validated HF repo at {out_dir}: {files} ({n_tensors} tensors in model.safetensors)")
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Export a trained MorphHRR checkpoint as a HuggingFace Hub repository.")
    p.add_argument("--checkpoint_dir", type=str, default=None, help="Directory produced by train_hf_morph_hrr.py.")
    p.add_argument("--out_dir", type=str, default="./hf_export", help="Destination HuggingFace repository folder.")
    p.add_argument("--push_to_hub", type=str, default=None, help="Optional HF repo ID (e.g. thebasedcapital/Qwen3-0.6B-MorphHRR).")
    p.add_argument("--private", action="store_true", help="Create private HF Hub repo when pushing.")
    p.add_argument("--dry_run", action="store_true", help="Export and validate using an existing or synthetic dry-run checkpoint.")
    args = p.parse_args(argv)

    out_dir = Path(args.out_dir)
    if args.dry_run and (args.checkpoint_dir is None or not Path(args.checkpoint_dir).exists()):
        from train_hf_morph_hrr import parse_args as train_parse, run_distillation

        with tempfile.TemporaryDirectory(prefix="morph_hrr_export_dry_") as tmp_ckpt:
            run_distillation(train_parse(["--dry_run", "--steps", "10", "--output_dir", tmp_ckpt]))
            summary = export_hf_repository(Path(tmp_ckpt), out_dir, push_to_hub=None)
    else:
        if args.checkpoint_dir is None:
            raise ValueError("--checkpoint_dir is required unless --dry_run is specified.")
        summary = export_hf_repository(
            Path(args.checkpoint_dir),
            out_dir,
            push_to_hub=args.push_to_hub,
            private=args.private,
        )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
