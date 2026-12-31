"""Real pretrained LLM forward-pass evaluation, compressed embeddings, and live OOV injection.

Zero-dependency pure-PyTorch/Python implementation for evaluating MorphHRR against
real pretrained weights (``SmolLM2-135M.safetensors``) and real BPE vocab/merges
extracted directly from GGUF metadata (``SmolLM2-360M-Instruct-Q8_0.gguf``):

- ``GGUFBpeTokenizer``: Pure-Python GPT-2/SmolLM2 byte-level BPE tokenizer parsed
  directly from GGUF ``tokenizer.ggml.tokens`` and ``tokenizer.ggml.merges``.
- ``SmolLM2Model``: Exact 30-layer Llama-style GQA + RoPE + SwiGLU + RMSNorm
  Transformer loaded directly from ``.safetensors`` via ``struct``/``json``/``torch``,
  supporting both ``forward(input_ids, ...)`` and ``forward_embeds(inputs_embeds, ...)``.
- ``MorphHRRCompressedEmbedLayer``: Drop-in PyTorch ``nn.Module`` wrapping
  ``CompressedEmbeddingTable`` with exact head lookup, MorphHRR tail synthesis,
  and an optional lightweight rank-16 + affine KL-distillation calibration adapter.
- ``LiveOOVInjector``: Intercepts BPE-shattered OOV/typo words in a prompt and
  injects single synthesized ``PretrainedEmbeddingBridge.synthesize_hybrid`` vectors
  directly into ``inputs_embeds``.
"""
from __future__ import annotations

import json
import math
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .bridge import CompressedEmbeddingTable, PretrainedEmbeddingBridge, _parse_vocab_token
from .morphemes import segment

# ---------------------------------------------------------------------------
# Zero-dependency GGUF BPE Tokenizer
# ---------------------------------------------------------------------------

_GGUF_TYPE_FMT: dict[int, tuple[str, int]] = {
    0: ("<B", 1),
    1: ("<b", 1),
    2: ("<H", 2),
    3: ("<h", 2),
    4: ("<I", 4),
    5: ("<i", 4),
    6: ("<f", 4),
    7: ("<?", 1),
    10: ("<Q", 8),
    11: ("<q", 8),
    12: ("<d", 8),
}


def _read_gguf_str(f: Any) -> str:
    (length,) = struct.unpack("<Q", f.read(8))
    return f.read(length).decode("utf-8", errors="replace")


def _read_gguf_value(f: Any, vtype: int) -> Any:
    if vtype == 8:
        return _read_gguf_str(f)
    if vtype == 9:
        etype, length = struct.unpack("<IQ", f.read(12))
        if etype in _GGUF_TYPE_FMT:
            fmt, sz = _GGUF_TYPE_FMT[etype]
            raw = f.read(sz * length)
            return [val[0] for val in struct.iter_unpack(fmt, raw)]
        return [_read_gguf_value(f, etype) for _ in range(length)]
    if vtype in _GGUF_TYPE_FMT:
        fmt, sz = _GGUF_TYPE_FMT[vtype]
        return struct.unpack(fmt, f.read(sz))[0]
    raise ValueError(f"Unsupported GGUF metadata type: {vtype}")


def _bytes_to_unicode() -> dict[int, str]:
    """Exact GPT-2 byte-to-unicode bijection."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


class GGUFBpeTokenizer:
    """Zero-dependency GPT-2/SmolLM2 byte-level BPE tokenizer loaded from GGUF."""

    # Matches SmolLM2 / Llama3 pre-tokenization (single-digit splitting, contractions, words, punct)
    _PRETOKEN_RE = re.compile(
        r"'(?:[sStTdDmM]|[rR][eE]|[vV][eE]|[lL][lL])"
        r"| ?[^\W\d_]+"
        r"| ?[0-9]"
        r"| ?(?:[^\s\w]|_)+"
        r"|\s+(?!\S)"
        r"|\s+"
    )

    def __init__(
        self,
        tokens: list[str],
        merges: list[str],
        token_types: list[int] | None = None,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        unk_token_id: int = 0,
        pad_token_id: int = 2,
    ) -> None:
        self.tokens = list(tokens)
        self.merges = list(merges)
        self.token_types = list(token_types) if token_types is not None else None
        self.vocab_size = len(self.tokens)
        self.bos_token_id = int(bos_token_id)
        self.eos_token_id = int(eos_token_id)
        self.unk_token_id = int(unk_token_id)
        self.pad_token_id = int(pad_token_id)

        self.token_to_id: dict[str, int] = {tok: i for i, tok in enumerate(self.tokens)}
        self.bpe_ranks: dict[tuple[str, str], int] = {}
        for rank, merge in enumerate(self.merges):
            parts = merge.split(" ")
            if len(parts) == 2:
                self.bpe_ranks[(parts[0], parts[1])] = rank

        self.byte_encoder = _bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
        self._bpe_cache: dict[str, tuple[str, ...]] = {}

        if self.token_types is not None:
            specials = [
                tok for tok, ttype in zip(self.tokens, self.token_types) if int(ttype) != 1
            ]
        else:
            specials = [
                tok for tok in self.tokens if tok.startswith("<") and tok.endswith(">") and len(tok) >= 3
            ]
        self.special_tokens: set[str] = set(specials)
        if specials:
            escaped = sorted((re.escape(s) for s in specials), key=len, reverse=True)
            self._special_re: re.Pattern[str] | None = re.compile("(" + "|".join(escaped) + ")")
        else:
            self._special_re = None

    @classmethod
    def from_gguf(cls, gguf_path: str | Path) -> "GGUFBpeTokenizer":
        """Load BPE vocabulary, merges, and special token metadata from a GGUF file."""
        path = Path(gguf_path)
        wanted = {
            "tokenizer.ggml.tokens",
            "tokenizer.ggml.merges",
            "tokenizer.ggml.token_type",
            "tokenizer.ggml.bos_token_id",
            "tokenizer.ggml.eos_token_id",
            "tokenizer.ggml.unknown_token_id",
            "tokenizer.ggml.padding_token_id",
        }
        meta: dict[str, Any] = {}
        with path.open("rb") as f:
            magic = f.read(4)
            if magic != b"GGUF":
                raise ValueError(f"Not a GGUF file ({path}): {magic!r}")
            version, _n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
            if version not in (2, 3):
                raise ValueError(f"Unsupported GGUF version {version} in {path}")
            for _ in range(n_kv):
                key = _read_gguf_str(f)
                (vtype,) = struct.unpack("<I", f.read(4))
                if key in wanted:
                    meta[key] = _read_gguf_value(f, vtype)
                    if len(meta) == len(wanted):
                        break
                else:
                    # Skip unneeded value
                    _read_gguf_value(f, vtype)

        if "tokenizer.ggml.tokens" not in meta or "tokenizer.ggml.merges" not in meta:
            raise KeyError(f"Missing tokens or merges in GGUF file {path}")

        return cls(
            tokens=[str(t) for t in meta["tokenizer.ggml.tokens"]],
            merges=[str(m) for m in meta["tokenizer.ggml.merges"]],
            token_types=[int(x) for x in meta["tokenizer.ggml.token_type"]]
            if "tokenizer.ggml.token_type" in meta
            else None,
            bos_token_id=int(meta.get("tokenizer.ggml.bos_token_id", 1)),
            eos_token_id=int(meta.get("tokenizer.ggml.eos_token_id", 2)),
            unk_token_id=int(meta.get("tokenizer.ggml.unknown_token_id", 0)),
            pad_token_id=int(meta.get("tokenizer.ggml.padding_token_id", 2)),
        )

    def bpe(self, token: str) -> tuple[str, ...]:
        """Apply exact ranked BPE merges to a byte-encoded chunk."""
        cached = self._bpe_cache.get(token)
        if cached is not None:
            return cached
        word = tuple(token)
        if len(word) <= 1:
            self._bpe_cache[token] = word
            return word

        ranks = self.bpe_ranks
        while True:
            best_pair: tuple[str, str] | None = None
            best_rank = float("inf")
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                r = ranks.get(pair)
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            first, second = best_pair
            new_word: list[str] = []
            i = 0
            n = len(word)
            while i < n:
                if i < n - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break

        self._bpe_cache[token] = word
        return word

    def pretokenize_with_ids(self, text: str) -> list[tuple[str, list[int], bool]]:
        """Split text into ``(chunk_text, token_ids, is_special)`` entries."""
        if not text:
            return []
        segments = (
            self._special_re.split(text) if self._special_re is not None else [text]
        )
        out: list[tuple[str, list[int], bool]] = []
        for seg in segments:
            if not seg:
                continue
            if seg in self.special_tokens:
                tid = self.token_to_id.get(seg, self.unk_token_id)
                out.append((seg, [tid], True))
                continue
            for chunk in self._PRETOKEN_RE.findall(seg):
                u = "".join(self.byte_encoder[b] for b in chunk.encode("utf-8"))
                pieces = self.bpe(u)
                ids = [self.token_to_id.get(p, self.unk_token_id) for p in pieces]
                out.append((chunk, ids, False))
        return out

    def encode(self, text: str, add_bos: bool = False) -> list[int]:
        """Encode string into SmolLM2 token IDs."""
        ids: list[int] = [self.bos_token_id] if add_bos else []
        for _chunk, chunk_ids, _is_spec in self.pretokenize_with_ids(text):
            ids.extend(chunk_ids)
        return ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        """Decode token IDs back to UTF-8 text."""
        parts: list[str] = []
        byte_buf: list[int] = []

        def _flush_bytes() -> None:
            if byte_buf:
                parts.append(bytes(byte_buf).decode("utf-8", errors="replace"))
                byte_buf.clear()

        for tid in ids:
            idx = int(tid)
            if idx < 0 or idx >= self.vocab_size:
                continue
            tok = self.tokens[idx]
            if tok in self.special_tokens:
                if not skip_special_tokens:
                    _flush_bytes()
                    parts.append(tok)
                continue
            for ch in tok:
                b = self.byte_decoder.get(ch)
                if b is not None:
                    byte_buf.append(b)
                else:
                    _flush_bytes()
                    parts.append(ch)
        _flush_bytes()
        return "".join(parts)


# ---------------------------------------------------------------------------
# Pure-PyTorch SmolLM2-135M Model + Zero-Dependency Safetensors Loader
# ---------------------------------------------------------------------------

@dataclass
class SmolLM2Config:
    vocab_size: int = 49152
    hidden_size: int = 576
    intermediate_size: int = 1536
    num_hidden_layers: int = 30
    num_attention_heads: int = 9
    num_key_value_heads: int = 3
    head_dim: int = 64
    rms_norm_eps: float = 1e-5
    rope_theta: float = 100000.0
    max_position_embeddings: int = 8192


class RMSNorm(nn.Module):
    """Llama-style RMSNorm computed in float32 for numerical fidelity."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class SmolLM2Attention(nn.Module):
    """Grouped-Query Attention (9 Q heads, 3 KV heads) with RoPE."""

    def __init__(self, cfg: SmolLM2Config) -> None:
        super().__init__()
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.head_dim = cfg.head_dim
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        self.q_proj = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q = (q.float() * cos + _rotate_half(q.float()) * sin).to(x.dtype)
        k = (k.float() * cos + _rotate_half(k.float()) * sin).to(x.dtype)

        if self.num_kv_groups > 1:
            k = k.repeat_interleave(self.num_kv_groups, dim=1)
            v = v.repeat_interleave(self.num_kv_groups, dim=1)

        scores = (q @ k.transpose(-2, -1)) * self.scale + attn_mask
        probs = F.softmax(scores.float(), dim=-1).to(x.dtype)
        out = (probs @ v).transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        return self.o_proj(out)


class SmolLM2MLP(nn.Module):
    """SwiGLU MLP."""

    def __init__(self, cfg: SmolLM2Config) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class SmolLM2DecoderLayer(nn.Module):
    """Single pre-norm Transformer decoder block."""

    def __init__(self, cfg: SmolLM2Config) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.self_attn = SmolLM2Attention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = SmolLM2MLP(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, attn_mask)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


def load_safetensors_state_dict(
    safetensors_path: str | Path,
    dtype: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor]:
    """Load all tensors from a ``.safetensors`` file without the ``safetensors`` library."""
    path = Path(safetensors_path)
    with path.open("rb") as f:
        (header_len,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(header_len).decode("utf-8"))
        data_bytes = f.read()

    mv = memoryview(data_bytes)
    tensors: dict[str, torch.Tensor] = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        dt_str = str(meta["dtype"]).upper()
        shape = tuple(int(s) for s in meta["shape"])
        start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        buf = bytearray(mv[start:end])
        if dt_str == "BF16":
            t = torch.frombuffer(buf, dtype=torch.bfloat16).reshape(shape).to(dtype).clone()
        elif dt_str == "F16":
            t = torch.frombuffer(buf, dtype=torch.float16).reshape(shape).to(dtype).clone()
        elif dt_str == "F32":
            t = torch.frombuffer(buf, dtype=torch.float32).reshape(shape).to(dtype).clone()
        elif dt_str == "F64":
            t = torch.frombuffer(buf, dtype=torch.float64).reshape(shape).to(dtype).clone()
        else:
            raise ValueError(f"Unsupported dtype {dt_str!r} for tensor {name!r}")
        tensors[name] = t
    return tensors


class SmolLM2Model(nn.Module):
    """Pure-PyTorch 30-layer SmolLM2-135M with tied lm_head and continuous embed injection."""

    def __init__(self, config: SmolLM2Config | None = None) -> None:
        super().__init__()
        self.config = config or SmolLM2Config()
        cfg = self.config
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(
            [SmolLM2DecoderLayer(cfg) for _ in range(cfg.num_hidden_layers)]
        )
        self.norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

        inv_freq = 1.0 / (
            cfg.rope_theta
            ** (torch.arange(0, cfg.head_dim, 2, dtype=torch.float32) / float(cfg.head_dim))
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._rope_cache: tuple[int, torch.device, torch.Tensor, torch.Tensor] | None = None

    @classmethod
    def from_safetensors(
        cls,
        safetensors_path: str | Path,
        rope_theta: float = 100000.0,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> "SmolLM2Model":
        """Load SmolLM2-135M directly from safetensors weights."""
        raw = load_safetensors_state_dict(safetensors_path, dtype=dtype)
        vocab_size, hidden_size = raw["model.embed_tokens.weight"].shape
        layer_indices = {
            int(k.split(".")[2]) for k in raw if k.startswith("model.layers.")
        }
        n_layers = max(layer_indices) + 1
        intermediate_size = raw["model.layers.0.mlp.gate_proj.weight"].shape[0]
        kv_dim = raw["model.layers.0.self_attn.k_proj.weight"].shape[0]
        head_dim = 64
        n_heads = hidden_size // head_dim
        n_kv_heads = kv_dim // head_dim

        cfg = SmolLM2Config(
            vocab_size=int(vocab_size),
            hidden_size=int(hidden_size),
            intermediate_size=int(intermediate_size),
            num_hidden_layers=int(n_layers),
            num_attention_heads=int(n_heads),
            num_key_value_heads=int(n_kv_heads),
            head_dim=int(head_dim),
            rms_norm_eps=1e-5,
            rope_theta=float(rope_theta),
        )
        model = cls(cfg)
        mapped = {
            (k[len("model.") :] if k.startswith("model.") else k): v
            for k, v in raw.items()
        }
        missing, unexpected = model.load_state_dict(mapped, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"State dict mismatch: missing={missing}, unexpected={unexpected}"
            )
        model.to(device=device)
        model.eval()
        return model

    def _get_rope(self, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            self._rope_cache is not None
            and self._rope_cache[0] >= seq_len
            and self._rope_cache[1] == device
        ):
            _, _, cos, sin = self._rope_cache
            return cos[:, :, :seq_len, :], sin[:, :, :seq_len, :]

        pos = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, self.inv_freq.to(device))
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().unsqueeze(0).unsqueeze(0)
        sin = emb.sin().unsqueeze(0).unsqueeze(0)
        self._rope_cache = (seq_len, device, cos, sin)
        return cos, sin

    def forward_embeds(
        self,
        inputs_embeds: torch.Tensor,
        lm_head_weight: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the full 30-layer Transformer directly on continuous ``inputs_embeds``."""
        bsz, seq_len, _ = inputs_embeds.shape
        device = inputs_embeds.device
        dtype = inputs_embeds.dtype
        cos, sin = self._get_rope(seq_len, device)

        causal = torch.full(
            (seq_len, seq_len), float("-inf"), device=device, dtype=dtype
        ).triu(diagonal=1)
        attn_mask = causal.unsqueeze(0).unsqueeze(0)  # (1, 1, T, T)
        if attention_mask is not None:
            pad_mask = (1.0 - attention_mask.to(dtype)).unsqueeze(1).unsqueeze(2) * float("-inf")
            pad_mask = torch.nan_to_num(pad_mask, nan=0.0)
            attn_mask = attn_mask + pad_mask

        h = inputs_embeds
        for layer in self.layers:
            h = layer(h, cos, sin, attn_mask)
        h = self.norm(h)
        head_w = self.embed_tokens.weight if lm_head_weight is None else lm_head_weight
        return F.linear(h, head_w)

    def forward(
        self,
        input_ids: torch.Tensor,
        embed_layer: nn.Module | None = None,
        lm_head_weight: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass from token IDs using either native or compressed embedding layer."""
        embeds = (
            self.embed_tokens(input_ids)
            if embed_layer is None
            else embed_layer(input_ids)
        )
        return self.forward_embeds(
            embeds, lm_head_weight=lm_head_weight, attention_mask=attention_mask
        )

    @torch.no_grad()
    def generate_greedy(
        self,
        input_ids: Sequence[int],
        max_new_tokens: int = 16,
        embed_layer: nn.Module | None = None,
        lm_head_weight: torch.Tensor | None = None,
        eos_token_id: int | None = None,
    ) -> list[int]:
        """Greedy autoregressive generation for sanity verification."""
        device = self.embed_tokens.weight.device
        seq = list(int(i) for i in input_ids)
        for _ in range(max_new_tokens):
            t = torch.tensor([seq], dtype=torch.long, device=device)
            logits = self.forward(t, embed_layer=embed_layer, lm_head_weight=lm_head_weight)
            nxt = int(logits[0, -1].argmax().item())
            seq.append(nxt)
            if eos_token_id is not None and nxt == eos_token_id:
                break
        return seq


# ---------------------------------------------------------------------------
# MorphHRR Compressed Embedding Layer + Optional KL Calibration Adapter
# ---------------------------------------------------------------------------

class MorphHRRCompressedEmbedLayer(nn.Module):
    """Drop-in PyTorch ``nn.Module`` wrapping ``CompressedEmbeddingTable``.

    - Exact lookup for ``id < keep_top_k`` (stored as FP16 in the compressed table).
    - On-the-fly / cached MorphHRR synthesis for tail tokens ``id >= keep_top_k``.
    - Optional lightweight rank-16 + affine post-calibration adapter applied to
      synthesized tail embeddings, trained via KL distillation against exact
      uncompressed ``SmolLM2-135M`` logits.
    """

    def __init__(
        self,
        table: CompressedEmbeddingTable,
        use_calibration: bool = False,
        calib_rank: int = 16,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        self.table = table
        self.keep_top_k = int(table.keep_top_k)
        self.vocab_size = int(table.vocab_size)
        self.d_model = int(table.d_model)
        self.use_calibration = bool(use_calibration)
        self.calib_rank = int(calib_rank)
        self._dtype = dtype

        top_t = torch.from_numpy(table.top_embeddings.astype(np.float32)).to(
            dtype=dtype, device=device
        )
        self.register_buffer("top_embeddings", top_t, persistent=False)
        self._tail_cache: dict[int, torch.Tensor] = {}

        if self.use_calibration:
            self.tail_scale = nn.Parameter(torch.ones(self.d_model, dtype=dtype, device=device))
            self.calib_down = nn.Linear(self.d_model, self.calib_rank, bias=False, dtype=dtype, device=device)
            self.calib_up = nn.Linear(self.calib_rank, self.d_model, bias=False, dtype=dtype, device=device)
            nn.init.normal_(self.calib_down.weight, std=0.02)
            nn.init.zeros_(self.calib_up.weight)
        else:
            self.tail_scale = None
            self.calib_down = None
            self.calib_up = None

    def _get_tail_vector(self, token_id: int, device: torch.device) -> torch.Tensor:
        cached = self._tail_cache.get(token_id)
        if cached is not None and cached.device == device:
            return cached
        vec_np = self.table.lookup(int(token_id))
        vec_t = torch.from_numpy(vec_np).to(dtype=self._dtype, device=device)
        self._tail_cache[token_id] = vec_t
        return vec_t

    def _apply_tail_calibration(self, x: torch.Tensor) -> torch.Tensor:
        if not self.use_calibration:
            return x
        assert self.tail_scale is not None
        assert self.calib_down is not None and self.calib_up is not None
        return x * self.tail_scale + self.calib_up(self.calib_down(x))

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        device = self.top_embeddings.device
        flat = input_ids.reshape(-1)
        is_tail = flat >= self.keep_top_k
        out = torch.empty((flat.numel(), self.d_model), dtype=self._dtype, device=device)

        head_mask = ~is_tail
        if head_mask.any():
            out[head_mask] = self.top_embeddings[flat[head_mask]]

        if is_tail.any():
            tail_ids = flat[is_tail]
            uniq_ids, inv = torch.unique(tail_ids, return_inverse=True)
            synth = torch.stack(
                [self._get_tail_vector(int(tid.item()), device) for tid in uniq_ids],
                dim=0,
            )
            synth_cal = self._apply_tail_calibration(synth)
            out[is_tail] = synth_cal[inv]

        return out.view(*input_ids.shape, self.d_model)

    @torch.no_grad()
    def full_weight_matrix(self, apply_calibration: bool = True) -> torch.Tensor:
        """Materialize full ``(vocab_size, d_model)`` matrix for tied ``lm_head`` evaluation."""
        device = self.top_embeddings.device
        tail_np = self.table.reconstruct_tail()
        tail_t = torch.from_numpy(tail_np).to(dtype=self._dtype, device=device)
        if apply_calibration and self.use_calibration:
            tail_t = self._apply_tail_calibration(tail_t)
        return torch.cat((self.top_embeddings, tail_t), dim=0)

    def compressed_bytes(self) -> int:
        """Total compressed footprint in bytes (table + optional FP16 calibration adapter)."""
        total = int(self.table.compressed_bytes())
        if self.use_calibration:
            calib_params = sum(
                p.numel()
                for p in (self.tail_scale, self.calib_down.weight, self.calib_up.weight)
                if p is not None
            )
            total += int(calib_params * 2)  # stored as FP16 in deployment
        return total

    def calibrate_kl(
        self,
        model: SmolLM2Model,
        calibration_sequences: Sequence[list[int]],
        epochs: int = 15,
        lr: float = 4e-3,
        temperature: float = 1.0,
    ) -> dict[str, float]:
        """Distill tail calibration parameters from exact uncompressed SmolLM2 logits."""
        if not self.use_calibration:
            raise RuntimeError("calibrate_kl requires use_calibration=True")
        device = self.top_embeddings.device

        # Freeze base Transformer while calibrating only the ~19K-param tail adapter
        orig_flags = [p.requires_grad for p in model.parameters()]
        for p in model.parameters():
            p.requires_grad_(False)

        seqs = [s for s in calibration_sequences if len(s) >= 4]
        teacher_log_probs: list[torch.Tensor] = []
        seq_tensors: list[torch.Tensor] = []
        with torch.no_grad():
            for s in seqs:
                t = torch.tensor([s], dtype=torch.long, device=device)
                logits = model.forward(t) / float(temperature)
                teacher_log_probs.append(F.log_softmax(logits.float(), dim=-1))
                seq_tensors.append(t)

        calib_params = [
            p
            for p in (self.tail_scale, self.calib_down.weight, self.calib_up.weight)
            if p is not None
        ]
        opt = torch.optim.AdamW(calib_params, lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

        first_kl = 0.0
        last_kl = 0.0
        n_seqs = max(1, len(seq_tensors))
        self.train()
        try:
            for ep in range(epochs):
                opt.zero_grad()
                ep_kl = 0.0
                for t, t_lp in zip(seq_tensors, teacher_log_probs):
                    s_logits = model.forward(t, embed_layer=self) / float(temperature)
                    s_lp = F.log_softmax(s_logits.float(), dim=-1)
                    kl = F.kl_div(s_lp, t_lp, log_target=True, reduction="batchmean") / t.shape[1]
                    (kl / float(n_seqs)).backward()
                    ep_kl += float(kl.item()) / float(n_seqs)
                torch.nn.utils.clip_grad_norm_(calib_params, 1.0)
                opt.step()
                sched.step()
                if ep == 0:
                    first_kl = ep_kl
                last_kl = ep_kl
        finally:
            self.eval()
            for p, flag in zip(model.parameters(), orig_flags):
                p.requires_grad_(flag)

        return {"initial_kl": round(first_kl, 4), "final_kl": round(last_kl, 4)}


# ---------------------------------------------------------------------------
# Live OOV & Typo Single-Vector Injector
# ---------------------------------------------------------------------------

@dataclass
class InjectionResult:
    inputs_embeds: torch.Tensor
    bpe_token_count: int
    injected_token_count: int
    tokens_saved: int
    injected_spans: list[dict[str, Any]]


class _CharNgramHolographicIndex:
    """Fast vectorized MorphHRR char 1/2/3-gram OSC index over standalone vocab words."""

    def __init__(self, words: Sequence[str], dim: int = 1024, seed: int = 0) -> None:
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
        padded = f"^{word.lower()}$"
        acc = np.zeros(self.dim, dtype=np.float32)
        for ch in word.lower():
            acc += 0.45 * self._gram_vec(f"1:{ch}")
        for i in range(len(padded) - 1):
            acc += 0.85 * self._gram_vec(f"2:{padded[i:i+2]}")
        for i in range(len(padded) - 2):
            acc += 1.00 * self._gram_vec(f"3:{padded[i:i+3]}")
        if len(word) >= 2:
            acc += 0.65 * self._gram_vec(f"edge:{word[0].lower()}:{word[-1].lower()}")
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

    def search_best(self, query: str, top_k: int = 64) -> tuple[str, float, int] | None:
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
            if w[0] == q_low[0]:
                bonus += 0.08
            if w[-1] == q_low[-1]:
                bonus += 0.05
            score = cos + bonus
            if score > best_score:
                best_score = score
                best_word = w
                best_cos = cos
                best_ed = ed
        return best_word, best_cos, best_ed


class LiveOOVInjector:
    """Intercepts BPE-shattered OOV/typo spans and injects single MorphHRR vectors.

    For any word chunk shattered by standard BPE into ``>= min_shattered_tokens``
    subword pieces (or matching ``target_words``):
    1. If ``morph_hrr.segment(word)`` yields a root present in ``bridge.clean_word_to_id``,
       calls ``bridge.synthesize_hybrid(bpe_surface)`` directly.
    2. Otherwise (when a typo corrupts the root string, e.g. ``"runnnning"`` or
       ``"disconectted"``), retrieves the closest standalone vocab word via a fast
       MorphHRR char-ngram holographic index over SmolLM2's vocabulary and synthesizes
       via ``bridge.synthesize_hybrid``.
    Replaces the multi-token shattered span with that **single** continuous vector in
    ``inputs_embeds``.
    """

    def __init__(
        self,
        tokenizer: GGUFBpeTokenizer,
        bridge: PretrainedEmbeddingBridge,
        embed_weight: torch.Tensor | np.ndarray,
        hrr_index_dim: int = 1024,
        seed: int = 0,
    ) -> None:
        self.tokenizer = tokenizer
        self.bridge = bridge
        if isinstance(embed_weight, np.ndarray):
            self.embed_weight = torch.from_numpy(embed_weight).float()
        else:
            self.embed_weight = embed_weight.detach().float()

        # Index standalone space-prefixed lowercase words from SmolLM2's vocab
        standalone_words: list[str] = []
        seen: set[str] = set()
        for tok in tokenizer.tokens:
            if tok.startswith("Ġ"):
                clean = tok[1:]
                if clean.isalpha() and clean.islower() and len(clean) >= 3 and clean not in seen:
                    seen.add(clean)
                    standalone_words.append(clean)
        self.vocab_word_index = _CharNgramHolographicIndex(
            standalone_words, dim=hrr_index_dim, seed=seed
        )

    def synthesize_oov_vector(self, chunk: str) -> tuple[torch.Tensor, dict[str, Any]]:
        """Synthesize a single continuous embedding for a shattered OOV/typo chunk."""
        has_space = chunk.startswith((" ", "Ġ", "▁"))
        clean = chunk.lstrip(" Ġ▁")
        low = clean.lower()
        bpe_prefix = "Ġ" if has_space else ""
        bpe_surface = bpe_prefix + clean

        p, r, s = segment(low)
        emb_ref = self.embed_weight.numpy()
        hit = self.vocab_word_index.search_best(low)

        def _anchor_on_vocab_word(matched_word: str) -> np.ndarray:
            surf = bpe_prefix + (matched_word.capitalize() if clean[0].isupper() else matched_word)
            tok_id = self.tokenizer.token_to_id.get(surf)
            if tok_id is None:
                tok_id = self.bridge.clean_word_to_id.get(matched_word)
            if tok_id is not None:
                anchor_vec = emb_ref[tok_id].astype(np.float32)
                delta = self.bridge.synthesize(bpe_surface) - self.bridge.synthesize(surf)
                return (anchor_vec + 0.15 * delta).astype(np.float32)
            return self.bridge.synthesize_hybrid(surf, vocab_embeddings=emb_ref)

        # Path A vs Path B:
        # 1) Strong close typo match (ed <= 2, holo_sim >= 0.65) when word is NOT a valid
        #    prefixed derivation of a known root -> holographic recovery
        # 2) Else if segmented root exists in bridge.clean_word_to_id -> direct synthesize_hybrid
        # 3) Else moderate typo match -> holographic recovery
        # 4) Else pure zero-shot synthesize_hybrid
        has_valid_morph = bool(r and len(r) >= 4 and r in self.bridge.clean_word_to_id)
        is_valid_prefixed_morph = has_valid_morph and bool(p) and (
            hit is None or not hit[0].startswith(p)
        )
        max_ed = max(2, len(low) // 3)
        if hit is not None and hit[1] >= 0.65 and hit[2] <= 2 and not is_valid_prefixed_morph:
            matched_word, holo_sim, ed = hit
            vec_np = _anchor_on_vocab_word(matched_word)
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
            vec_np = _anchor_on_vocab_word(matched_word)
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

        vec_t = torch.from_numpy(vec_np).to(
            dtype=self.embed_weight.dtype, device=self.embed_weight.device
        )
        return vec_t, meta

    def prepare_inputs_embeds(
        self,
        prompt: str,
        min_shattered_tokens: int = 2,
        target_words: Sequence[str] | None = None,
    ) -> InjectionResult:
        """Build ``inputs_embeds`` replacing shattered OOV/typo spans with 1 vector each."""
        chunks = self.tokenizer.pretokenize_with_ids(prompt)
        target_set = {w.lower() for w in target_words} if target_words is not None else None

        embed_rows: list[torch.Tensor] = []
        bpe_count = 0
        injected_spans: list[dict[str, Any]] = []

        for chunk_text, chunk_ids, is_special in chunks:
            bpe_count += len(chunk_ids)
            clean = chunk_text.lstrip(" ")
            is_alpha_word = (not is_special) and len(clean) >= 4 and clean.isalpha()

            should_inject = False
            if is_alpha_word:
                if target_set is not None:
                    should_inject = clean.lower() in target_set and len(chunk_ids) >= 2
                else:
                    should_inject = len(chunk_ids) >= min_shattered_tokens

            if should_inject:
                vec_t, meta = self.synthesize_oov_vector(chunk_text)
                embed_rows.append(vec_t)
                injected_spans.append(
                    {
                        "chunk": chunk_text,
                        "original_bpe_pieces": [self.tokenizer.tokens[i] for i in chunk_ids],
                        "original_token_count": len(chunk_ids),
                        **meta,
                    }
                )
            else:
                for tid in chunk_ids:
                    embed_rows.append(self.embed_weight[tid])

        inputs_embeds = torch.stack(embed_rows, dim=0).unsqueeze(0)
        inj_count = int(inputs_embeds.shape[1])
        return InjectionResult(
            inputs_embeds=inputs_embeds,
            bpe_token_count=bpe_count,
            injected_token_count=inj_count,
            tokens_saved=bpe_count - inj_count,
            injected_spans=injected_spans,
        )


__all__ = [
    "GGUFBpeTokenizer",
    "SmolLM2Config",
    "SmolLM2Model",
    "MorphHRRCompressedEmbedLayer",
    "LiveOOVInjector",
    "InjectionResult",
    "load_safetensors_state_dict",
]
