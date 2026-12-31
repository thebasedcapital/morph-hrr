"""Drop-in PyTorch neural modules for compositional HRR & holographic language modeling.

Implements:
- ``CliffordTorusEmbedding``: Strictly unitary learnable embeddings on the
  hyperdimensional Clifford torus ``T^{D/2}`` via ``torch.fft.irfft``
  (inspired by *Clifford-VAE*, Abid & Furlong, arXiv:2609.28409).
- ``MorphHRREmbedding``: Vocabulary-free compositional HRR frontend with a
  compact 2-layer residual SwiGLU / LayerNorm adapter and optional learnable
  Clifford-torus morpheme residuals.
- ``HoloByteLatentLoss``: Stabilized hyperspherical MSE + cosine loss with
  optional OSC slot-weighting (inspired by *HoloByte*, Khasia, arXiv:2603.16917).
- ``HoloMicroDecoder``: Lightweight causal byte-level micro-decoder conditioned
  on a holographic latent vector for arbitrary OOV word generation.
- ``MorphHRRTransformerLM``: Causal Transformer LM supporting both continuous
  holographic next-token prediction and discrete vocabulary benchmarking.
"""
from __future__ import annotations

import math
import re
from typing import Any, Sequence

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "morph_hrr.nn requires PyTorch (`torch`). Install PyTorch to use neural modules."
    ) from exc

from .morphemes import PREFIXES, SUFFIXES, segment

_WORD_RE = re.compile(r"[A-Za-z]+|\S")

DEFAULT_TOP_MORPHEMES: tuple[str, ...] = tuple(
    dict.fromkeys(["<none>", *PREFIXES, *SUFFIXES])
)


# ---------------------------------------------------------------------------
# PyTorch HRR algebraic helpers (differentiable)
# ---------------------------------------------------------------------------

def torch_normalize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """L2-normalize along the last axis in float32."""
    return F.normalize(x.float(), p=2, dim=-1, eps=eps)


def torch_bind(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Differentiable circular convolution via rfft/irfft along the last axis."""
    dim = a.shape[-1]
    fa = torch.fft.rfft(a.float(), dim=-1)
    fb = torch.fft.rfft(b.float(), dim=-1)
    return torch.fft.irfft(fa * fb, n=dim, dim=-1)


def torch_unbind(bound: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
    """Differentiable circular correlation via rfft/irfft along the last axis."""
    dim = bound.shape[-1]
    fb = torch.fft.rfft(bound.float(), dim=-1)
    fk = torch.fft.rfft(key.float(), dim=-1)
    return torch.fft.irfft(fb * torch.conj(fk), n=dim, dim=-1)


def _deterministic_unitary_np(dim: int, seed: int) -> np.ndarray:
    """Deterministic unitary vector in NumPy with |FFT(v)| == 1.0 and ||v||_2 == 1.0."""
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


class _FallbackMorphemeEncoder:
    """Fast pure-NumPy compositional HRR / OSC encoder used when needed."""

    def __init__(self, dim: int = 2048, mode: str = "osc", seed: int = 0):
        self.dim = int(dim)
        self.mode = mode.lower()
        self.seed = int(seed)

        rng = np.random.default_rng(seed)
        # Unitary byte alphabet so folding bytes preserves spectral flatness
        self.byte_vectors = np.stack(
            [_deterministic_unitary_np(self.dim, seed + 100 + i) for i in range(256)],
            axis=0,
        )
        self.byte_ffts = np.fft.rfft(self.byte_vectors, axis=-1)

        self.prefix_role = _deterministic_unitary_np(self.dim, seed + 1_001)
        self.root_role = _deterministic_unitary_np(self.dim, seed + 1_002)
        self.suffix_role = _deterministic_unitary_np(self.dim, seed + 1_003)

        self.prefix_role_fft = np.fft.rfft(self.prefix_role)
        self.root_role_fft = np.fft.rfft(self.root_role)
        self.suffix_role_fft = np.fft.rfft(self.suffix_role)

        # Orthogonal subspace masks for OSC mode in rfft frequency bins (non-overlapping).
        n_bins = self.dim // 2 + 1
        perm = rng.permutation(max(1, n_bins - 1)) + 1
        s1 = len(perm) // 3
        s2 = (2 * len(perm)) // 3
        self._osc_masks = {
            "prefix": np.zeros(n_bins, dtype=np.float32),
            "root": np.zeros(n_bins, dtype=np.float32),
            "suffix": np.zeros(n_bins, dtype=np.float32),
        }
        self._osc_masks["prefix"][perm[:s1]] = 1.0
        self._osc_masks["root"][perm[s1:s2]] = 1.0
        self._osc_masks["suffix"][perm[s2:]] = 1.0
        # Preserve DC on root
        self._osc_masks["root"][0] = 1.0

        self._word_cache: dict[str, np.ndarray] = {}

    def _bytes_fft(self, text: str) -> np.ndarray:
        if not text:
            return np.zeros(self.dim // 2 + 1, dtype=np.complex128)
        raw = text.encode("utf-8", errors="replace")
        # Circular convolution with position-shifted or sequential byte binding
        acc = self.byte_ffts[raw[0]].copy()
        for idx, b in enumerate(raw[1:], start=1):
            # Cyclic shift in frequency domain prevents order-commutativity
            acc = acc * np.roll(self.byte_ffts[b], idx)
        return acc

    def encode_word(self, word: str) -> np.ndarray:
        cached = self._word_cache.get(word)
        if cached is not None:
            return cached

        prefix, root, suffix = segment(word)
        if not root and not prefix and not suffix:
            root = word

        if self.mode == "osc":
            spec = np.zeros(self.dim // 2 + 1, dtype=np.complex128)
            if prefix:
                spec += (self.prefix_role_fft * self._bytes_fft(prefix)) * self._osc_masks["prefix"]
            if root:
                spec += (self.root_role_fft * self._bytes_fft(root)) * self._osc_masks["root"]
            if suffix:
                spec += (self.suffix_role_fft * self._bytes_fft(suffix)) * self._osc_masks["suffix"]
            vec = np.fft.irfft(spec, n=self.dim).astype(np.float32)
        else:
            spec = np.zeros(self.dim // 2 + 1, dtype=np.complex128)
            if prefix:
                spec += self.prefix_role_fft * self._bytes_fft(prefix)
            if root:
                spec += self.root_role_fft * self._bytes_fft(root)
            if suffix:
                spec += self.suffix_role_fft * self._bytes_fft(suffix)
            vec = np.fft.irfft(spec, n=self.dim).astype(np.float32)

        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec = (vec / norm).astype(np.float32)
        else:
            vec = self.byte_vectors[0].copy()

        if len(self._word_cache) < 65536:
            self._word_cache[word] = vec
        return vec

    def encode_batch(self, words: Sequence[str]) -> np.ndarray:
        if not words:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self.encode_word(w) for w in words], axis=0)


def _build_hrr_encoder(dim: int, mode: str, seed: int) -> Any:
    """Use native MorphemeTokenizer if compatible with numpy/torch, else fast fallback."""
    try:
        from .tokenizer import MorphemeTokenizer

        # Check if updated MorphemeTokenizer accepts mode/backend without requiring mlx
        tok = MorphemeTokenizer(dim=dim, seed=seed, mode=mode, backend="numpy")  # type: ignore[call-arg]
        if hasattr(tok, "word_vector"):
            return tok
    except Exception:
        pass
    return _FallbackMorphemeEncoder(dim=dim, mode=mode, seed=seed)


def _encode_word_np(encoder: Any, word: str) -> np.ndarray:
    if hasattr(encoder, "encode_word"):
        return encoder.encode_word(word)
    vec = encoder.word_vector(word)
    return np.asarray(vec, dtype=np.float32)


# ---------------------------------------------------------------------------
# 1. CliffordTorusEmbedding
# ---------------------------------------------------------------------------

class CliffordTorusEmbedding(nn.Module):
    """Learnable embeddings parameterized on the hyperdimensional Clifford torus ``T^{D/2}``.

    Based on *Clifford-VAE* (Abid & Furlong, arXiv:2609.28409, Sep 2026).
    Each embedding vector is parameterized by learnable phase angles
    ``theta in R^{V x (D/2 - 1)}`` (or ``(D - 1) // 2`` when ``D`` is odd) plus
    fixed (or straight-through learnable) ``+/-1`` DC and Nyquist signs, mapped to
    real space via ``torch.fft.irfft``.

    Because every frequency bin has exact unit modulus ``|X[k]| == 1.0``, Parseval's
    theorem guarantees:
    - ``|rfft(e)| == 1.0`` everywhere (strictly unitary), and
    - ``||e||_2 == 1.0`` everywhere (lies exactly on the unit hypersphere ``S^{D-1}``).
    """

    def __init__(
        self,
        num_embeddings: int,
        dim: int,
        seed: int = 0,
        learnable_signs: bool = False,
    ) -> None:
        super().__init__()
        if num_embeddings <= 0:
            raise ValueError(f"num_embeddings must be positive, got {num_embeddings}")
        if dim < 4:
            raise ValueError(f"dim must be >= 4 for CliffordTorusEmbedding, got {dim}")

        self.num_embeddings = int(num_embeddings)
        self.dim = int(dim)
        self.seed = int(seed)
        self.learnable_signs = bool(learnable_signs)
        self.is_even = (self.dim % 2) == 0
        self.n_phases = (self.dim // 2 - 1) if self.is_even else (self.dim // 2)

        gen = torch.Generator().manual_seed(self.seed)
        init_phases = torch.empty(self.num_embeddings, self.n_phases, dtype=torch.float32).uniform_(
            -math.pi, math.pi, generator=gen
        )
        self.phases = nn.Parameter(init_phases)

        dc_init = torch.randint(0, 2, (self.num_embeddings, 1), generator=gen).float() * 2.0 - 1.0
        if self.learnable_signs:
            self.dc_logits = nn.Parameter(dc_init)
        else:
            self.register_buffer("dc_sign", dc_init)

        if self.is_even:
            nyq_init = (
                torch.randint(0, 2, (self.num_embeddings, 1), generator=gen).float() * 2.0 - 1.0
            )
            if self.learnable_signs:
                self.nyq_logits = nn.Parameter(nyq_init)
            else:
                self.register_buffer("nyq_sign", nyq_init)

    @staticmethod
    def _ste_sign(logits: torch.Tensor) -> torch.Tensor:
        hard = torch.where(logits >= 0.0, 1.0, -1.0)
        return hard + (logits - logits.detach())

    def _phases_to_vectors(
        self,
        phases: torch.Tensor,
        dc_sign: torch.Tensor,
        nyq_sign: torch.Tensor | None,
    ) -> torch.Tensor:
        # Build conjugate-symmetric rfft spectrum with strict unit magnitude at every bin.
        cos_p = torch.cos(phases)
        sin_p = torch.sin(phases)
        zeros = torch.zeros_like(dc_sign)

        dc = torch.complex(dc_sign, zeros)
        interior = torch.complex(cos_p, sin_p)
        if nyq_sign is not None:
            nyq = torch.complex(nyq_sign, zeros)
            spectrum = torch.cat([dc, interior, nyq], dim=-1)
        else:
            spectrum = torch.cat([dc, interior], dim=-1)

        return torch.fft.irfft(spectrum, n=self.dim, dim=-1)

    @property
    def weight(self) -> torch.Tensor:
        """Full materialized unitary embedding table of shape ``(num_embeddings, dim)``."""
        dc = self._ste_sign(self.dc_logits) if self.learnable_signs else self.dc_sign
        nyq = (
            (self._ste_sign(self.nyq_logits) if self.learnable_signs else self.nyq_sign)
            if self.is_even
            else None
        )
        return self._phases_to_vectors(self.phases, dc, nyq)

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        """Lookup and synthesize unitary embeddings for integer ``indices`` of any shape."""
        sel_phases = self.phases[indices]
        dc = (
            self._ste_sign(self.dc_logits[indices])
            if self.learnable_signs
            else self.dc_sign[indices]
        )
        nyq = None
        if self.is_even:
            nyq = (
                self._ste_sign(self.nyq_logits[indices])
                if self.learnable_signs
                else self.nyq_sign[indices]
            )
        return self._phases_to_vectors(sel_phases, dc, nyq)

    @torch.no_grad()
    def unitary_error(self) -> float:
        """Return ``max ||rfft(e)| - 1|`` across the entire embedding table."""
        spec = torch.fft.rfft(self.weight, dim=-1)
        return float((torch.abs(spec) - 1.0).abs().max().item())


# ---------------------------------------------------------------------------
# 2. MorphHRREmbedding
# ---------------------------------------------------------------------------

class _SwiGLUResidualBlock(nn.Module):
    """Pre-norm residual SwiGLU MLP block."""

    def __init__(self, d_model: int, hidden_dim: int | None = None, dropout: float = 0.0) -> None:
        super().__init__()
        h = int(hidden_dim or max(d_model, (d_model * 4) // 3))
        self.norm = nn.LayerNorm(d_model)
        self.w_gate_up = nn.Linear(d_model, 2 * h, bias=False)
        self.w_down = nn.Linear(h, d_model, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        gate, up = self.w_gate_up(h).chunk(2, dim=-1)
        out = self.w_down(F.silu(gate) * up)
        return x + self.drop(out)


class MorphHRREmbedding(nn.Module):
    """Vocabulary-free compositional HRR frontend replacing a giant ``(V, d_model)`` table.

    Accepts either:
    - Precomputed HRR vectors ``Tensor(..., hrr_dim)``, or
    - Token strings ``Sequence[str]`` or ``Sequence[Sequence[str]]``.

    Projects HRR vectors through a compact 2-layer residual SwiGLU / LayerNorm
    adapter ``hrr_dim -> d_model``, optionally enriched with learnable
    ``CliffordTorusEmbedding`` residuals for frequent prefixes/suffixes.
    Parameter count is completely independent of vocabulary size ``V``.
    """

    def __init__(
        self,
        d_model: int,
        hrr_dim: int = 2048,
        mode: str = "osc",
        seed: int = 0,
        clifford_morphemes: bool = True,
        top_morphemes: Sequence[str] | None = None,
        freeze_hrr: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.hrr_dim = int(hrr_dim)
        self.mode = mode
        self.seed = int(seed)
        self.clifford_morphemes = bool(clifford_morphemes)
        self.freeze_hrr = bool(freeze_hrr)

        self._hrr_encoder = _build_hrr_encoder(dim=self.hrr_dim, mode=self.mode, seed=self.seed)

        # Learnable or frozen HRR role vectors for Clifford morpheme residual binding
        p_role = torch.from_numpy(_deterministic_unitary_np(self.hrr_dim, self.seed + 1_001))
        s_role = torch.from_numpy(_deterministic_unitary_np(self.hrr_dim, self.seed + 1_003))
        if freeze_hrr:
            self.register_buffer("prefix_role", p_role)
            self.register_buffer("suffix_role", s_role)
        else:
            self.prefix_role = nn.Parameter(p_role)
            self.suffix_role = nn.Parameter(s_role)

        if self.clifford_morphemes:
            morphemes = tuple(dict.fromkeys(["<none>", *(top_morphemes or DEFAULT_TOP_MORPHEMES)]))
            self.morpheme_vocab: tuple[str, ...] = morphemes
            self.morpheme_to_id: dict[str, int] = {m: i for i, m in enumerate(morphemes)}
            self.morpheme_emb = CliffordTorusEmbedding(
                num_embeddings=len(morphemes),
                dim=self.hrr_dim,
                seed=self.seed + 777,
            )
            self.morpheme_gate = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        else:
            self.morpheme_vocab = ()
            self.morpheme_to_id = {}
            self.morpheme_emb = None
            self.morpheme_gate = None

        # Compact 2-layer residual SwiGLU / LayerNorm adapter: hrr_dim -> d_model
        hidden_dim = max(self.d_model, (self.d_model * 4) // 3)
        self.in_proj = nn.Linear(self.hrr_dim, self.d_model)
        self.in_norm = nn.LayerNorm(self.d_model)
        self.swiglu_1 = _SwiGLUResidualBlock(self.d_model, hidden_dim=hidden_dim, dropout=dropout)
        self.swiglu_2 = _SwiGLUResidualBlock(self.d_model, hidden_dim=hidden_dim, dropout=dropout)
        self.out_norm = nn.LayerNorm(self.d_model)

    @property
    def device(self) -> torch.device:
        return self.in_proj.weight.device

    def _lookup_morpheme_ids(
        self, words: Sequence[str], device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        p_ids = []
        s_ids = []
        for w in words:
            p, _, s = segment(w)
            p_ids.append(self.morpheme_to_id.get(p, 0) if p else 0)
            s_ids.append(self.morpheme_to_id.get(s, 0) if s else 0)
        return (
            torch.tensor(p_ids, dtype=torch.long, device=device),
            torch.tensor(s_ids, dtype=torch.long, device=device),
        )

    def encode_tokens(
        self,
        tokens: Sequence[str] | Sequence[Sequence[str]],
        device: torch.device | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Encode 1D ``[T]`` or 2D ``[B, T]`` token strings into HRR tensors."""
        dev = device or self.device
        is_1d = len(tokens) == 0 or isinstance(tokens[0], str)
        batch_tokens: Sequence[Sequence[str]] = [tokens] if is_1d else tokens  # type: ignore[assignment]

        bsz = len(batch_tokens)
        seq_len = max((len(seq) for seq in batch_tokens), default=0)
        hrr_arr = np.zeros((bsz, seq_len, self.hrr_dim), dtype=np.float32)

        for b, seq in enumerate(batch_tokens):
            for t, tok in enumerate(seq):
                hrr_arr[b, t] = _encode_word_np(self._hrr_encoder, tok)

        hrr_tensor = torch.from_numpy(hrr_arr).to(device=dev)

        p_ids_t: torch.Tensor | None = None
        s_ids_t: torch.Tensor | None = None
        if self.clifford_morphemes:
            p_mat = torch.zeros((bsz, seq_len), dtype=torch.long, device=dev)
            s_mat = torch.zeros((bsz, seq_len), dtype=torch.long, device=dev)
            for b, seq in enumerate(batch_tokens):
                if seq:
                    pids, sids = self._lookup_morpheme_ids(seq, dev)
                    p_mat[b, : len(seq)] = pids
                    s_mat[b, : len(seq)] = sids
            p_ids_t, s_ids_t = p_mat, s_mat

        if is_1d:
            hrr_tensor = hrr_tensor.squeeze(0)
            if p_ids_t is not None and s_ids_t is not None:
                p_ids_t = p_ids_t.squeeze(0)
                s_ids_t = s_ids_t.squeeze(0)
        return hrr_tensor, p_ids_t, s_ids_t

    def encode_text(self, text: str, device: torch.device | None = None) -> torch.Tensor:
        """Tokenize raw text via ``_WORD_RE`` and encode into ``(T, d_model)`` embeddings."""
        words = _WORD_RE.findall(text)
        return self.forward(words)

    def forward(
        self,
        x: torch.Tensor | Sequence[str] | Sequence[Sequence[str]],
        prefix_ids: torch.Tensor | None = None,
        suffix_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Map token strings or ``(..., hrr_dim)`` HRR vectors to ``(..., d_model)``."""
        if not isinstance(x, torch.Tensor):
            hrr_vec, auto_p, auto_s = self.encode_tokens(x, device=self.device)
            if prefix_ids is None:
                prefix_ids = auto_p
            if suffix_ids is None:
                suffix_ids = auto_s
        else:
            hrr_vec = x.to(dtype=self.in_proj.weight.dtype)

        if self.clifford_morphemes and self.morpheme_emb is not None and (
            prefix_ids is not None or suffix_ids is not None
        ):
            residual = torch.zeros_like(hrr_vec)
            if prefix_ids is not None:
                p_mask = (prefix_ids > 0).unsqueeze(-1).to(hrr_vec.dtype)
                p_vec = torch_bind(self.morpheme_emb(prefix_ids), self.prefix_role)
                residual = residual + p_mask * p_vec.to(hrr_vec.dtype)
            if suffix_ids is not None:
                s_mask = (suffix_ids > 0).unsqueeze(-1).to(hrr_vec.dtype)
                s_vec = torch_bind(self.morpheme_emb(suffix_ids), self.suffix_role)
                residual = residual + s_mask * s_vec.to(hrr_vec.dtype)
            hrr_vec = torch_normalize(hrr_vec + self.morpheme_gate * residual).to(
                self.in_proj.weight.dtype
            )

        h = self.in_norm(self.in_proj(hrr_vec))
        h = self.swiglu_1(h)
        h = self.swiglu_2(h)
        return self.out_norm(h)

    def num_parameters(self, trainable_only: bool = True) -> int:
        return sum(
            p.numel() for p in self.parameters() if (not trainable_only or p.requires_grad)
        )


# ---------------------------------------------------------------------------
# 3. HoloByteLatentLoss
# ---------------------------------------------------------------------------

class HoloByteLatentLoss(nn.Module):
    """Stabilized Holographic Latent MSE + Cosine Hyperspherical Loss.

    Based on *HoloByte* (Khasia, arXiv:2603.16917, Mar 2026):

        loss = alpha_mse * MSE(normalize(y_hat), normalize(y))
             + alpha_cos * (1 - cos(y_hat, y))

    Supports optional ``slot_weights`` (e.g., higher weight on the OSC root
    slot and lower weight on prefix/suffix/meta slots) passed either at init or
    at ``forward()`` time.
    """

    def __init__(
        self,
        alpha_mse: float = 1.0,
        alpha_cos: float = 0.5,
        slot_weights: torch.Tensor | Sequence[float] | dict[str, float] | None = None,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.alpha_mse = float(alpha_mse)
        self.alpha_cos = float(alpha_cos)
        self.eps = float(eps)
        self._slot_weights_spec = slot_weights
        if isinstance(slot_weights, torch.Tensor):
            self.register_buffer("slot_weights_buf", slot_weights.float().clone())
        else:
            self.register_buffer("slot_weights_buf", None)

    @staticmethod
    def _resolve_slot_weights(
        spec: torch.Tensor | Sequence[float] | dict[str, float],
        dim: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if isinstance(spec, torch.Tensor):
            w = spec.to(device=device, dtype=dtype)
            if w.shape[-1] == dim:
                return w / w.mean().clamp_min(1e-8)
            spec_list = w.flatten().tolist()
        elif isinstance(spec, dict):
            keys = ("prefix", "root", "suffix", "meta")
            spec_list = [float(spec[k]) for k in keys if k in spec]
            if not spec_list:
                spec_list = [float(v) for v in spec.values()]
        else:
            spec_list = [float(v) for v in spec]

        n_slots = len(spec_list)
        if n_slots == 0:
            return torch.ones(dim, device=device, dtype=dtype)
        w_vec = torch.ones(dim, device=device, dtype=dtype)
        base = dim // n_slots
        start = 0
        for idx, weight in enumerate(spec_list):
            end = dim if idx == n_slots - 1 else start + base
            w_vec[start:end] = float(weight)
            start = end
        return w_vec / w_vec.mean().clamp_min(1e-8)

    def forward(
        self,
        y_hat: torch.Tensor,
        y: torch.Tensor,
        slot_weights: torch.Tensor | Sequence[float] | dict[str, float] | None = None,
        mask: torch.Tensor | None = None,
        return_components: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        y_hat_n = F.normalize(y_hat.float(), p=2, dim=-1, eps=self.eps)
        y_n = F.normalize(y.float(), p=2, dim=-1, eps=self.eps)

        sq_err = (y_hat_n - y_n) ** 2
        sw = slot_weights if slot_weights is not None else (
            self.slot_weights_buf if self.slot_weights_buf is not None else self._slot_weights_spec
        )
        if sw is not None:
            w = self._resolve_slot_weights(sw, y_hat_n.shape[-1], y_hat_n.device, y_hat_n.dtype)
            sq_err = sq_err * w

        cos_sim = (y_hat_n * y_n).sum(dim=-1)
        cos_err = 1.0 - cos_sim

        if mask is not None:
            m = mask.float()
            denom = m.sum().clamp_min(1.0)
            mse_loss = (sq_err.mean(dim=-1) * m).sum() / denom
            cos_loss = (cos_err * m).sum() / denom
        else:
            mse_loss = sq_err.mean()
            cos_loss = cos_err.mean()

        total = self.alpha_mse * mse_loss + self.alpha_cos * cos_loss
        if return_components:
            return total, mse_loss.detach(), cos_loss.detach()
        return total


# ---------------------------------------------------------------------------
# 4. Causal Attention Block & HoloMicroDecoder
# ---------------------------------------------------------------------------

class _CausalTransformerBlock(nn.Module):
    """Lightweight pre-norm causal Transformer block using scaled_dot_product_attention."""

    def __init__(self, d_model: int, n_heads: int, mlp_ratio: float = 2.0, dropout: float = 0.0):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = float(dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = nn.LayerNorm(d_model)
        hidden = max(d_model, int(d_model * mlp_ratio))
        self.w_gate_up = nn.Linear(d_model, 2 * hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        x = x + self.drop(self.out_proj(attn_out))

        h2 = self.norm2(x)
        gate, up = self.w_gate_up(h2).chunk(2, dim=-1)
        x = x + self.drop(self.w_down(F.silu(gate) * up))
        return x


class HoloMicroDecoder(nn.Module):
    """Localized causal byte-level micro-decoder conditioned on a holographic latent ``z``.

    Inspired by *HoloByte* (Khasia, arXiv:2603.16917).
    Vocabulary is 258 tokens: ``0..255`` raw UTF-8 bytes, ``BOS=256``, ``EOS=257``.
    Prepending projected conditioning vector ``z`` as position 0 lets the causal
    decoder generate arbitrary out-of-vocabulary words byte-by-byte.
    """

    BOS_TOKEN: int = 256
    EOS_TOKEN: int = 257
    PAD_TOKEN: int = 257
    VOCAB_SIZE: int = 258

    def __init__(
        self,
        d_model: int,
        max_bytes: int = 24,
        n_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.max_bytes = int(max_bytes)

        self.cond_proj = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.SiLU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.byte_emb = nn.Embedding(self.VOCAB_SIZE, self.d_model)
        # Positions: 0 for cond token, 1..(max_bytes + 2) for [BOS, bytes..., EOS]
        self.pos_emb = nn.Embedding(self.max_bytes + 4, self.d_model)
        self.blocks = nn.ModuleList(
            [
                _CausalTransformerBlock(self.d_model, n_heads=n_heads, dropout=dropout)
                for _ in range(n_layers)
            ]
        )
        self.norm = nn.LayerNorm(self.d_model)
        self.head = nn.Linear(self.d_model, self.VOCAB_SIZE, bias=False)

    def encode_words(
        self, words: Sequence[str], device: torch.device | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert strings to ``(input_ids, target_ids)`` of shape ``(B, max_bytes + 1)``."""
        dev = device or self.byte_emb.weight.device
        seq_len = self.max_bytes + 1
        inp = torch.full((len(words), seq_len), self.EOS_TOKEN, dtype=torch.long, device=dev)
        tgt = torch.full((len(words), seq_len), -100, dtype=torch.long, device=dev)

        for i, word in enumerate(words):
            raw = list(word.encode("utf-8", errors="replace"))[: self.max_bytes]
            full = [self.BOS_TOKEN, *raw, self.EOS_TOKEN]
            n = min(len(full) - 1, seq_len)
            inp[i, :n] = torch.tensor(full[:n], dtype=torch.long, device=dev)
            tgt[i, :n] = torch.tensor(full[1 : n + 1], dtype=torch.long, device=dev)
        return inp, tgt

    def forward(self, z: torch.Tensor, byte_ids: torch.Tensor) -> torch.Tensor:
        """Compute byte logits ``(B, L, 258)`` given latent ``z (B, d_model)`` and ``byte_ids (B, L)``."""
        if z.dim() != 2:
            raise ValueError(f"Expected z of shape (B, d_model), got {tuple(z.shape)}")
        bsz, seq_len = byte_ids.shape
        cond = self.cond_proj(z).unsqueeze(1)  # (B, 1, d_model)
        tok = self.byte_emb(byte_ids)          # (B, L, d_model)
        seq = torch.cat([cond, tok], dim=1)    # (B, L + 1, d_model)

        pos_idx = torch.arange(seq.shape[1], device=seq.device)
        seq = seq + self.pos_emb(pos_idx).unsqueeze(0)
        for blk in self.blocks:
            seq = blk(seq)
        seq = self.norm(seq[:, 1:, :])  # drop conditioning slot, keep byte positions
        return self.head(seq)

    def compute_loss(
        self, z: torch.Tensor, words_or_bytes: Sequence[str] | torch.Tensor
    ) -> torch.Tensor:
        """Cross-entropy training loss over UTF-8 bytes + EOS."""
        if isinstance(words_or_bytes, torch.Tensor):
            # Assume tensor contains raw byte/EOS targets of shape (B, L) without BOS
            bsz, seq_len = words_or_bytes.shape
            bos = torch.full((bsz, 1), self.BOS_TOKEN, dtype=torch.long, device=z.device)
            inp = torch.cat([bos, words_or_bytes[:, :-1]], dim=1)
            tgt = words_or_bytes
        else:
            inp, tgt = self.encode_words(words_or_bytes, device=z.device)

        logits = self.forward(z, inp)
        return F.cross_entropy(logits.reshape(-1, self.VOCAB_SIZE), tgt.reshape(-1), ignore_index=-100)

    @torch.no_grad()
    def generate(
        self,
        z: torch.Tensor,
        max_bytes: int | None = None,
        top_k: int | None = None,
        temperature: float = 1.0,
    ) -> list[str]:
        """Autoregressively decode strings conditioned on latent vectors ``z (B, d_model)``."""
        was_training = self.training
        self.eval()
        try:
            bsz = z.shape[0]
            limit = min(self.max_bytes, int(max_bytes or self.max_bytes))
            cur = torch.full((bsz, 1), self.BOS_TOKEN, dtype=torch.long, device=z.device)
            finished = torch.zeros(bsz, dtype=torch.bool, device=z.device)
            collected: list[list[int]] = [[] for _ in range(bsz)]

            for _ in range(limit):
                logits = self.forward(z, cur)[:, -1, :]
                if top_k is not None and top_k > 0:
                    vals, _ = torch.topk(logits, k=min(top_k, logits.shape[-1]), dim=-1)
                    cutoff = vals[:, -1:]
                    logits = logits.masked_fill(logits < cutoff, float("-inf"))
                    probs = F.softmax(logits / max(temperature, 1e-5), dim=-1)
                    next_tok = torch.multinomial(probs, num_samples=1).squeeze(-1)
                elif temperature != 1.0 and temperature > 0.0:
                    probs = F.softmax(logits / temperature, dim=-1)
                    next_tok = torch.multinomial(probs, num_samples=1).squeeze(-1)
                else:
                    next_tok = logits.argmax(dim=-1)

                for i in range(bsz):
                    if not finished[i]:
                        tok_id = int(next_tok[i].item())
                        if tok_id == self.EOS_TOKEN or tok_id == self.BOS_TOKEN:
                            finished[i] = True
                        elif 0 <= tok_id <= 255:
                            collected[i].append(tok_id)
                if bool(finished.all()):
                    break
                cur = torch.cat([cur, next_tok.unsqueeze(1)], dim=1)

            return [bytes(b).decode("utf-8", errors="replace") for b in collected]
        finally:
            if was_training:
                self.train()


# ---------------------------------------------------------------------------
# 5. MorphHRRTransformerLM
# ---------------------------------------------------------------------------

class MorphHRRTransformerLM(nn.Module):
    """Causal Transformer LM powered by a vocabulary-free ``MorphHRREmbedding`` frontend.

    Supports BOTH:
    1. Continuous holographic next-word prediction via ``HoloByteLatentLoss``
       (plus optional ``HoloMicroDecoder`` for OOV byte synthesis), AND
    2. Hybrid discrete vocabulary readout via ``lm_head`` when ``vocab_size`` is
       provided (for direct perplexity / accuracy comparison against ``nn.Embedding``).
    """

    def __init__(
        self,
        d_model: int = 256,
        n_layers: int = 4,
        n_heads: int = 4,
        hrr_dim: int = 1024,
        max_seq_len: int = 256,
        vocab_size: int | None = None,
        mode: str = "osc",
        dropout: float = 0.1,
        clifford_morphemes: bool = True,
        use_micro_decoder: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.hrr_dim = int(hrr_dim)
        self.max_seq_len = int(max_seq_len)
        self.vocab_size = int(vocab_size) if vocab_size is not None else None

        self.frontend = MorphHRREmbedding(
            d_model=self.d_model,
            hrr_dim=self.hrr_dim,
            mode=mode,
            clifford_morphemes=clifford_morphemes,
            dropout=dropout,
        )
        self.pos_emb = nn.Embedding(self.max_seq_len, self.d_model)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.blocks = nn.ModuleList(
            [
                _CausalTransformerBlock(self.d_model, n_heads=n_heads, dropout=dropout)
                for _ in range(n_layers)
            ]
        )
        self.norm = nn.LayerNorm(self.d_model)
        self.latent_head = nn.Linear(self.d_model, self.hrr_dim)
        self.latent_loss = HoloByteLatentLoss()

        self.micro_decoder: HoloMicroDecoder | None = (
            HoloMicroDecoder(d_model=self.d_model) if use_micro_decoder else None
        )
        self.lm_head: nn.Linear | None = (
            nn.Linear(self.d_model, self.vocab_size, bias=False)
            if self.vocab_size is not None
            else None
        )

    def forward(
        self,
        x: torch.Tensor | Sequence[str] | Sequence[Sequence[str]],
        prefix_ids: torch.Tensor | None = None,
        suffix_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        """Run causal Transformer forward pass.

        Returns a dict with:
        - ``"hidden"``: ``(B, T, d_model)``
        - ``"latent_pred"``: ``(B, T, hrr_dim)``
        - ``"logits"``: ``(B, T, vocab_size)`` if ``vocab_size`` was configured else ``None``
        """
        h = self.frontend(x, prefix_ids=prefix_ids, suffix_ids=suffix_ids)
        if h.dim() == 2:
            h = h.unsqueeze(0)
        _, seq_len, _ = h.shape
        if seq_len > self.max_seq_len:
            raise ValueError(f"Sequence length {seq_len} exceeds max_seq_len {self.max_seq_len}")

        pos = torch.arange(seq_len, device=h.device)
        h = self.drop(h + self.pos_emb(pos).unsqueeze(0))
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)

        latent_pred = self.latent_head(h)
        logits = self.lm_head(h) if self.lm_head is not None else None
        return {"hidden": h, "latent_pred": latent_pred, "logits": logits}

    def compute_latent_loss(
        self,
        inputs: torch.Tensor | Sequence[Sequence[str]],
        targets: torch.Tensor | Sequence[Sequence[str]],
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute ``HoloByteLatentLoss`` between next-step predicted latents and target HRR vectors."""
        out = self.forward(inputs)
        pred = out["latent_pred"]
        assert pred is not None

        if isinstance(targets, torch.Tensor):
            tgt = targets.to(device=pred.device, dtype=pred.dtype)
        else:
            tgt, _, _ = self.frontend.encode_tokens(targets, device=pred.device)
            if tgt.dim() == 2:
                tgt = tgt.unsqueeze(0)

        return self.latent_loss(pred, tgt, mask=mask)

    def compute_ce_loss(
        self,
        inputs: torch.Tensor | Sequence[Sequence[str]],
        target_ids: torch.Tensor,
        ignore_index: int = -100,
    ) -> torch.Tensor:
        """Compute discrete next-token cross-entropy loss when ``vocab_size`` is set."""
        if self.lm_head is None:
            raise RuntimeError("compute_ce_loss requires MorphHRRTransformerLM(vocab_size=...)")
        out = self.forward(inputs)
        logits = out["logits"]
        assert logits is not None
        return F.cross_entropy(
            logits.reshape(-1, self.vocab_size),  # type: ignore[arg-type]
            target_ids.reshape(-1),
            ignore_index=ignore_index,
        )


__all__ = [
    "CliffordTorusEmbedding",
    "MorphHRREmbedding",
    "HoloByteLatentLoss",
    "HoloMicroDecoder",
    "MorphHRRTransformerLM",
    "torch_bind",
    "torch_unbind",
    "torch_normalize",
]
