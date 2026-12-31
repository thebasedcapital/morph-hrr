"""morph-hrr: lossless, compositional holographic morpheme tokenizer & ML stack.

Supports NumPy (CPU), PyTorch (CPU/CUDA/MPS), and Apple MLX backends across
four algebraic modes:
- ``osc``  (default): Orthogonal Subspace Carving + shift-equivariant byte codec
           + Klartag-Hadamard mixing + exact lossless OMP decoding.
- ``hrr``  : Upgraded unitary rfft/irfft circular convolution.
- ``ghrr`` : Non-commutative SU(2) unit-quaternion block binding.
- ``qfhr`` : 4-bit quantized-phase integer FHRR.
"""
from __future__ import annotations

__version__ = "1.0.0"

from .backends import available_backends, resolve_backend
from .bridge import (
    CompressedEmbeddingTable,
    PretrainedEmbeddingBridge,
    load_gguf_vocab,
    load_safetensors_embeddings,
)
from .ghrr import (
    ghrr_bind,
    ghrr_encode_bytes,
    ghrr_make_codebook,
    ghrr_make_unitary,
    ghrr_unbind,
)
from .hrr import (
    HolographicContext,
    bind,
    bundle,
    cosine_similarity,
    make_orthogonal_bank,
    make_unitary,
    normalize,
    unbind,
    update_context,
)
from .index import MorphIndex, SearchResult
from .morphemes import (
    MIN_ROOT,
    PREFIXES,
    SUFFIXES,
    DefaultSegmenter,
    MorphemeAnalysis,
    Segmenter,
    analyze,
    reconstruct_surface,
    segment,
    split_identifier,
)
from .osc import OSCEngine, OSCRole
from .qfhr import QFHRRCodec
from .tokenizer import (
    HolographicMorphemeTokenizer,
    MorphemeTokenizer,
    tokenize_lossless,
)

__all__ = [
    "__version__",
    # Backends
    "available_backends",
    "resolve_backend",
    # Tokenizer & CLI-adjacent
    "MorphemeTokenizer",
    "HolographicMorphemeTokenizer",
    "tokenize_lossless",
    # Morphology
    "PREFIXES",
    "SUFFIXES",
    "MIN_ROOT",
    "MorphemeAnalysis",
    "Segmenter",
    "DefaultSegmenter",
    "segment",
    "analyze",
    "split_identifier",
    "reconstruct_surface",
    # Core algebra (HRR / OSC / GHRR / qFHRR)
    "bind",
    "unbind",
    "bundle",
    "normalize",
    "make_unitary",
    "make_orthogonal_bank",
    "cosine_similarity",
    "update_context",
    "HolographicContext",
    "OSCEngine",
    "OSCRole",
    "ghrr_bind",
    "ghrr_unbind",
    "ghrr_make_unitary",
    "ghrr_make_codebook",
    "ghrr_encode_bytes",
    "QFHRRCodec",
    # Real-world bridge & index
    "PretrainedEmbeddingBridge",
    "CompressedEmbeddingTable",
    "load_gguf_vocab",
    "load_safetensors_embeddings",
    "MorphIndex",
    "SearchResult",
    # Optional PyTorch neural modules (lazy-loaded)
    "CliffordTorusEmbedding",
    "MorphHRREmbedding",
    "HoloByteLatentLoss",
    "HoloMicroDecoder",
    "MorphHRRTransformerLM",
]

_NN_EXPORTS = {
    "CliffordTorusEmbedding",
    "MorphHRREmbedding",
    "HoloByteLatentLoss",
    "HoloMicroDecoder",
    "MorphHRRTransformerLM",
}


def __getattr__(name: str):
    if name in _NN_EXPORTS:
        from . import nn as _nn

        return getattr(_nn, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
