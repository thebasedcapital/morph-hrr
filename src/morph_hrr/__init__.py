"""morph-hrr: lossless, compositional holographic morpheme tokenizer & ML stack.

Supports NumPy (CPU + optional Rust AVX2/SIMD native acceleration), PyTorch
(CPU/CUDA/MPS), and Apple MLX backends across four algebraic modes:
- ``osc``  (default): Orthogonal Subspace Carving + shift-equivariant byte codec
           + Klartag-Hadamard mixing + exact lossless OMP decoding.
- ``hrr``  : Upgraded unitary rfft/irfft circular convolution.
- ``ghrr`` : Non-commutative SU(2) unit-quaternion block binding.
- ``qfhr`` : 4-bit quantized-phase integer FHRR.
"""
from __future__ import annotations

__version__ = "1.1.0"

from ._native import HAS_NATIVE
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
from .hdram import HDRAMMemory, HolographicKVCache, capacity_budget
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
from .multilingual import EntropySegmenter, MultilingualSegmenter, detect_script
from .osc import OSCEngine, OSCRole
from .qfhr import QFHRRCodec
from .resonator import KroneckerCodebook, NoiseInjectedResonator, scrambled_hrr_ops
from .schema import (
    CODE_AST_SCHEMA,
    MOLECULE_SCHEMA,
    SPEECH_SCHEMA,
    OSCSchema,
    SchemaEncoder,
    SlotSpec,
)
from .semantic_atlas import CliffordSemanticAtlas
from .tokenizer import (
    HolographicMorphemeTokenizer,
    MorphemeTokenizer,
    tokenize_lossless,
)

__all__ = [
    "__version__",
    "HAS_NATIVE",
    # Backends
    "available_backends",
    "resolve_backend",
    # Tokenizer & CLI-adjacent
    "MorphemeTokenizer",
    "HolographicMorphemeTokenizer",
    "tokenize_lossless",
    # Morphology & multilingual
    "PREFIXES",
    "SUFFIXES",
    "MIN_ROOT",
    "MorphemeAnalysis",
    "Segmenter",
    "DefaultSegmenter",
    "EntropySegmenter",
    "MultilingualSegmenter",
    "detect_script",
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
    # Kronecker cleanup, resonator & HDRAM long-context KV cache
    "KroneckerCodebook",
    "NoiseInjectedResonator",
    "scrambled_hrr_ops",
    "HDRAMMemory",
    "HolographicKVCache",
    "capacity_budget",
    # Semantic Clifford atlas & generalized multi-slot schemas
    "CliffordSemanticAtlas",
    "SlotSpec",
    "OSCSchema",
    "SchemaEncoder",
    "CODE_AST_SCHEMA",
    "MOLECULE_SCHEMA",
    "SPEECH_SCHEMA",
    # Real-world bridge & index
    "PretrainedEmbeddingBridge",
    "CompressedEmbeddingTable",
    "load_gguf_vocab",
    "load_safetensors_embeddings",
    "MorphIndex",
    "SearchResult",
    # Optional PyTorch neural & LLM eval modules (lazy-loaded)
    "CliffordTorusEmbedding",
    "MorphHRREmbedding",
    "HoloByteLatentLoss",
    "HoloMicroDecoder",
    "MorphHRRTransformerLM",
    "GGUFBpeTokenizer",
    "SmolLM2Model",
    "MorphHRRCompressedEmbedLayer",
    "LiveOOVInjector",
    "norm_match_embeddings",
    "MorphHRRHFEmbeddingWrapper",
    "PatchedModelHandle",
    "patch_hf_model_oov",
]

_NN_EXPORTS = {
    "CliffordTorusEmbedding",
    "MorphHRREmbedding",
    "HoloByteLatentLoss",
    "HoloMicroDecoder",
    "MorphHRRTransformerLM",
}

_LLM_EVAL_EXPORTS = {
    "GGUFBpeTokenizer",
    "SmolLM2Model",
    "MorphHRRCompressedEmbedLayer",
    "LiveOOVInjector",
}

_HF_PATCH_EXPORTS = {
    "norm_match_embeddings",
    "MorphHRRHFEmbeddingWrapper",
    "PatchedModelHandle",
    "patch_hf_model_oov",
}


def __getattr__(name: str):
    if name in _NN_EXPORTS:
        from . import nn as _nn

        return getattr(_nn, name)
    if name in _LLM_EVAL_EXPORTS:
        from . import llm_eval as _llm_eval

        return getattr(_llm_eval, name)
    if name in _HF_PATCH_EXPORTS:
        from . import hf_patch as _hf_patch

        return getattr(_hf_patch, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
