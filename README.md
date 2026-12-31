---
license: mit
tags:
  - hrr
  - vsa
  - ghrr
  - qfhr
  - osc
  - holographic-reduced-representations
  - tokenizer
  - morphology
  - embeddings
  - numpy
  - pytorch
  - mlx
  - compositional
language: multilingual
pipeline_tag: feature-extraction
---

# morph-hrr v1.0

**A lossless, multi-backend compositional holographic morpheme tokenizer, pretrained LLM embedding bridge, and 4-bit algebraic vector index.**

Runs on **NumPy (CPU)**, **PyTorch (CPU/CUDA/MPS)**, and **Apple MLX** — zero hard dependency on `mlx` or `torch`.

`morph-hrr` v1.0 upgrades classical Holographic Reduced Representations (Plate, 1995) with **2025–2026 VSA & high-dimensional math breakthroughs** to solve every major limitation of v0.1.1:

- **100% Exact Lossless Round-Trip (`decode(encode(text)) == text`)** — zero vocabulary table, zero neural weights, exact preservation of UTF-8, emojis, CJK, whitespace, casing, code identifiers, and arbitrarily long URLs in both `float32` and `float16`.
- **Zero Cross-Talk Exact Slot Unbinding (`cos = 1.0000`)** — Orthogonal Subspace Carving (**OSC**, *ICML 2026*, `arXiv:2606.11391`) + Klartag/Walsh-Hadamard global orthogonal mixing replaces noisy $1/\sqrt{K}$ superposition (`0.57` in v0.1.1) with exact orthogonal subspaces that remain globally holographic and quantization-safe.
- **Zero Spectral Collapse & Zero Anagram Collisions** — Shift-equivariant 2×2 block-orthogonal position rotations (*Schlegel et al.*, `arXiv:2608.28334`) over an exact Sylvester-Hadamard orthogonal byte basis (`arXiv:2610.27175`) keep effective spectral dimension flat ($D_{\text{eff}} \approx 1005$ vs `2.38` in v0.1.1 on 16-char words), eliminate anagram collisions (`0%` vs `100%`), and restore strong allomorphic & typo similarity (`0.84` for `happy`/`happ`, `0.80` for `running`/`run`).
- **Four Interoperable Algebraic Modes** — `osc` (default), `hrr` (upgraded `rfft`/`irfft` unitary + randomized DC/Nyquist signs), `ghrr` (non-commutative $SU(2)$ unit-quaternion block binding, `arXiv:2405.09689`), and `qfhr` (4-bit quantized-phase integer arithmetic, `arXiv:2604.25939`, **8× smaller than float32**).
- **Pretrained LLM Embedding Bridge (`morph_hrr.bridge`)** — Built-in zero-dep GGUF & Safetensors loaders + `PretrainedEmbeddingBridge` synthesize aligned OOV/typo embeddings for existing pretrained LLMs (**`0.753` mean cosine & `40.4%` Top-10 retrieval among 49,152 real `SmolLM2-135M` tokens** — **50.5×** higher than v0.1.1) and compress `SmolLM2-135M`'s embedding table by **4.5×–8.0× vs BF16** (**9×–16× vs FP32**).
- **Drop-In PyTorch Neural Stack (`morph_hrr.nn`)** — `CliffordTorusEmbedding` (strictly unitary embeddings learned on the hyperdimensional Clifford torus, `arXiv:2609.28409`, unitary error `5.36e-7` post-Adam), `MorphHRREmbedding`, `HoloByteLatentLoss` (`arXiv:2603.16917`), `HoloMicroDecoder`, and `MorphHRRTransformerLM`.
- **Zero-GPU 4-Bit Algebraic Vector Index (`morph_hrr.index`)** — `MorphIndex` supports typo-resilient search, exact root-family retrieval (`98.3%` Recall@5), code-identifier search (`100%` Top-5), and zero-shot algebraic analogies (`95%` Top-1 / `100%` Top-5) at **8× smaller memory** than float32 (**5× smaller** than char-3gram TF-IDF).

---

## Install

```bash
pip install morph-hrr              # NumPy-only core (Linux / macOS / Windows)
pip install "morph-hrr[torch]"     # + PyTorch neural modules (CPU / CUDA / MPS)
pip install "morph-hrr[mlx]"       # + Apple Silicon MLX acceleration
```

Development:

```bash
git clone https://github.com/thebasedcapital/morph-hrr.git && cd morph-hrr
pip install -e ".[test]"
python tests/run_tests.py
```

---

## Quickstarts

### 1. Lossless Compositional Tokenization & Exact Algebraic Word Surgery

```python
from morph_hrr import MorphemeTokenizer, unbind, cosine_similarity

tok = MorphemeTokenizer(dim=2048, mode="osc", backend="auto")

# Exact lossless round-trip for arbitrary UTF-8, code, whitespace, emojis:
text = "Running unhappily on antidisestablishmentarianism & HTTPSConnection! 🚀 日本語\n  tabs\tand spaces."
vecs = tok.encode(text)             # shape (13, 2048), zero vocabulary table
assert tok.decode(vecs) == text     # 100.0% bit-exact lossless recovery

# Exact slot unbinding (cosine = 1.0000 via Orthogonal Subspace Carving):
v_unhappy = tok.word_vector("unhappy")
rec_prefix = unbind(v_unhappy, tok.prefix_role)
print(cosine_similarity(rec_prefix, tok.bytes_vector("un")))   # 0.999999

# Algebraic word surgery -> decode the novel vector directly back to text:
v_rehappy = tok.swap_prefix(v_unhappy, "re")
print(tok.decode_word(v_rehappy))                              # "rehappy"
print(cosine_similarity(v_rehappy, tok.word_vector("rehappy")))# 0.9972

# Shared roots, morphophonology, and anagram immunity:
print(cosine_similarity(tok.word_vector("running"), tok.word_vector("run")))    # ~0.80
print(cosine_similarity(tok.word_vector("stop"), tok.word_vector("pots")))      # ~0.08 (not 1.0!)
```

### 2. Pretrained LLM Embedding Bridge (Zero-Shot OOV & Table Compression)

```python
from morph_hrr import (
    PretrainedEmbeddingBridge,
    load_gguf_vocab,
    load_safetensors_embeddings,
)

# Zero-dependency pure-Python GGUF + Safetensors loaders:
vocab = load_gguf_vocab("SmolLM2-360M-Instruct-Q8_0.gguf")               # 49,152 tokens
emb = load_safetensors_embeddings("SmolLM2-135M.safetensors")            # (49152, 576)

bridge = PretrainedEmbeddingBridge(hrr_dim=2048, use_mlp=True).fit(vocab, emb)

# Synthesize a pretrained-aligned embedding for any unseen OOV / typo / coined word:
vec_oov = bridge.synthesize_hybrid("Ġunquantizability")                  # shape (576,)

# Compress the 54 MB BF16 embedding table to 6.75–11.9 MB (4.5x–8.0x smaller):
report = bridge.compress_table(vocab, emb, keep_top_k=4096)
print(report["compression_ratio_vs_bf16"], report["tail_mean_cosine"])
```

### 3. Drop-In PyTorch Transformer with Clifford-Torus & HoloByte Loss

```python
from morph_hrr import (
    CliffordTorusEmbedding,
    MorphHRREmbedding,
    HoloByteLatentLoss,
    HoloMicroDecoder,
    MorphHRRTransformerLM,
)

# Strictly unitary learnable embeddings (|rfft(e)| == 1.0 even after AdamW updates):
cliff = CliffordTorusEmbedding(num_embeddings=512, dim=1024)
assert cliff.unitary_error() < 1e-5

# Vocab-free compositional Transformer LM:
lm = MorphHRRTransformerLM(d_model=256, n_layers=4, n_heads=4, hrr_dim=1024)
```

### 4. Zero-GPU 4-Bit Algebraic Vector Index (`MorphIndex`)

```python
from morph_hrr import MorphIndex

idx = MorphIndex(dim=2048, quantize_bits=4)   # 8x smaller than float32 (1 KB/entry)
idx.add_many(["serialize", "unserializable", "deserialization", "reserialized", "unhappy", "rehappy", "HTTPSConnection"])

idx.search("unserializble", top_k=3)                     # typo-tolerant search
idx.search_by_root("serialize", top_k=5)                 # retrieves entire morphological family
idx.search_analogy("unhappy", set_prefix="re", top_k=3)  # -> "rehappy"
idx.save("terms.npz")
```

### 5. CLI (`morph-hrr`)

```bash
morph-hrr segment antidisestablishmentarianism international running HTTPSConnection
morph-hrr similarity running run --mode osc
morph-hrr roundtrip "Running unhappily on HTTPSConnection! 🚀"
morph-hrr surgery unhappy --set-prefix re
```

---

## Verified Benchmarks (`benchmarks/results.json`)

Reproduce all four benchmarks end-to-end with `python benchmarks/run_all.py`.

### 1. Algebra, Context Retention & Lossless Codec (`dim=2048`)

| Metric | Legacy `v0.1.1` | **`v1.0 osc` (default)** | `v1.0 ghrr` | `v1.0 qfhr` (4-bit) |
|---|---:|---:|---:|---:|
| Effective spectral dim $D_{\text{eff}}$ (`"characterization"`, 16 chars) | `2.38` (collapsed) | **`1005.15`** | **`1058.20`** | **`1383.71`** |
| Anagram collision rate (`stop/pots`, `live/evil`, `listen/silent`, …) | `100%` (`cos=1.000`) | **`0%`** (`cos=0.090`) | **`0%`** (`cos=0.135`) | **`0%`** (`cos=-0.004`) |
| Slot recovery cosine (1 / 2 / 3 slots → mean) | `0.690` (`0.575` 3-slot) | **`1.0000`** | `0.660` | `0.387` |
| Allomorph & typo mean cosine (5 pairs) | `0.492` | **`0.796`** | `0.528` | `0.425` |
| 128-token context retention at token 0 | `0.025` (erased) | **`0.105`** (`HolographicContext`) | — | — |
| Lossless round-trip (`56` multilingual/code/URL/emoji docs, f32 & f16) | Not supported | **`100.0%` (56/56)** | — | — |
| Cold / warm `word_vector` throughput (words/s) | `615 / 676` | **`17,428 / 661,655`** | `17,629 / 886,356` | `21,432 / 910,144` |
| Storage per token (`dim=2048`) | `4,096 B` (f16) | `4,096 B` (f16) | `4,096 B` (f16) | **`1,024 B`** (`8×` vs f32) |

### 2. Real Pretrained `SmolLM2-135M` (`49,152 × 576`) Bridge & Compression

**2A. Strict Held-Out OOV Synthesis** (500 derived SmolLM2 tokens completely excluded from training; evaluated against all `49,152` real embeddings):

| Method | Mean Cosine | Median Cosine | Top-1 (of 49,152) | Top-10 (of 49,152) | Top-50 (of 49,152) |
|---|---:|---:|---:|---:|---:|
| Random baseline | `-0.0010` | `-0.0028` | `0.0%` | `0.0%` | `0.0%` |
| Legacy `v0.1.1` + Ridge | `0.7374` | `0.7712` | `0.4%` | `0.8%` | `3.0%` |
| `v1.0` Ridge zero-shot | `0.7314` | `0.7686` | `0.4%` | `2.0%` | `4.4%` |
| `v1.0` MLP zero-shot | `0.7385` | `0.7614` | `4.4%` | `13.6%` | `19.6%` |
| **`v1.0` Anchor-Boosted Hybrid** | **`0.7532`** | **`0.7745`** | **`7.4%`** | **`40.4%` (50.5×)** | **`50.0%`** |

**2B. Real `SmolLM2-135M` Embedding Table Compression** (`54.0 MB` BF16 / `108.0 MB` FP32, `keep_top_k=4096`):

| Config | Compressed Size | Compression vs BF16 (vs FP32) | Tail Mean Cosine | Tail Top-10 Retrieval |
|---|---:|---:|---:|---:|
| Ridge (`rank=0`) | **`6.75 MB`** (`47.3 MB` saved) | **`8.00×`** (`16.00×`) | `0.7259` | `3.6%` |
| Ridge + INT8 SVD (`rank=32`) | **`8.25 MB`** (`45.8 MB` saved) | **`6.55×`** (`13.10×`) | `0.7757` | `14.1%` |
| Residual MLP (`rank=0`) | **`11.89 MB`** (`42.1 MB` saved) | **`4.54×`** (`9.09×`) | **`0.7840`** | **`33.3%`** |

*(Also verified `load_gguf_vocab` on `Qwen3-0.6B-Q8_0.gguf`: all `151,936` tokens parsed in `0.076s` and batch-encoded at `7,040 tok/s`.)*

### 3. End-to-End PyTorch Transformer LM (In-Distribution, Zero-Shot OOV & Typo Robustness)

Matched 2-layer causal Transformers (`d_model=128`, 4 heads, 50 epochs) evaluated on held-out in-distribution sequences, **48 unseen novel-morphology OOV words** (`unserializable`, `reoptimize`, `hyperconfigurable`, `underdocumented`, …), and **32 unseen 1-char typos** (`runnnning`, `unhapppy`, `connectted`, …):

| Model Frontend | In-Dist Outcome Top-1 | Zero-Shot OOV Top-1 / Top-5 | Zero-Shot OOV Root Top-1 | Typo Input Top-1 / Top-5 |
|---|---:|---:|---:|---:|
| Standard Discrete `nn.Embedding` | `100.0%` | `0.0% / 0.0%` (`<UNK>`) | `90.6%` | `0.0% / 3.1%` |
| Legacy `morph-hrr` `v0.1.1` | `100.0%` | `39.6% / 59.9%` | `97.9%` | `30.5% / 54.7%` |
| **`morph-hrr` `v1.0` (`OSC` + `CliffordTorus` + `HoloByte`)** | **`100.0%`** | **`58.3% / 85.4%`** | **`100.0%`** | **`100.0% / 100.0%`** |

*`CliffordTorusEmbedding.unitary_error()` after full AdamW training: **`5.36e-7`**.*

### 4. Zero-GPU Retrieval & Analogy Search (`MorphIndex`, 2,061 terms)

| Index | Memory | Morph Family Recall@5 | Typo Top-1 / Top-5 | Code Ident Top-1 / Top-5 | Algebraic Analogy Top-1 / Top-5 |
|---|---:|---:|---:|---:|---:|
| Char 3-gram TF-IDF | `10.41 MB` | `97.5%` | `96.0% / 100.0%` | `7.5% / 51.3%` | `0.0% / 0.0%` |
| Legacy `v0.1.1` HRR | `16.49 MB` | `90.8%` | `36.0% / 44.0%` | `0.0% / 0.0%` | `100.0% / 100.0%` |
| `MorphIndex` (`float32`) | `16.49 MB` | **`98.3%`** (`search_by_root`) | `84.0% / 96.0%` | **`80.0% / 100.0%`** | **`95.0% / 100.0%`** |
| **`MorphIndex` (`4-bit packed`)** | **`2.06 MB` (`8.0×`)** | **`98.3%`** (`search_by_root`) | `84.0% / 96.0%` | **`77.5% / 100.0%`** | **`95.0% / 100.0%`** |

---

## Research Foundations

`morph-hrr` v1.0 builds directly on recent 2025–2026 advances in vector-symbolic architectures and high-dimensional geometry:

- **Orthogonal Subspace Carving (OSC)**: Pence, Yamada, & Singh, *Recursive Binding on a Budget: Subspace Carving in Order-p Tensor Memories*, ICML 2026 (`arXiv:2606.11391`).
- **Shift-Equivariant Real-Valued Sequence Binding**: Schlegel et al., *Real-Valued Hyperdimensional Sequence Representations with Hadamard Product Binding and Shift Equivariance*, Aug 2026 (`arXiv:2608.28334`).
- **Generalized HRR (Non-Commutative Unitary Blocks)**: Yeung et al., *Generalized Holographic Reduced Representations*, updated 2026 (`arXiv:2405.09689`).
- **Quantized-Phase FHRR (`qFHRR`)**: Snyder, Poursiami, & Parsa, *How Much Precision Does FHRR Need? Hardware-Efficient Vector Symbolic Computing with Quantized Phases*, Apr 2026 (`arXiv:2604.25939`).
- **HoloByte Hyperspherical Distillation**: Khasia, *HoloByte: Continuous Hyperspherical Distillation for Tokenizer-Free Modeling*, Mar 2026 (`arXiv:2603.16917`).
- **Clifford-Torus Unitary Embeddings**: Abid & Furlong, *Learning Holographic Reduced Representations with Clifford Variational Autoencoders*, Sep 2026 (`arXiv:2609.28409`).
- **Per-Slot Capacity & Cleanup Geometry**: Velasquez Olivera, Thomas, & Saad (`arXiv:2606.09725`, Jun 2026); Kumar (`arXiv:2606.24948`, Jun 2026); Liu et al. (`arXiv:2506.15793`).
- **High-Dimensional Orthogonal/Hadamard Packing**: Klartag (`arXiv:2504.05042`, updated Jan 2026); Egan et al. (`arXiv:2610.27175`, Oct 2026); Zhang & Cao (`arXiv:2612.40311`, Dec 2026).

---

## License

MIT. See [LICENSE](LICENSE).
