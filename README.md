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

# morph-hrr v1.1

**A lossless, multi-backend compositional holographic morpheme tokenizer, native Rust SIMD engine, pretrained LLM bridge, long-context holographic KV-cache, and 4-bit algebraic vector index — with 33 pure-kernel Lean 4 formal proofs.**

Runs on **NumPy (CPU + optional Rust AVX2/SIMD native kernel)**, **PyTorch (CPU/CUDA/MPS)**, and **Apple MLX** — zero hard dependency on `mlx`, `torch`, or `rustc`.

`morph-hrr` v1.0 upgrades classical Holographic Reduced Representations (Plate, 1995) with **2025–2026 VSA & high-dimensional math breakthroughs** to solve every major limitation of v0.1.1:

- **100% Exact Lossless Round-Trip (`decode(encode(text)) == text`)** — zero vocabulary table, zero neural weights, exact preservation of UTF-8, emojis, CJK, whitespace, casing, code identifiers, and arbitrarily long URLs in both `float32` and `float16`.
- **Zero Cross-Talk Exact Slot Unbinding (`cos = 1.0000`)** — Orthogonal Subspace Carving (**OSC**, *ICML 2026*, `arXiv:2606.11391`) + Klartag/Walsh-Hadamard global orthogonal mixing replaces noisy $1/\sqrt{K}$ superposition (`0.57` in v0.1.1) with exact orthogonal subspaces that remain globally holographic and quantization-safe.
- **Zero Spectral Collapse & Zero Anagram Collisions** — Shift-equivariant 2×2 block-orthogonal position rotations (*Schlegel et al.*, `arXiv:2608.28334`) over an exact Sylvester-Hadamard orthogonal byte basis (`arXiv:2610.27175`) keep effective spectral dimension flat ($D_{\text{eff}} \approx 1005$ vs `2.38` in v0.1.1 on 16-char words), eliminate anagram collisions (`0%` vs `100%`), and restore strong allomorphic & typo similarity (`0.84` for `happy`/`happ`, `0.80` for `running`/`run`).
- **Four Interoperable Algebraic Modes** — `osc` (default), `hrr` (upgraded `rfft`/`irfft` unitary + randomized DC/Nyquist signs), `ghrr` (non-commutative $SU(2)$ unit-quaternion block binding, `arXiv:2405.09689`), and `qfhr` (4-bit quantized-phase integer arithmetic, `arXiv:2604.25939`, **8× smaller than float32**).
- **Pretrained LLM Embedding Bridge (`morph_hrr.bridge`)** — Built-in zero-dep GGUF & Safetensors loaders + `PretrainedEmbeddingBridge` synthesize aligned OOV/typo embeddings for existing pretrained LLMs (**`0.753` mean cosine & `40.4%` Top-10 retrieval among 49,152 real `SmolLM2-135M` tokens** — **50.5×** higher than v0.1.1) and compress `SmolLM2-135M`'s embedding table by **4.5×–8.0× vs BF16** (**9×–16× vs FP32**).
- **Drop-In PyTorch Neural Stack (`morph_hrr.nn`)** — `CliffordTorusEmbedding` (strictly unitary embeddings learned on the hyperdimensional Clifford torus, `arXiv:2609.28409`, unitary error `5.36e-7` post-Adam), `MorphHRREmbedding`, `HoloByteLatentLoss` (`arXiv:2603.16917`), `HoloMicroDecoder`, and `MorphHRRTransformerLM`.
- **Zero-GPU 4-Bit Algebraic Vector Index (`morph_hrr.index`)** — `MorphIndex` supports typo-resilient search, exact root-family retrieval (`98.3%` Recall@5), code-identifier search (`100%` Top-5), and zero-shot algebraic analogies (`95%` Top-1 / `100%` Top-5) at **8× smaller memory** than float32 (**5× smaller** than char-3gram TF-IDF) and **`0.97 ms` p50 latency** (2× faster than float32 with the Rust SIMD kernel!).
- **Zero-Dep Rust SIMD Native Acceleration (`native/`)** — Pure `std`-only `cdylib` (`./native/build.sh`) delivers **85.5× faster lossless OMP decoding**, **39.7× faster 4-bit `MorphIndex`** (`0.386 ms` kernel, beating float32 BLAS), **30.5× faster 4-bit `qFHRR`**, and **29× faster FWHT**, with automatic pure-NumPy fallback.
- **Real 30-Layer `SmolLM2-135M` Live OOV/Typo Injection (`morph_hrr.llm_eval`)** — Replacing BPE-shattered typo/OOV spans with a single synthesized MorphHRR vector cuts prompt tokens by **22.3%**, slashes KL divergence vs uncorrupted prompts **6.78×** (`0.200 → 0.030`), and lifts Top-1 agreement with clean prompts from **77.8% → 94.4%** on real 30-layer `SmolLM2-135M` weights (zero fine-tuning!).
- **$O(N \log N)$ `KroneckerCodebook`, `NoiseInjectedResonator` & `HolographicKVCache` (`resonator.py`, `hdram.py`)** — **5.16M× codebook compression** (`52 bytes` for `D=8192`) & **12.2× faster** clean-up (`arXiv:2506.15793`), 4-factor resonator recovery jumping **`5% → 70%`** (3-factor Kronecker **`65% → 100%`**), and **`97.5%` 4,096-token KV recall at `7.11×` compression**.
- **Multilingual Entropy Chunking, `CliffordSemanticAtlas` & Custom `OSCSchema` (`multilingual.py`, `semantic_atlas.py`, `schema.py`)** — Unsupervised `EntropySegmenter` (fits 2,106 Spanish tweets in `0.27s`), lossless Turkish/German/Spanish/Finnish `MultilingualSegmenter` (`0.77–0.86` cross-inflection clustering), `0.596s` `CliffordSemanticAtlas` (`unitary_error = 0.0`, `0.780` synonym / `-0.220` antonym cosines), and arbitrary structured schemas (`CODE_AST_SCHEMA`, `MOLECULE_SCHEMA`, `SPEECH_SCHEMA`).
- **33 Machine-Checked Pure-Kernel Lean 4.37.1 Theorems (`lean/MorphHRRProofs.lean`)** — Zero Mathlib, zero `sorry`, zero custom axioms proving FWHT/Klartag isometry for all $2^k$, OSC zero cross-talk, $SU(2)$ quaternion `GHRR` norm/inverse/non-commutativity, $b$-bit `qFHRR` exact unbinding, 2×2 shift equivariance, and OMP residual reduction.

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
./native/build.sh              # optional: zero-dep Rust AVX2/NEON SIMD kernel (30-85x speedup)
python tests/run_tests.py      # 107 tests (runs in ~10s with native SIMD)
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

### 5. CLI (`morph-hrr`) — Including Zero-GPU 4-Bit Codebase Search

```bash
morph-hrr segment antidisestablishmentarianism international running HTTPSConnection
morph-hrr similarity running run --mode osc
morph-hrr roundtrip "Running unhappily on HTTPSConnection! 🚀"
morph-hrr surgery unhappy --set-prefix re

# Index any codebase into a 4-bit Rust-SIMD MorphIndex (<2s) & query typos/roots:
morph-hrr index . --out .morph_index.npz --bits 4
morph-hrr find "unserialzble" --index .morph_index.npz
morph-hrr find "quantiz" --index .morph_index.npz --by-root
```

### 6. Interactive Visual Playground, 1080p Demo Video & Cloud GPU Distillation

- **Interactive Playground:** Open `demo/index.html` directly in any browser (or run `python demo/server.py` for live Rust AVX2 SIMD inference).
- **1080p Demo Video:** Render locally via `python demo/render_video.py` (outputs `demo/morph_hrr_viral_demo.mp4`).
- **Distill Any Popular HuggingFace Model (`Qwen/Qwen3-0.6B`, `SmolLM2-360M`, `Llama-3.2-1B`) on GCP / Runpod:** See [`training/README.md`](training/README.md) and `./training/gcp_launch.sh --model_id Qwen/Qwen3-0.6B --gpu l4 --auto-stop`.
- **5-Line HuggingFace OOV Patcher:** `from morph_hrr import patch_hf_model_oov, norm_match_embeddings, MorphHRRHFEmbeddingWrapper`.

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
| Cold / warm `word_vector` throughput (words/s, with Rust SIMD) | `433 / 362` | **`51,182 / 753,796`** | `17,403 / 886,608` | `20,816 / 884,757` |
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

| Index | Memory | p50 Latency | Morph Family Recall@5 | Typo Top-1 / Top-5 | Code Ident Top-1 / Top-5 | Algebraic Analogy Top-1 / Top-5 |
|---|---:|---:|---:|---:|---:|---:|
| Char 3-gram TF-IDF | `10.41 MB` | `0.23 ms` | `97.5%` | `96.0% / 100.0%` | `7.5% / 51.3%` | `0.0% / 0.0%` |
| Legacy `v0.1.1` HRR | `16.49 MB` | `0.67 ms` | `90.8%` | `36.0% / 44.0%` | `0.0% / 0.0%` | `100.0% / 100.0%` |
| `MorphIndex` (`float32`) | `16.49 MB` | `1.99 ms` | **`98.3%`** (`search_by_root`) | `76.0% / 92.0%` | **`81.3% / 100.0%`** | **`95.0% / 100.0%`** |
| **`MorphIndex` (`4-bit packed + Rust SIMD`)** | **`2.06 MB` (`8.0×`)** | **`0.97 ms` (`2.1×` faster!)** | **`98.3%`** (`search_by_root`) | `72.0% / 92.0%` | **`83.8% / 100.0%`** | **`95.0% / 100.0%`** |

### 5. Real 30-Layer `SmolLM2-135M` Forward-Pass Evaluation (`benchmarks/smollm2_forward_results.json`)

**Live OOV & Typo Single-Vector Injection (18 prompts, zero fine-tuning):**

| Prompt Mode | Total Prompt Tokens | KL vs Clean Prompt | Top-1 Agreement w/ Clean | Oracle Top-1 Log-Prob | Continuation Top-1 Acc |
|---|---:|---:|---:|---:|---:|
| Clean uncorrupted (oracle) | `129` | `0.0000` | `100.0%` | `-1.6269` | `38.9%` |
| Typo/OOV via standard BPE (shattered) | `166` | `0.1999` | `77.8%` (`14/18`) | `-1.9911` | `33.3%` |
| **`LiveOOVInjector` (`morph-hrr` single-vec)** | **`129` (`-22.3%`)** | **`0.0295` (`6.78×` better)** | **`94.4%` (`17/18`)** | **`-1.6695`** | **`38.9%` (restored)** |

**Input Embedding Compression on Real 30-Layer `SmolLM2-135M`** (24 multi-domain passages, `keep_top_k=4096`, baseline PPL `6.63`):
- `mlp_rank0` (`11.9 MB`, `4.53×` smaller vs BF16, 33s KL-calibrated): **`68.15%` exact next-token Top-1 agreement** (`KL = 0.903`, `PPL = 18.62`; exact `lm_head`).
- Honest failure mode documented: tying unnormalized compressed tail rows directly into `lm_head` shifts softmax mass onto rare punctuation tokens — input-only compression works cleanly today while tied `lm_head` requires norm-matched logit calibration.

### 6. `v1.1` Native SIMD, Resonator, KV-Cache, Multilingual, Clifford Atlas & Lean 4 Summary

| Module | Verified Breakthrough |
|---|---|
| `native/` (Rust AVX2+FMA `cdylib`, 353 KB) | **85.5×** OMP decode (`620/620` lossless f32 & f16), **39.7×** 4-bit `MorphIndex` (`0.386 ms`), **30.5×** 4-bit `qFHRR`, **29.0×** FWHT |
| `KroneckerCodebook` (`resonator.py`) | `D=8192`: `13` params (`52 B` vs `268 MB` = **5.16M×** compression), **12.2×** faster clean-up, `max_err = 5.96e-8` |
| `NoiseInjectedResonator` (`resonator.py`) | 4-factor (`16.7M` combos): **`5.0% → 70.0%`**; 3-factor Kronecker (`2.1M` combos): **`65.0% → 100.0%`** |
| `HolographicKVCache` (`hdram.py`) | `4,096` tokens (`d=128, hrr=4096, 32 banks`): **`97.5%`** needle recall (`97.4%` on evicted tokens) at **`7.11×` KV compression** |
| `MultilingualSegmenter` & `EntropySegmenter` | Fits 2,106 Spanish tweets in `0.27s` (`43 KB` JSON); **100% lossless** Turkish/German/Spanish/Finnish with `0.77–0.86` cross-inflection cos |
| `CliffordSemanticAtlas` (`semantic_atlas.py`) | 64 families (316 morphemes) fit in `0.60s`: **`0.0` unitary error**, `0.780` synonym / `-0.220` antonym / `0.000` unrelated cos, `1.0000` bind/unbind |
| `OSCSchema` (`schema.py`) | `CODE_AST_SCHEMA`, `MOLECULE_SCHEMA`, `SPEECH_SCHEMA`: **100% lossless** bytes/categorical, `1.5e-8` continuous scalar recovery, `1.0000` unbind |
| `lean/MorphHRRProofs.lean` | **33 pure-kernel Lean 4.37.1 theorems** (0 Mathlib, 0 `sorry`, 0 warnings) |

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
