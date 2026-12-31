# morph-hrr — Repo Agent Guide

## Overview
`morph-hrr` v1.0 is a multi-backend (`numpy`, `torch`, `mlx`) lossless compositional holographic morpheme tokenizer, pretrained LLM embedding bridge, and 4-bit algebraic vector index.

## Layout
- `src/morph_hrr/backends.py` — Dynamic multi-backend ops (`numpy`/`torch`/`mlx`), `fwht`, `rfft_bind`/`rfft_unbind`, `block2_rotate`.
- `src/morph_hrr/hrr.py` — Upgraded `rfft`/`irfft` unitary HRR primitives, `make_orthogonal_bank`, non-forgetting `HolographicContext`.
- `src/morph_hrr/osc.py` — Orthogonal Subspace Carving (`OSCEngine`, `OSCRole`), shift-equivariant byte codec, Klartag-Hadamard mixing, iterative peel-off OMP lossless decoder.
- `src/morph_hrr/ghrr.py` — Non-commutative $SU(2)$ unit-quaternion block binding.
- `src/morph_hrr/qfhr.py` — 4-bit quantized-phase integer FHRR (`QFHRRCodec`).
- `src/morph_hrr/morphemes.py` — Longest-first recursive morphological analyzer, reversible English morphophonology, code identifier splitting, pluggable `Segmenter` protocol.
- `src/morph_hrr/tokenizer.py` — Multi-mode `MorphemeTokenizer` with 100% lossless UTF-8 `encode()`/`decode()` and algebraic word surgery.
- `src/morph_hrr/nn.py` — Optional PyTorch `CliffordTorusEmbedding`, `MorphHRREmbedding`, `HoloByteLatentLoss`, `HoloMicroDecoder`, `MorphHRRTransformerLM`.
- `src/morph_hrr/bridge.py` — Zero-dep GGUF & Safetensors loaders + `PretrainedEmbeddingBridge` (OOV synthesis & embedding table compression).
- `src/morph_hrr/index.py` — Float32 and 4-bit packed `MorphIndex` (root/affix/typo/code/analogy search).
- `src/morph_hrr/cli.py` — `morph-hrr` CLI (`segment`, `similarity`, `roundtrip`, `surgery`).
- `src/morph_hrr/_native.py` + `native/` — Zero-dep Rust AVX2/FMA SIMD `cdylib` (`./native/build.sh`).
- `src/morph_hrr/resonator.py` — $O(N\log N)$ `KroneckerCodebook` & `NoiseInjectedResonator`.
- `src/morph_hrr/hdram.py` — `HDRAMMemory`, `HolographicKVCache`, & `capacity_budget`.
- `src/morph_hrr/multilingual.py` — `EntropySegmenter` & `MultilingualSegmenter`.
- `src/morph_hrr/semantic_atlas.py` — Strictly-unitary `CliffordSemanticAtlas`.
- `src/morph_hrr/schema.py` — Generalized multi-slot `OSCSchema` & `SchemaEncoder`.
- `src/morph_hrr/llm_eval.py` — Pure-PyTorch 30-layer `SmolLM2Model`, `GGUFBpeTokenizer`, `MorphHRRCompressedEmbedLayer`, & `LiveOOVInjector`.
- `lean/MorphHRRProofs.lean` — 33 pure-kernel Lean 4.37.1 machine-checked theorems.
- `tests/` — Full 107-case multi-backend test suite (`tests/run_tests.py`).
- `benchmarks/` — Reproducible benchmark suite (`benchmarks/run_all.py`, `benchmarks/bench_smollm2_forward_ppl.py`, `benchmarks/results.json`, `benchmarks/smollm2_forward_results.json`).

## Running Tests & Benchmarks
```bash
PYTHONPATH=src /home/dell/Projects/human-bci-bench/.venv/bin/python tests/run_tests.py
PYTHONPATH=src /home/dell/Projects/human-bci-bench/.venv/bin/python benchmarks/run_all.py
```

## Rules
- Keep `numpy` as the only required runtime dependency (`torch` and `mlx` must remain optional / lazy-imported).
- Never regress lossless round-trip accuracy (`decode(encode(text)) == text` must stay 100% across `float32` and `float16`).
- Never use `grep`/`egrep`/`fgrep`; use `rg`.
