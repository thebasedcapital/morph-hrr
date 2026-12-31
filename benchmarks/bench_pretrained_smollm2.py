"""Benchmark 2: Real Pretrained SmolLM2-135M Bridge, Compression & Qwen3-0.6B Vocab.

2A: Strict held-out OOV / morphological synthesis (500 real derived SmolLM2 tokens
    completely excluded from bridge fitting and affix-delta estimation).
2B: Real pretrained embedding table compression on SmolLM2-135M (49,152 x 576 BF16).
2C: Full Qwen3-0.6B GGUF vocabulary inspection (151,936 tokens) & encoding speed.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from morph_hrr import (
    MorphemeTokenizer,
    PretrainedEmbeddingBridge,
    load_gguf_vocab,
    load_safetensors_embeddings,
    segment,
)

SMOLLM2_SAFETENSORS = Path("/home/dell/data/models/bf16/SmolLM2-135M.safetensors")
SMOLLM2_GGUF = Path("/home/dell/data/models/SmolLM2-360M-Instruct-Q8_0.gguf")
QWEN3_GGUF = Path("/home/dell/data/models/Qwen3-0.6B-Q8_0.gguf")


# ---------------------------------------------------------------------------
# Legacy v0.1.1 Vectorized Encoder for Bridge Comparison
# ---------------------------------------------------------------------------

def _legacy_encode_tokens(tokens: list[str], dim: int = 2048, seed: int = 0) -> np.ndarray:
    """Exact legacy v0.1.1 math (Gaussian byte vectors + commutative FFT fold + 3-slot equal bundle)."""
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(256, dim)).astype(np.float32)
    raw /= np.sqrt(np.sum(raw * raw, axis=-1, keepdims=True) + 1e-6)
    byte_ffts = np.fft.rfft(raw, axis=-1)

    def _legacy_unitary(s: int) -> np.ndarray:
        r = np.random.default_rng(s)
        spec = np.ones(dim, dtype=np.complex64)
        half = dim // 2
        ph = r.uniform(0.0, 2.0 * np.pi, max(0, half - 1))
        spec[1:half] = np.exp(1j * ph)
        spec[half + 1 :] = np.conj(spec[1:half][::-1])
        if dim % 2 == 0:
            spec[half] = 1.0
        return np.fft.rfft(np.fft.ifft(spec).real.astype(np.float32))

    p_role = _legacy_unitary(seed + 1_001)
    r_role = _legacy_unitary(seed + 1_002)
    s_role = _legacy_unitary(seed + 1_003)

    def _legacy_bytes_fft(text: str) -> np.ndarray:
        acc = byte_ffts[ord(text[0]) % 256].copy()
        for ch in text[1:]:
            acc = acc * byte_ffts[ord(ch) % 256]
        v = np.fft.irfft(acc, n=dim)
        norm = float(np.sqrt(np.sum(v * v) + 1e-6))
        if not np.isfinite(norm) or norm <= 0.0:
            return np.zeros_like(acc)
        return np.fft.rfft((v / norm).astype(np.float32))

    out = np.zeros((len(tokens), dim), dtype=np.float32)
    for i, tok in enumerate(tokens):
        clean = tok.lstrip("Ġ▁ ") or tok
        p, r, s = segment(clean)
        pieces_fft = []
        if p:
            pieces_fft.append(p_role * _legacy_bytes_fft(p))
        if r:
            pieces_fft.append(r_role * _legacy_bytes_fft(r))
        if s:
            pieces_fft.append(s_role * _legacy_bytes_fft(s))
        if not pieces_fft:
            vec = np.fft.irfft(_legacy_bytes_fft(clean), n=dim).astype(np.float32)
        else:
            vec = np.fft.irfft(np.sum(pieces_fft, axis=0), n=dim).astype(np.float32)
        norm = float(np.sqrt(np.sum(vec * vec) + 1e-6))
        out[i] = vec / norm
    return out


def _eval_retrieval(
    preds: np.ndarray,
    held_out_indices: np.ndarray,
    all_emb_norm: np.ndarray,
) -> dict[str, Any]:
    """Compute cosine stats & Top-1/10/50 NN retrieval over ALL 49,152 SmolLM2 tokens."""
    pred_norms = np.linalg.norm(preds, axis=-1, keepdims=True)
    preds_n = preds / np.maximum(pred_norms, 1e-8)

    true_vecs = all_emb_norm[held_out_indices]
    cosines = np.sum(preds_n * true_vecs, axis=-1)

    sims = preds_n @ all_emb_norm.T  # (500, 49152)
    top50 = np.argpartition(-sims, kth=50, axis=1)[:, :50]
    top50_scores = np.take_along_axis(sims, top50, axis=1)
    order = np.argsort(-top50_scores, axis=1)
    top50_sorted = np.take_along_axis(top50, order, axis=1)

    ranks = np.where(top50_sorted == held_out_indices[:, None])
    top1 = float(np.mean(top50_sorted[:, 0] == held_out_indices))
    top10 = float(np.mean(np.any(top50_sorted[:, :10] == held_out_indices[:, None], axis=1)))
    top50_acc = float(np.mean(np.any(top50_sorted[:, :50] == held_out_indices[:, None], axis=1)))

    return {
        "mean_cosine": round(float(np.mean(cosines)), 4),
        "median_cosine": round(float(np.median(cosines)), 4),
        "std_cosine": round(float(np.std(cosines)), 4),
        "top1_acc": round(top1, 4),
        "top10_acc": round(top10, 4),
        "top50_acc": round(top50_acc, 4),
        "per_item_cosines": cosines,
        "top50_sorted": top50_sorted,
    }


def run_benchmark(hrr_dim: int = 2048, seed: int = 0) -> dict[str, Any]:
    t_start = time.perf_counter()

    # Load real SmolLM2-135M embeddings & 49,152-token vocab
    tokens = load_gguf_vocab(SMOLLM2_GGUF)
    emb = load_safetensors_embeddings(SMOLLM2_SAFETENSORS, tensor_name="model.embed_tokens.weight")
    vocab_size, d_model = emb.shape
    assert len(tokens) == vocab_size, f"Vocab mismatch: {len(tokens)} vs {vocab_size}"

    emb_norms = np.linalg.norm(emb, axis=-1, keepdims=True)
    all_emb_norm = (emb / np.maximum(emb_norms, 1e-8)).astype(np.float32)

    # -----------------------------------------------------------------------
    # 2A: Strict Held-Out OOV / Morphological Synthesis (500 derived tokens)
    # -----------------------------------------------------------------------
    # Map lowercase space-prefixed root forms -> token id
    surface_word_to_id: dict[str, int] = {}
    for idx, tok in enumerate(tokens):
        if tok.startswith("Ġ"):
            clean = tok[1:]
            if clean.isalpha() and clean.islower():
                surface_word_to_id.setdefault(clean, idx)

    # Candidate derived tokens (must have prefix or suffix, clean lowercase alpha with Ġ,
    # and its segmented root must also exist in vocab and NOT be the token itself).
    derived_candidates: list[int] = []
    for idx, tok in enumerate(tokens):
        if not tok.startswith("Ġ"):
            continue
        clean = tok[1:]
        if not (clean.isalpha() and clean.islower() and len(clean) >= 5):
            continue
        p, r, s = segment(clean)
        if not (p or s) or not r:
            continue
        root_id = surface_word_to_id.get(r)
        if root_id is not None and root_id != idx:
            derived_candidates.append(idx)

    # Ensure concrete canonical showcase tokens are included in the 500 held-out set
    priority_examples = ["Ġunhappy", "Ġdisagree", "Ġrunning", "Ġinternational", "Ġhappiness"]
    token_to_id = {t: i for i, t in enumerate(tokens)}
    held_out_list: list[int] = []
    seen_roots_in_heldout_protection: set[int] = set()
    for ex in priority_examples:
        idx = token_to_id.get(ex)
        if idx is not None and idx in derived_candidates:
            held_out_list.append(idx)
            _, r, _ = segment(ex[1:])
            if r in surface_word_to_id:
                seen_roots_in_heldout_protection.add(surface_word_to_id[r])

    rng = np.random.default_rng(seed + 77)
    remaining = [i for i in derived_candidates if i not in set(held_out_list) and i not in seen_roots_in_heldout_protection]
    rng.shuffle(remaining)
    for idx in remaining:
        if len(held_out_list) >= 500:
            break
        # Avoid holding out a word that is itself another held-out word's root
        clean = tokens[idx][1:]
        _, r, _ = segment(clean)
        root_id = surface_word_to_id.get(r)
        if root_id is not None and root_id not in set(held_out_list):
            held_out_list.append(idx)

    held_out_indices = np.array(held_out_list, dtype=np.int64)
    held_out_set = set(held_out_list)
    held_out_tokens = [tokens[i] for i in held_out_list]

    # Strict train split: held-out tokens are completely absent from train_tokens/train_emb!
    train_mask = np.array([i not in held_out_set for i in range(vocab_size)], dtype=bool)
    train_tokens = [t for i, t in enumerate(tokens) if train_mask[i]]
    train_emb = emb[train_mask]

    # Method 1: Random unit vector baseline
    rand_preds = rng.normal(size=(len(held_out_tokens), d_model)).astype(np.float32)

    # Method 2: Legacy v0.1.1 + Ridge
    X_leg_train = _legacy_encode_tokens(train_tokens, dim=hrr_dim, seed=seed)
    X_leg_test = _legacy_encode_tokens(held_out_tokens, dim=hrr_dim, seed=seed)
    leg_mean = train_emb.mean(axis=0).astype(np.float32)
    xtx = X_leg_train.T @ X_leg_train
    xtx[np.diag_indices_from(xtx)] += np.float32(1.0)
    W_leg = np.linalg.solve(xtx, X_leg_train.T @ (train_emb - leg_mean)).astype(np.float32)
    leg_preds = X_leg_test @ W_leg + leg_mean

    # Method 3: morph-hrr v1.0 PretrainedEmbeddingBridge (Ridge zero-shot)
    bridge_ridge = PretrainedEmbeddingBridge(
        hrr_dim=hrr_dim, mode="osc", ridge_alpha=1.0, use_mlp=False, seed=seed
    )
    t_fit0 = time.perf_counter()
    bridge_ridge.fit(train_tokens, train_emb)
    ridge_fit_sec = time.perf_counter() - t_fit0
    ridge_preds = bridge_ridge.synthesize_batch(held_out_tokens)

    # Method 4: morph-hrr v1.0 PretrainedEmbeddingBridge (MLP zero-shot)
    bridge_mlp = PretrainedEmbeddingBridge(
        hrr_dim=hrr_dim, mode="osc", ridge_alpha=1.0, use_mlp=True, seed=seed
    )
    t_mlp0 = time.perf_counter()
    bridge_mlp.fit(train_tokens, train_emb, mlp_epochs=12, mlp_batch_size=1024)
    mlp_fit_sec = time.perf_counter() - t_mlp0
    mlp_preds = bridge_mlp.synthesize_batch(held_out_tokens)

    # Method 5: morph-hrr v1.0 Anchor-Boosted (synthesize_hybrid)
    hybrid_preds = np.stack(
        [bridge_ridge.synthesize_hybrid(tok) for tok in held_out_tokens], axis=0
    )

    eval_methods = {
        "random_baseline": _eval_retrieval(rand_preds, held_out_indices, all_emb_norm),
        "legacy_v011_ridge": _eval_retrieval(leg_preds, held_out_indices, all_emb_norm),
        "v1_bridge_ridge_zeroshot": _eval_retrieval(ridge_preds, held_out_indices, all_emb_norm),
        "v1_bridge_mlp_zeroshot": _eval_retrieval(mlp_preds, held_out_indices, all_emb_norm),
        "v1_anchor_boosted_hybrid": _eval_retrieval(hybrid_preds, held_out_indices, all_emb_norm),
    }

    # Concrete examples (first 5 priority examples that landed in held_out_tokens)
    examples: list[dict[str, Any]] = []
    for ex in priority_examples:
        if ex not in held_out_tokens:
            continue
        pos = held_out_tokens.index(ex)
        p, r, s = segment(ex[1:])
        ex_row: dict[str, Any] = {
            "token": ex,
            "segmentation": {"prefix": p, "root": r, "suffix": s},
        }
        for mname, mres in eval_methods.items():
            nn_ids = mres["top50_sorted"][pos][:5].tolist()
            ex_row[mname] = {
                "cosine": round(float(mres["per_item_cosines"][pos]), 4),
                "top5_neighbors": [tokens[nid] for nid in nn_ids],
                "exact_in_top10": bool(held_out_indices[pos] in mres["top50_sorted"][pos][:10]),
            }
        examples.append(ex_row)

    oov_summary = {
        name: {k: v for k, v in res.items() if k not in ("per_item_cosines", "top50_sorted")}
        for name, res in eval_methods.items()
    }

    # -----------------------------------------------------------------------
    # 2B: Real Pretrained Embedding Table Compression (49,152 x 576)
    # -----------------------------------------------------------------------
    comp_results: dict[str, Any] = {}
    full_ridge_bridge = PretrainedEmbeddingBridge(
        hrr_dim=hrr_dim, mode="osc", ridge_alpha=1.0, residual_rank=0, use_mlp=False, seed=seed
    )
    full_ridge_bridge.fit(tokens, emb)

    for label, rank, b_obj in [
        ("ridge_rank0", 0, full_ridge_bridge),
        ("ridge_int8_svd_rank32", 32, full_ridge_bridge),
    ]:
        cr = b_obj.compress_table(
            tokens, emb, keep_top_k=4096, residual_rank=rank, eval_sample_size=4096
        )
        orig_bf16_mb = cr["original_bytes_bf16"] / (1024 * 1024)
        comp_mb = cr["compressed_bytes"] / (1024 * 1024)
        comp_results[label] = {
            "keep_top_k": cr["keep_top_k"],
            "residual_rank": cr["residual_rank"],
            "original_bf16_mb": round(orig_bf16_mb, 2),
            "original_fp32_mb": round(cr["original_bytes_fp32"] / (1024 * 1024), 2),
            "compressed_mb": round(comp_mb, 2),
            "mb_saved_vs_bf16": round(orig_bf16_mb - comp_mb, 2),
            "compression_ratio_vs_bf16": round(cr["compression_ratio_vs_bf16"], 2),
            "compression_ratio_vs_fp32": round(cr["compression_ratio_vs_fp32"], 2),
            "tail_mean_cosine": round(cr["tail_mean_cosine"], 4),
            "tail_median_cosine": round(cr["tail_median_cosine"], 4),
            "tail_top1_retrieval": round(cr["tail_top1_retrieval"], 4),
            "tail_top5_retrieval": round(cr["tail_top5_retrieval"], 4),
            "tail_top10_retrieval": round(cr["tail_top10_retrieval"], 4),
        }

    # MLP compression variant
    full_mlp_bridge = PretrainedEmbeddingBridge(
        hrr_dim=hrr_dim, mode="osc", ridge_alpha=1.0, residual_rank=0, use_mlp=True, seed=seed
    )
    full_mlp_bridge.fit(tokens, emb, mlp_epochs=12, mlp_batch_size=1024)
    cr_mlp = full_mlp_bridge.compress_table(
        tokens, emb, keep_top_k=4096, residual_rank=0, eval_sample_size=4096
    )
    orig_bf16_mb = cr_mlp["original_bytes_bf16"] / (1024 * 1024)
    comp_mlp_mb = cr_mlp["compressed_bytes"] / (1024 * 1024)
    comp_results["mlp_rank0"] = {
        "keep_top_k": cr_mlp["keep_top_k"],
        "residual_rank": 0,
        "original_bf16_mb": round(orig_bf16_mb, 2),
        "original_fp32_mb": round(cr_mlp["original_bytes_fp32"] / (1024 * 1024), 2),
        "compressed_mb": round(comp_mlp_mb, 2),
        "mb_saved_vs_bf16": round(orig_bf16_mb - comp_mlp_mb, 2),
        "compression_ratio_vs_bf16": round(cr_mlp["compression_ratio_vs_bf16"], 2),
        "compression_ratio_vs_fp32": round(cr_mlp["compression_ratio_vs_fp32"], 2),
        "tail_mean_cosine": round(cr_mlp["tail_mean_cosine"], 4),
        "tail_median_cosine": round(cr_mlp["tail_median_cosine"], 4),
        "tail_top1_retrieval": round(cr_mlp["tail_top1_retrieval"], 4),
        "tail_top5_retrieval": round(cr_mlp["tail_top5_retrieval"], 4),
        "tail_top10_retrieval": round(cr_mlp["tail_top10_retrieval"], 4),
    }

    # -----------------------------------------------------------------------
    # 2C: Qwen3-0.6B Vocab Inspection (151,936 tokens)
    # -----------------------------------------------------------------------
    t_q0 = time.perf_counter()
    qwen_tokens = load_gguf_vocab(QWEN3_GGUF)
    qwen_load_sec = time.perf_counter() - t_q0

    # Measure MorphemeTokenizer (OSC, dim=2048) encoding speed across the full 151,936 vocab
    tok_osc = MorphemeTokenizer(dim=hrr_dim, mode="osc", backend="numpy", seed=seed)
    t_q1 = time.perf_counter()
    qwen_vecs_tok = tok_osc.encode_words(qwen_tokens)
    qwen_tok_encode_sec = time.perf_counter() - t_q1

    # Also measure fast vectorized PretrainedEmbeddingBridge encoder on 151,936 tokens
    t_q2 = time.perf_counter()
    qwen_vecs_fast = full_ridge_bridge.encode_vocab_tokens(qwen_tokens)
    qwen_fast_encode_sec = time.perf_counter() - t_q2

    return {
        "smollm2_shape": [int(vocab_size), int(d_model)],
        "hrr_dim": hrr_dim,
        "2A_strict_held_out_oov": {
            "n_train_tokens": len(train_tokens),
            "n_held_out_tokens": len(held_out_tokens),
            "fit_time_sec": {"ridge": round(ridge_fit_sec, 3), "mlp": round(mlp_fit_sec, 3)},
            "methods": oov_summary,
            "concrete_examples": examples,
        },
        "2B_embedding_table_compression": comp_results,
        "2C_qwen3_vocab_inspection": {
            "vocab_size": len(qwen_tokens),
            "gguf_load_sec": round(qwen_load_sec, 4),
            "morpheme_tokenizer_encode_words_sec": round(qwen_tok_encode_sec, 3),
            "morpheme_tokenizer_tok_per_sec": round(len(qwen_tokens) / max(qwen_tok_encode_sec, 1e-9), 1),
            "bridge_batch_encode_sec": round(qwen_fast_encode_sec, 3),
            "bridge_batch_tok_per_sec": round(len(qwen_tokens) / max(qwen_fast_encode_sec, 1e-9), 1),
            "encoded_shape": list(qwen_vecs_tok.shape),
            "fast_encoded_shape": list(qwen_vecs_fast.shape),
            "sample_tokens": qwen_tokens[:5] + qwen_tokens[-3:],
        },
        "total_elapsed_sec": round(time.perf_counter() - t_start, 2),
    }


def main() -> None:
    res = run_benchmark()
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
