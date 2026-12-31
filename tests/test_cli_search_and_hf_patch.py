"""Tests for CLI codebase search (index/find) and HuggingFace drop-in OOV/norm patcher."""
from __future__ import annotations

import contextlib
import io
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from morph_hrr import MorphIndex, PretrainedEmbeddingBridge
from morph_hrr.backends import HAS_TORCH
from morph_hrr.cli import main as cli_main


def _run_cli(argv: list[str]) -> tuple[int, str]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = cli_main(argv)
    return rc, buf.getvalue()


# ---------------------------------------------------------------------------
# 1. CLI `index` and `find`
# ---------------------------------------------------------------------------


def test_cli_index_and_find_on_mini_codebase(tmp_path: Path):
    repo = tmp_path / "mini_repo"
    repo.mkdir()

    (repo / "codec.py").write_text(
        '''"""Quantized codec utilities."""

class QFHRRCodec:
    def __init__(self, quantize_bits: int = 4):
        self.quantize_bits = quantize_bits

    def quantize_tensor(self, arr):
        return arr

def serialize_payload(obj):
    if obj is None:
        raise ValueError("unserializable payload")
    return b"ok"
''',
        encoding="utf-8",
    )

    (repo / "fast.rs").write_text(
        """pub unsafe extern "C" fn mhrr_fwht_f32(data: *mut f32, rows: usize, dim: usize) {}
pub struct QuantizedIndex {
    pub quantizer_scale: f32,
}
""",
        encoding="utf-8",
    )

    (repo / "Proofs.lean").write_text(
        """theorem osc_zero_crosstalk (k : Nat) : True := by trivial
""",
        encoding="utf-8",
    )

    (repo / "README.md").write_text(
        """# Mini Codebase Guide

Supports `unhappy`, `happy`, `rehappy`, `unfair`, `fair`, and `unserializable` objects.
""",
        encoding="utf-8",
    )

    # Ignored directories and binary file
    for skipped_dir in (".git", "node_modules", "__pycache__", "target", ".venv", "dist", "build"):
        d = repo / skipped_dir
        d.mkdir()
        (d / "ignored.py").write_text("def secret_ignored_symbol(): pass\n", encoding="utf-8")

    (repo / "weights.bin").write_bytes(b"\x00\x01\x02\x03binary_ignored_symbol\x00")

    idx_out = tmp_path / "mini.npz"
    rc, out = _run_cli(
        ["index", str(repo), "--out", str(idx_out), "--bits", "4", "--dim", "1024", "--max-files", "100"]
    )
    assert rc == 0
    assert idx_out.exists()
    assert "files_scanned : 4" in out
    assert "Indexed " in out

    # Verify ignored symbols/binary files were excluded and metadata is structured
    loaded = MorphIndex.load(idx_out)
    assert "secret_ignored_symbol" not in loaded.items
    assert "binary_ignored_symbol" not in loaded.items
    sym_meta = next(m for it, m in zip(loaded.items, loaded.metadata) if it == "mhrr_fwht_f32")
    assert sym_meta["file"] == "fast.rs"
    assert sym_meta["line"] == 1
    assert sym_meta["kind"] == "symbol"
    assert "mhrr_fwht_f32" in sym_meta["snippet"]

    # Standard search & typo-tolerant search
    rc, out_std = _run_cli(["find", "unserializable", "--index", str(idx_out), "--top-k", "5"])
    assert rc == 0 and "unserializable" in out_std

    rc, out_typo = _run_cli(["find", "unserialzble", "--index", str(idx_out), "--top-k", "5"])
    assert rc == 0
    assert "unserializable" in out_typo or "serialize_payload" in out_typo

    # Root subspace search
    rc, out_root = _run_cli(["find", "quantiz", "--index", str(idx_out), "--by-root", "--top-k", "6"])
    assert rc == 0
    assert "quantize_bits" in out_root or "quantize_tensor" in out_root or "QuantizedIndex" in out_root

    # Affix subspace search
    rc, out_affix = _run_cli(["find", "--prefix", "un", "--index", str(idx_out), "--top-k", "5"])
    assert rc == 0
    assert ("unhappy" in out_affix) or ("unfair" in out_affix) or ("unserializable" in out_affix)

    # Analogy search
    rc, out_analogy = _run_cli(
        ["find", "happy", "--analogy-prefix", "un", "--index", str(idx_out), "--top-k", "5"]
    )
    assert rc == 0
    assert "unhappy" in out_analogy

    # Existing subcommands still work
    rc_seg, out_seg = _run_cli(["segment", "running"])
    assert rc_seg == 0 and "root='run'" in out_seg


# ---------------------------------------------------------------------------
# 2. hf_patch: norm_match_embeddings, MorphHRRHFEmbeddingWrapper, patch_hf_model_oov
# ---------------------------------------------------------------------------


def test_norm_match_embeddings_numpy_and_torch():
    if not HAS_TORCH:
        pytest.skip("torch not installed")
    import torch
    from morph_hrr.hf_patch import norm_match_embeddings

    rng = np.random.default_rng(7)
    raw_np = rng.normal(size=(12, 32)).astype(np.float32) * 0.25
    target_norms = np.linspace(0.8, 2.4, 12, dtype=np.float32)

    matched_np = norm_match_embeddings(raw_np, target_norms)
    assert isinstance(matched_np, np.ndarray)
    assert np.allclose(np.linalg.norm(matched_np, axis=-1), target_norms, atol=1e-5)

    # Preserves cosine direction
    cos_np = np.sum(raw_np * matched_np, axis=-1) / (
        np.linalg.norm(raw_np, axis=-1) * np.linalg.norm(matched_np, axis=-1)
    )
    assert np.all(cos_np > 0.9999)

    # PyTorch Tensor (scalar + 1D exact + reference sample)
    raw_t = torch.from_numpy(raw_np)
    matched_t = norm_match_embeddings(raw_t, torch.from_numpy(target_norms))
    assert isinstance(matched_t, torch.Tensor)
    assert torch.allclose(matched_t.norm(dim=-1), torch.from_numpy(target_norms), atol=1e-5)

    matched_scalar = norm_match_embeddings(raw_t, 1.75)
    assert torch.allclose(matched_scalar.norm(dim=-1), torch.full((12,), 1.75), atol=1e-5)


def test_hf_embedding_wrapper_and_tied_llama_kl_reduction():
    if not HAS_TORCH:
        pytest.skip("torch not installed")
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from morph_hrr.hf_patch import MorphHRRHFEmbeddingWrapper

    torch.manual_seed(0)
    rng = np.random.default_rng(11)
    vocab_size, d_model, keep_top_k = 512, 48, 64

    base = ["happy", "kind", "run", "walk", "play", "call", "make", "stop"]
    tokens = [f"Ġ{w}" for w in base] + [f"Ġun{w}" for w in base] + [
        f"Ġ{base[i % len(base)]}ing" for i in range(vocab_size - 16)
    ]
    # Make unique token strings so token_to_id has all entries
    tokens = [f"{t}_{i}" if i >= 16 else t for i, t in enumerate(tokens)]

    emb = rng.normal(size=(vocab_size, d_model)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=-1, keepdims=True)
    # Strong per-frequency norm profile: head ~1.0, tail ~2.4
    freq_norms = np.linspace(1.0, 2.4, vocab_size, dtype=np.float32)[:, None]
    emb = emb * freq_norms

    bridge = PretrainedEmbeddingBridge(hrr_dim=128, mode="osc", ridge_alpha=8.0, seed=0)
    bridge.fit(tokens, emb)

    class _TiedLlamaBlock(nn.Module):
        def __init__(self, weight_np: np.ndarray):
            super().__init__()
            self.embed_tokens = nn.Embedding.from_pretrained(torch.from_numpy(weight_np), freeze=True)
            self.rms = nn.RMSNorm(d_model)
            self.proj = nn.Linear(d_model, d_model, bias=False)

        def forward(self, input_ids: torch.Tensor, embed_layer=None, lm_head_w=None) -> torch.Tensor:
            h = self.embed_tokens(input_ids) if embed_layer is None else embed_layer(input_ids)
            h = self.rms(h + self.proj(h))
            head_w = self.embed_tokens.weight if lm_head_w is None else lm_head_w
            return F.linear(h, head_w)

    model = _TiedLlamaBlock(emb)
    w_unnorm = MorphHRRHFEmbeddingWrapper(
        model.embed_tokens, bridge, keep_top_k=keep_top_k, tokens=tokens, norm_match=False
    )
    w_norm = MorphHRRHFEmbeddingWrapper(
        model.embed_tokens, bridge, keep_top_k=keep_top_k, tokens=tokens, norm_match=True
    )

    assert w_norm.get_weight_matrix().shape == (vocab_size, d_model)
    assert w_norm.weight.shape == (vocab_size, d_model)
    assert w_norm.compressed_bytes() < vocab_size * d_model * 4

    # Verify wrapping CompressedEmbeddingTable directly also works
    comp_report = bridge.compress_table(tokens, emb, keep_top_k=keep_top_k, eval_sample_size=32)
    w_from_table = MorphHRRHFEmbeddingWrapper(
        comp_report["table"],
        ref_norms=torch.from_numpy(np.linalg.norm(emb, axis=-1)),
        norm_match=True,
    )
    assert w_from_table(torch.tensor([[0, 50, 100]])).shape == (1, 3, d_model)

    ids = torch.randint(0, vocab_size, (4, 12))
    with torch.no_grad():
        ref_logits = model(ids)
        unnorm_logits = model(ids, embed_layer=w_unnorm, lm_head_w=w_unnorm.get_weight_matrix())
        norm_logits = model(ids, embed_layer=w_norm, lm_head_w=w_norm.get_weight_matrix())
        kl_unnorm = float(
            F.kl_div(
                F.log_softmax(unnorm_logits, dim=-1),
                F.log_softmax(ref_logits, dim=-1),
                log_target=True,
                reduction="batchmean",
            ).item()
        )
        kl_norm = float(
            F.kl_div(
                F.log_softmax(norm_logits, dim=-1),
                F.log_softmax(ref_logits, dim=-1),
                log_target=True,
                reduction="batchmean",
            ).item()
        )
    # Norm-matching drastically reduces tied lm_head KL divergence
    assert kl_norm < kl_unnorm * 0.35


def test_patch_hf_model_oov_healing_and_unpatch():
    if not HAS_TORCH:
        pytest.skip("torch not installed")
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from morph_hrr.hf_patch import patch_hf_model_oov

    torch.manual_seed(0)
    rng = np.random.default_rng(99)

    vocab = [
        "<unk>", "<s>", "</s>",
        "Ġthe", "Ġis", "Ġrunning", "Ġhappy", "Ġquantize", "Ġcustom", "Ġvar",
        "Ġun", "quant", "iz", "ability", "run", "nn", "ning", "my", "_",
    ]
    d_model = 32
    emb = rng.normal(size=(len(vocab), d_model)).astype(np.float32)
    emb = emb / np.linalg.norm(emb, axis=-1, keepdims=True) * 1.5  # fixed L2 norm = 1.5

    class _MockTokenizer:
        def __init__(self, toks: list[str]):
            self._toks = toks
            self._to_id = {t: i for i, t in enumerate(toks)}
            self.bos_token_id = 1
            self.eos_token_id = 2
            self.all_special_tokens = ["<unk>", "<s>", "</s>"]
            self.is_fast = False

        def get_vocab(self) -> dict[str, int]:
            return dict(self._to_id)

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            # Map known whole words to 1 token; shatter OOV/typo/compound words into >= 2 pieces
            key = ("Ġ" + text[1:]) if text.startswith(" ") else text
            if key in self._to_id:
                return [self._to_id[key]]
            low = text.lstrip(" ").lower()
            if "quantiz" in low:
                return [self._to_id["Ġun"], self._to_id["quant"], self._to_id["iz"], self._to_id["ability"]]
            if "runn" in low:
                return [self._to_id["run"], self._to_id["nn"], self._to_id["ning"]]
            if "_" in low:
                return [self._to_id["my"], self._to_id["_"], self._to_id["Ġvar"]]
            # Fallback: split per-chunk into multiple tokens
            return [self._to_id["<unk>"], self._to_id["<unk>"]]

        def decode(self, ids, skip_special_tokens: bool = True) -> str:
            out = []
            for i in ids:
                tok = self._toks[int(i)]
                if skip_special_tokens and tok in self.all_special_tokens:
                    continue
                out.append(tok.replace("Ġ", " "))
            return "".join(out)

    class _MockHFModel(nn.Module):
        def __init__(self, w_np: np.ndarray):
            super().__init__()
            self.config = SimpleNamespace(vocab_size=len(w_np), hidden_size=d_model)
            self.embed_tokens = nn.Embedding.from_pretrained(torch.from_numpy(w_np), freeze=True)
            self.proj = nn.Linear(d_model, d_model, bias=False)

        def get_input_embeddings(self) -> nn.Embedding:
            return self.embed_tokens

        def forward(self, input_ids=None, inputs_embeds=None, attention_mask=None):
            x = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
            logits = F.linear(self.proj(x), self.embed_tokens.weight)
            return SimpleNamespace(logits=logits)

        def generate(self, inputs_embeds=None, attention_mask=None, max_new_tokens=4, **kwargs):
            cur = inputs_embeds
            gen = []
            for _ in range(max_new_tokens):
                logits = self.forward(inputs_embeds=cur).logits
                nxt = int(logits[0, -1].argmax().item())
                gen.append(nxt)
                cur = torch.cat((cur, self.embed_tokens.weight[nxt].view(1, 1, -1)), dim=1)
            return torch.tensor([gen], dtype=torch.long)

    tok = _MockTokenizer(vocab)
    model = _MockHFModel(emb)
    orig_forward = model.forward
    orig_generate = model.generate

    bridge = PretrainedEmbeddingBridge(hrr_dim=256, mode="osc", seed=0)
    bridge.fit(vocab, emb)

    handle = patch_hf_model_oov(model, tok, bridge, min_shatter_tokens=2, alpha=1.0)
    assert handle.is_patched

    prompt = "the unquantizability is runnnning my_custom_var"
    healed_embeds, info = handle.encode_healed_embeds(prompt, return_info=True)
    assert healed_embeds.ndim == 3 and healed_embeds.shape[2] == d_model
    assert info["tokens_saved"] >= 5  # 3 shattered multi-token spans collapsed to 1 vector each
    assert len(info["healed_spans"]) == 3

    # Verify norm-matching calibration on injected vectors matches embed_tokens RMS norm
    injected_positions = [1, 3, 4]  # "the" (0), " unquantizability" (1), " is" (2), " runnnning" (3), " my_custom_var" (4)
    for pos in injected_positions:
        vec_rms = float(healed_embeds[0, pos].pow(2).mean().sqrt().item())
        assert abs(vec_rms - handle.target_rms) < 1e-4

    # Verify typo "runnnning" recovered to "running"
    typo_span = next(s for s in info["healed_spans"] if "runnnning" in s["span"])
    assert typo_span["matched_word"] == "running"

    # Generate using healed embeds
    gen_text, gen_ids = handle.generate_healed(prompt, max_new_tokens=3, return_tokens=True)
    assert isinstance(gen_text, str) and len(gen_ids) == 3

    # Unpatch cleanly restores original methods
    handle.unpatch()
    assert not handle.is_patched
    assert model.forward == orig_forward
    assert model.generate == orig_generate
