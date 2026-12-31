"""Tests for nn.py, bridge.py, index.py, and cli.py."""
from __future__ import annotations

import contextlib
import io
import json
import struct
from pathlib import Path

import numpy as np
import pytest

from morph_hrr import (
    MorphIndex,
    PretrainedEmbeddingBridge,
    load_gguf_vocab,
    load_safetensors_embeddings,
)
from morph_hrr.backends import HAS_TORCH
from morph_hrr.cli import main as cli_main


# ---------------------------------------------------------------------------
# nn.py
# ---------------------------------------------------------------------------


def test_nn_clifford_torus_embedding():
    if not HAS_TORCH:
        pytest.skip("torch not installed")
    import torch
    from morph_hrr.nn import CliffordTorusEmbedding

    for dim, learn_signs in [(32, False), (33, True)]:
        emb = CliffordTorusEmbedding(num_embeddings=16, dim=dim, seed=0, learnable_signs=learn_signs)
        assert emb.unitary_error() < 1e-5

        opt = torch.optim.Adam(emb.parameters(), lr=5e-2)
        idx = torch.tensor([0, 3, 7, 15])
        for _ in range(3):
            out = emb(idx)
            loss = (out - 0.1).pow(2).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        assert emb.unitary_error() < 1e-5


def test_nn_morph_hrr_embedding_and_loss_and_decoder_and_lm():
    if not HAS_TORCH:
        pytest.skip("torch not installed")
    import torch
    from morph_hrr.nn import (
        HoloByteLatentLoss,
        HoloMicroDecoder,
        MorphHRREmbedding,
        MorphHRRTransformerLM,
    )

    emb_a = MorphHRREmbedding(d_model=64, hrr_dim=256, mode="osc", seed=0)
    emb_b = MorphHRREmbedding(d_model=64, hrr_dim=256, mode="osc", seed=0)
    # Parameter count is independent of any external vocabulary size
    assert emb_a.num_parameters() == emb_b.num_parameters()

    h = emb_a([["unhappy", "running"], ["happy", "walking"]])
    assert h.shape == (2, 2, 64)
    h.sum().backward()
    assert emb_a.in_proj.weight.grad is not None

    # HoloByteLatentLoss with slot_weights & mask
    loss_fn = HoloByteLatentLoss(
        alpha_mse=1.0,
        alpha_cos=0.5,
        slot_weights={"prefix": 0.5, "root": 2.0, "suffix": 0.5, "meta": 0.25},
    )
    y_hat = torch.randn(2, 3, 128, requires_grad=True)
    y_tgt = torch.randn(2, 3, 128)
    mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
    total, mse_part, cos_part = loss_fn(y_hat, y_tgt, mask=mask, return_components=True)
    total.backward()
    assert y_hat.grad is not None
    assert float(total.detach()) > 0.0 and float(mse_part) >= 0.0 and float(cos_part) >= 0.0

    # HoloMicroDecoder forward, compute_loss, generate
    dec = HoloMicroDecoder(d_model=64, max_bytes=12, n_layers=2, n_heads=4)
    z = torch.randn(2, 64, requires_grad=True)
    dec_loss = dec.compute_loss(z, ["happy", "kind"])
    dec_loss.backward()
    assert z.grad is not None
    generated = dec.generate(z.detach(), max_bytes=8)
    assert isinstance(generated, list) and len(generated) == 2

    # MorphHRRTransformerLM continuous & discrete forward/backward
    lm = MorphHRRTransformerLM(
        d_model=64,
        n_layers=2,
        n_heads=4,
        hrr_dim=256,
        max_seq_len=32,
        vocab_size=50,
        mode="osc",
        dropout=0.0,
    )
    out = lm([["unhappy", "dogs"], ["happy", "cats"]])
    assert out["hidden"].shape == (2, 2, 64)
    assert out["latent_pred"].shape == (2, 2, 256)
    assert out["logits"].shape == (2, 2, 50)

    l_lat = lm.compute_latent_loss([["unhappy", "dogs"], ["happy", "cats"]], [["happy", "run"], ["kind", "walk"]])
    l_ce = lm.compute_ce_loss([["unhappy", "dogs"], ["happy", "cats"]], torch.randint(0, 50, (2, 2)))
    (l_lat + l_ce).backward()
    assert lm.latent_head.weight.grad is not None
    assert lm.lm_head is not None and lm.lm_head.weight.grad is not None


# ---------------------------------------------------------------------------
# bridge.py
# ---------------------------------------------------------------------------


def _write_minimal_gguf(path: Path, tokens: list[str]) -> None:
    def _pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    with path.open("wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, 0, 1))  # version=3, tensor_count=0, kv_count=1
        f.write(_pack_str("tokenizer.ggml.tokens"))
        f.write(struct.pack("<I", 9))  # array
        f.write(struct.pack("<IQ", 8, len(tokens)))  # string array
        for t in tokens:
            f.write(_pack_str(t))


def _write_minimal_safetensors(path: Path, tensor_name: str, arr: np.ndarray) -> None:
    raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
    header = {
        tensor_name: {
            "dtype": "F32",
            "shape": list(arr.shape),
            "data_offsets": [0, len(raw)],
        }
    }
    h_bytes = json.dumps(header).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(h_bytes)))
        f.write(h_bytes)
        f.write(raw)


def test_bridge_loaders_synthetic_and_compression(tmp_path: Path):
    base_words = [
        "happy", "unhappy", "happiness", "happily",
        "kind", "unkind", "kindness", "kindly",
        "run", "running", "runner", "runs",
        "walk", "walking", "walked", "walks",
        "make", "making", "maker", "makes",
        "city", "cities", "stop", "stopped",
        "try", "tried", "call", "calling",
    ]
    tokens = base_words + [f"w{i}_{base_words[i % len(base_words)]}" for i in range(60)]
    rng = np.random.default_rng(123)
    d_model = 32
    emb = rng.normal(size=(len(tokens), d_model)).astype(np.float32)
    # Inject linear morphological structure for anchor & OOV synthesis
    un_delta = rng.normal(size=(d_model,)).astype(np.float32)
    ness_delta = rng.normal(size=(d_model,)).astype(np.float32)
    emb[1] = emb[0] + un_delta
    emb[2] = emb[0] + ness_delta
    emb[5] = emb[4] + un_delta
    emb[6] = emb[4] + ness_delta

    gguf_path = tmp_path / "vocab.gguf"
    st_path = tmp_path / "model.safetensors"
    _write_minimal_gguf(gguf_path, tokens)
    _write_minimal_safetensors(st_path, "model.embed_tokens.weight", emb)

    assert load_gguf_vocab(gguf_path) == tokens
    loaded_emb = load_safetensors_embeddings(st_path)
    assert np.allclose(loaded_emb, emb)

    bridge = PretrainedEmbeddingBridge(hrr_dim=256, mode="osc", ridge_alpha=1.0, residual_rank=4, seed=0)
    bridge.fit(tokens, loaded_emb)

    oov = bridge.synthesize("unhappiness")
    hyb = bridge.synthesize_hybrid("unkindness")
    assert oov.shape == (d_model,) and np.all(np.isfinite(oov))
    assert hyb.shape == (d_model,) and np.all(np.isfinite(hyb))

    # Anchor hybrid should align strongly with kind + un_delta + ness_delta
    expected_unkindness = emb[4] + un_delta + ness_delta
    cos_hyb = float(
        np.dot(hyb, expected_unkindness) / (np.linalg.norm(hyb) * np.linalg.norm(expected_unkindness))
    )
    assert cos_hyb > 0.85

    report = bridge.compress_table(tokens, loaded_emb, keep_top_k=16, residual_rank=4, eval_sample_size=32)
    table = report["table"]
    assert table.vocab_size == len(tokens)
    assert table.lookup(0).shape == (d_model,)
    assert table.lookup(20).shape == (d_model,)
    assert table.lookup("brand_new_oov").shape == (d_model,)
    assert table.reconstruct_tail().shape == (len(tokens) - 16, d_model)


def test_bridge_conditional_local_smollm2():
    gguf_path = Path("/home/dell/data/models/SmolLM2-360M-Instruct-Q8_0.gguf")
    st_path = Path("/home/dell/data/models/bf16/SmolLM2-135M.safetensors")
    if not (gguf_path.exists() and st_path.exists()):
        pytest.skip("Local SmolLM2 model files not present")

    vocab = load_gguf_vocab(gguf_path)
    emb = load_safetensors_embeddings(st_path)
    assert len(vocab) == emb.shape[0] == 49152

    # Fast slice check on first 2048 tokens (< 0.5s)
    sub_toks = vocab[:2048]
    sub_emb = emb[:2048]
    bridge = PretrainedEmbeddingBridge(hrr_dim=256, mode="osc", seed=0)
    bridge.fit(sub_toks, sub_emb)
    v = bridge.synthesize_hybrid("unhappiness")
    assert v.shape == (emb.shape[1],) and np.all(np.isfinite(v))


# ---------------------------------------------------------------------------
# index.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("quantize_bits", [None, 4])
def test_morph_index_search_and_persistence(quantize_bits: int | None, tmp_path: Path):
    words = [
        "happy",
        "unhappy",
        "happiness",
        "happily",
        "running",
        "runner",
        "runs",
        "walking",
        "walked",
        "kind",
        "unkind",
        "replay",
        "play",
    ]
    metas = [{"id": i} for i in range(len(words))]
    idx = MorphIndex(dim=1024, mode="osc", quantize_bits=quantize_bits, seed=0)
    idx.add(words, metadata=metas)
    assert len(idx) == len(words)

    if quantize_bits == 4:
        assert idx.memory_bytes == len(words) * (1024 // 2)
    else:
        assert idx.memory_bytes == len(words) * 1024 * 4

    # Typo-tolerant search
    typo_hits = idx.search("runnnning", top_k=3)
    assert typo_hits[0].text == "running"

    # Root subspace search
    root_hits = idx.search_by_root("unhappy", top_k=4)
    root_texts = {r.text for r in root_hits}
    assert {"happy", "unhappy", "happiness", "happily"}.issubset(root_texts)

    # Affix subspace search
    affix_hits = idx.search_by_affix(prefix="un", top_k=2)
    assert {r.text for r in affix_hits} == {"unhappy", "unkind"}

    # Analogy / algebraic surgery search
    analogy_hits = idx.search_analogy("happy", set_prefix="un", top_k=3)
    assert any(r.text == "unhappy" for r in analogy_hits[:2])

    # Save / load .npz round-trip
    save_path = idx.save(tmp_path / "morph_idx")
    assert save_path.exists()
    loaded = MorphIndex.load(tmp_path / "morph_idx")
    assert len(loaded) == len(idx)
    assert loaded.search("runnnning", top_k=1)[0].text == "running"


# ---------------------------------------------------------------------------
# cli.py
# ---------------------------------------------------------------------------


def test_cli_all_four_subcommands():
    def _run_cli(argv: list[str]) -> tuple[int, str]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(argv)
        return rc, buf.getvalue()

    rc, out = _run_cli(["segment", "running", "HTTPSConnection"])
    assert rc == 0
    assert "root='run'" in out and "HTTPSConnection" in out

    rc, out = _run_cli(["similarity", "unhappy", "happy", "--mode", "osc", "--dim", "512"])
    assert rc == 0
    assert "full" in out and "root" in out

    rc, out = _run_cli(["roundtrip", "Hello, world! 🚀", "--dim", "1024", "--dtype", "float16"])
    assert rc == 0
    assert "exact_match : True" in out

    rc, out = _run_cli(["surgery", "unhappy", "--set-prefix", "re", "--dim", "1024"])
    assert rc == 0
    assert "'rehappy'" in out
