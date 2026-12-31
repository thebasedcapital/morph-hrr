"""Regression and verification suite for morph-hrr v1.1 modules:
- Rust SIMD native acceleration parity (_native)
- KroneckerCodebook O(N log N) clean-up & NoiseInjectedResonator
- HDRAMMemory & HolographicKVCache
- EntropySegmenter & MultilingualSegmenter
- CliffordSemanticAtlas
- Generalized OSCSchema & SchemaEncoder
- Optional Lean 4 proof verification (when lean binary is present)
- Optional llm_eval GGUFBpeTokenizer & LiveOOVInjector checks
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np

import morph_hrr
from morph_hrr import (
    CODE_AST_SCHEMA,
    HAS_NATIVE,
    MOLECULE_SCHEMA,
    SPEECH_SCHEMA,
    CliffordSemanticAtlas,
    EntropySegmenter,
    HDRAMMemory,
    HolographicKVCache,
    KroneckerCodebook,
    MorphemeTokenizer,
    MorphIndex,
    MultilingualSegmenter,
    NoiseInjectedResonator,
    OSCEngine,
    OSCSchema,
    QFHRRCodec,
    SchemaEncoder,
    SlotSpec,
    bind,
    capacity_budget,
    cosine_similarity,
    scrambled_hrr_ops,
    unbind,
)


def test_native_simd_parity_and_integration():
    if not HAS_NATIVE:
        return
    from morph_hrr._native import (
        native_fwht,
        native_int4_affine_batch_sim,
        native_mix,
        native_unmix,
    )

    rng = np.random.default_rng(7)
    x = rng.normal(size=(16, 2048)).astype(np.float32)
    y = native_fwht(native_fwht(x))
    assert float(np.max(np.abs(y - x))) < 1e-4

    eng = OSCEngine(dim=2048, seed=0, backend="numpy")
    m = native_mix(x, eng._s1_np, eng._s2_np)
    u = native_unmix(m, eng._s1_np, eng._s2_np)
    assert float(np.max(np.abs(u - x))) < 1e-4

    # 4-bit MorphIndex uses native SIMD kernel cleanly
    idx = MorphIndex(dim=2048, quantize_bits=4)
    idx.add_many(["serialize", "unserializable", "deserialization", "unhappy", "rehappy"])
    hits = idx.search_by_root("serialize", top_k=3)
    assert {h.text for h in hits} == {"serialize", "unserializable", "deserialization"}

    # qFHRR similarity_packed
    codec = QFHRRCodec(dim=2048, bits=4, seed=1)
    q = codec.from_float_vector(x[0])
    db_phases = np.stack([codec.from_float_vector(r) for r in x], axis=0)
    packed = np.frombuffer(codec.pack(db_phases), dtype=np.uint8).reshape(len(x), -1)
    sims = codec.similarity_packed(q, packed)
    assert sims.shape == (len(x),)
    assert float(sims[0]) > 0.999

    # Direct native_int4_affine_batch_sim sanity
    q_u = x[0] / np.linalg.norm(x[0])
    out = native_int4_affine_batch_sim(q_u, packed, dim=2048)
    assert out.shape == (len(x),)


def test_kronecker_codebook_and_resonator():
    cb = KroneckerCodebook(dim=2048, seed=42)
    assert cb.parameter_count == 11
    target = cb.vector(777)
    rng = np.random.default_rng(1)
    noise = rng.normal(size=(2048,)).astype(np.float32)
    noise /= np.linalg.norm(noise)
    noisy = target + 0.25 * noise
    idxs, scores = cb.cleanup(noisy, top_k=3)
    assert int(idxs[0]) == 777
    assert float(scores[0]) > 0.90

    # 3-factor resonator recovery with KroneckerCodebook + scrambled HRR
    ops_bind, ops_unbind = scrambled_hrr_ops(dim=1024, seed=9)
    cbs = [KroneckerCodebook(dim=1024, seed=100 + i, num_symbols=64) for i in range(3)]
    truth = (5, 19, 41)
    z = ops_bind(ops_bind(cbs[0].vector(truth[0]), cbs[1].vector(truth[1])), cbs[2].vector(truth[2]))
    res = NoiseInjectedResonator(
        cbs,
        bind_fn=ops_bind,
        unbind_fn=ops_unbind,
        max_iters=40,
        noise_std=0.06,
        phase_equivariant=True,
        seed=3,
    )
    out = res.factorize(z)
    assert tuple(out) == truth


def test_hdram_and_holographic_kv_cache():
    budget = capacity_budget(dim=2048, target_snr=4.0, vocab_size=256)
    assert budget["max_items_per_bank"] >= 100
    assert budget["predicted_accuracy"] > 0.80

    mem = HDRAMMemory(dim=2048, num_banks=8, mode="hrr", seed=0)
    rng = np.random.default_rng(11)
    keys = rng.normal(size=(64, 2048)).astype(np.float32)
    vals = rng.normal(size=(64, 2048)).astype(np.float32)
    vals /= np.linalg.norm(vals, axis=-1, keepdims=True)
    mem.write_batch(keys, vals)
    recs = mem.read_batch(keys)
    mean_cos = float(np.mean([float(cosine_similarity(r, v)) for r, v in zip(recs, vals)]))
    assert mean_cos > 0.30, f"HDRAM mean cosine too low: {mean_cos}"

    kv = HolographicKVCache(d_key=64, d_value=64, hrr_dim=2048, window_size=32, num_banks=8, seed=0)
    k_seq = rng.normal(size=(512, 64)).astype(np.float32)
    k_seq /= np.linalg.norm(k_seq, axis=-1, keepdims=True)
    v_seq = rng.normal(size=(512, 64)).astype(np.float32)
    v_seq /= np.linalg.norm(v_seq, axis=-1, keepdims=True)
    for k, v in zip(k_seq, v_seq):
        kv.write(k, v)
    # Exact window recall (recent) + evicted holographic recall (early)
    assert float(cosine_similarity(kv.retrieve(k_seq[-1]), v_seq[-1])) > 0.99
    evict_cos = float(np.mean([float(cosine_similarity(kv.retrieve(k_seq[i]), v_seq[i])) for i in range(0, 100, 5)]))
    assert evict_cos > 0.35, f"Evicted KV cosine too low: {evict_cos}"
    assert kv.compression_ratio() > 2.5


def test_multilingual_and_entropy_segmenter():
    corpus = [
        "evlerimizden kitaplarimizda gozlukculuk evler kitaplar gozluk",
        "desconocido imposibilidad reconstruccion rapidamente conocer posible construir rapido",
        "freundlichkeit wiederherstellung unabhaengigkeit freund stellen haeng",
    ] * 10
    ent = EntropySegmenter().fit(corpus)
    tok_ent = MorphemeTokenizer(dim=2048, segmenter=ent)
    sample = "evlerimizden desconocido freundlichkeit!"
    assert tok_ent.decode(tok_ent.encode(sample)) == sample

    multi = MultilingualSegmenter()
    tok_m = MorphemeTokenizer(dim=2048, segmenter=multi)
    text = "evlerimizden kitaplarimizda freundlichkeit desconocido kirjastoissamme!"
    assert tok_m.decode(tok_m.encode(text)) == text
    # Cross-inflection clustering in Turkish & German
    assert float(cosine_similarity(tok_m.word_vector("ev"), tok_m.word_vector("evlerimizden"))) > 0.70
    assert float(cosine_similarity(tok_m.word_vector("freund"), tok_m.word_vector("freundlichkeit"))) > 0.70


def test_clifford_semantic_atlas():
    atlas = CliffordSemanticAtlas(dim=512, seed=0)
    metrics = atlas.fit(steps=120)
    assert metrics["unitary_error"] < 1e-4
    assert atlas.similarity("un", "non") > 0.65
    assert atlas.similarity("micro", "mini") > 0.65
    assert atlas.similarity("micro", "macro") < 0.05
    # Exact unitary bind/unbind preservation
    v_un = atlas.encode_morpheme("un")
    v_bio = atlas.encode_morpheme("bio")
    assert v_un is not None and v_bio is not None
    rec = unbind(bind(v_un, v_bio), v_un)
    assert float(cosine_similarity(rec, v_bio)) > 0.999


def test_osc_schema_presets_and_custom():
    # CODE_AST_SCHEMA
    enc_code = SchemaEncoder(CODE_AST_SCHEMA)
    rec_code = {"identifier": "serialize", "verb_prefix": "un", "type_hint": "bytes", "scope": "public"}
    v = enc_code.encode(rec_code)
    dec = enc_code.decode(v)
    assert dec == rec_code
    v2 = enc_code.swap(v, verb_prefix="re")
    assert enc_code.decode(v2)["verb_prefix"] == "re"
    assert float(cosine_similarity(enc_code.unbind(v, "identifier"), enc_code.unbind(v2, "identifier"))) > 0.999

    # MOLECULE_SCHEMA (bytes + categorical + continuous scalar)
    enc_mol = SchemaEncoder(MOLECULE_SCHEMA)
    rec_mol = {"scaffold": "benzene", "functional_group": "hydroxyl", "stereochem": "R", "charge": 1.25}
    vm = enc_mol.encode(rec_mol)
    dm = enc_mol.decode(vm)
    assert dm["scaffold"] == "benzene"
    assert dm["functional_group"] == "hydroxyl"
    assert dm["stereochem"] == "R"
    assert abs(float(dm["charge"]) - 1.25) < 1e-3

    # SPEECH_SCHEMA
    enc_sp = SchemaEncoder(SPEECH_SCHEMA)
    rec_sp = {"phoneme": "sh", "prosody": "rising", "duration": 0.42, "speaker": "spk_01"}
    vs = enc_sp.encode(rec_sp)
    ds = enc_sp.decode(vs)
    assert ds["phoneme"] == "sh" and ds["speaker"] == "spk_01"
    assert abs(float(ds["duration"]) - 0.42) < 1e-3

    # Custom schema
    custom = OSCSchema(
        [SlotSpec("a", 1.0, "bytes"), SlotSpec("b", 1.0, "bytes")],
        dim=1024,
        seed=5,
    )
    enc_c = SchemaEncoder(custom)
    vc = enc_c.encode({"a": "hello", "b": "world"})
    assert enc_c.decode(vc) == {"a": "hello", "b": "world"}


def test_lean4_proofs_if_available():
    lean_bin = Path("/home/dell/.elan/bin/lean")
    if not lean_bin.is_file():
        found = shutil.which("lean")
        if not found:
            return
        lean_bin = Path(found)
    proof_file = Path(__file__).resolve().parents[1] / "lean" / "MorphHRRProofs.lean"
    assert proof_file.is_file()
    proc = subprocess.run([str(lean_bin), str(proof_file)], capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stderr}\n{proc.stdout}"


def test_llm_eval_lazy_imports():
    assert hasattr(morph_hrr, "GGUFBpeTokenizer")
    assert hasattr(morph_hrr, "SmolLM2Model")
    assert hasattr(morph_hrr, "MorphHRRCompressedEmbedLayer")
    assert hasattr(morph_hrr, "LiveOOVInjector")
