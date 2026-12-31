"""Tests for OSCEngine, GHRR (SU(2) quaternion binding), and qFHRR (4-bit quantized FHRR)."""
from __future__ import annotations

import numpy as np
import pytest

from morph_hrr import (
    MorphemeTokenizer,
    OSCEngine,
    QFHRRCodec,
    cosine_similarity,
    ghrr_bind,
    ghrr_encode_bytes,
    ghrr_make_codebook,
    ghrr_make_unitary,
    ghrr_unbind,
    make_unitary,
    unbind,
)
from morph_hrr.backends import HAS_TORCH, from_numpy, to_numpy

BACKENDS = ["numpy"] + (["torch"] if HAS_TORCH else [])

TRICKY_STRINGS: list[str] = [
    "",
    " ",
    "  ",
    "   ",
    "\t",
    "\n",
    "\r\n",
    "   \t\n  ",
    "\n\n\n",
    "a",
    "I",
    "A",
    "a ",
    " a",
    " a ",
    "word\n",
    "\nword",
    "trailing space ",
    " leading space",
    "  two  spaces  ",
    "hello world",
    "hello   world\n\tfoo!",
    "a\tb\tc\nd\te",
    "running",
    "happiness",
    "making",
    "cities",
    "stopped",
    "tried",
    "calling",
    "passed",
    "walking",
    "unhappy",
    "unhappiness",
    "RunNing",
    "HAPPINESS",
    "UPPER",
    "Title",
    "mIxEdCaSe",
    "antidisestablishmentarianism",
    "unremarkable",
    "carelessness",
    "international",
    "understanding",
    "underground",
    "intravenous",
    "preorder",
    "disconnected",
    "supercalifragilisticexpialidocious",
    "HTTPSConnection",
    "unserializable_data",
    "camelCaseVar",
    "PascalCaseClass",
    "snake_case_name",
    "kebab-case-name",
    "SCREAMING_SNAKE_CASE",
    "parseJSON2XML",
    "Re-Entry",
    "sub_optimal-v2",
    "test_123_abc",
    "0xDEADBEEF",
    "x_y_z",
    "foo--bar__baz",
    "https://example.com/api/v1/users?id=42&q=hello%20world#frag",
    '{"key": [1, 2.5, true, null, "val"]}',
    'def foo(x: int = 0) -> str:\n    return f"{x}"\n',
    ".,!?;:'\"()[]{}<>/\\|@#$%^&*-_+=~`",
    "123",
    "3.14159",
    "-42",
    "1,000,000",
    "127.0.0.1:8080",
    "user@example.com",
    "C:\\Users\\test",
    "foo(bar, baz)",
    "[a, b, c]",
    "a -> b => c",
    "x != y && z || w",
    "a+b=c*d/e",
    "pi≈3.14",
    "αβγδ",
    "—–…“”‘’",
    "你好世界",
    "日本語テスト",
    "한국어 테스트",
    "مرحبا بالعالم",
    "İstanbul şğüöçİ",
    "🚀🔥✨🧠💡",
    "hello 🌍! café naïve résumé",
    "café",
    "naïve",
    "résumé",
    "aa",
    "aaa",
    "zzzzzzzzzz",
    "nonexistent_oov_token_xyz123",
    "   mixed   whitespace \t and\nnewlines   ",
    "1234567",
    "12345678",
    "123456789",
    "abcdefghijklmnop",
    "abcdefghijklmnopq",
    "abcdefghijklmnopqrst",
    "abcdefghijklmnopqrstu",
    "         ",  # 9 spaces (exceeds dim=512 meta budget -> chunked)
    "    \t\r\n    long_trailing_ws   ",
]
assert len(TRICKY_STRINGS) >= 100


@pytest.mark.parametrize("backend", BACKENDS)
def test_osc_mix_unmix_isometry(backend: str):
    osc = OSCEngine(dim=1024, seed=0, backend=backend)
    rng = np.random.default_rng(1)
    a = from_numpy(rng.normal(size=(4, 1024)).astype(np.float32), backend, dtype="float32")
    b = from_numpy(rng.normal(size=(4, 1024)).astype(np.float32), backend, dtype="float32")

    ma = osc.mix(a)
    mb = osc.mix(b)
    uma = osc.unmix(ma)

    assert np.allclose(to_numpy(uma), to_numpy(a), atol=1e-4)
    dot_orig = np.sum(to_numpy(a) * to_numpy(b), axis=-1)
    dot_mixed = np.sum(to_numpy(ma) * to_numpy(mb), axis=-1)
    assert np.allclose(dot_orig, dot_mixed, atol=1e-4)


@pytest.mark.parametrize("backend", BACKENDS)
def test_osc_roles_orthogonal_and_exact_unbind(backend: str):
    osc = OSCEngine(dim=2048, seed=0, backend=backend)
    roles = [osc.prefix_role, osc.root_role, osc.suffix_role, osc.meta_role]
    for i in range(len(roles)):
        for j in range(i + 1, len(roles)):
            cos = abs(float(to_numpy(cosine_similarity(roles[i], roles[j]))))
            assert cos < 1e-6, f"OSCRole {roles[i].name} vs {roles[j].name} cos={cos}"

    wv = osc.encode_word_parts(prefix="un", root="happy", suffix="ness")
    rec_prefix = unbind(wv, osc.prefix_role)
    rec_root = unbind(wv, osc.root_role)
    rec_suffix = unbind(wv, osc.suffix_role)

    assert float(to_numpy(cosine_similarity(rec_prefix, osc.bytes_vector("un")))) > 0.999
    assert float(to_numpy(cosine_similarity(rec_root, osc.bytes_vector("happy")))) > 0.999
    assert float(to_numpy(cosine_similarity(rec_suffix, osc.bytes_vector("ness")))) > 0.999


def test_osc_no_spectral_collapse_and_anagram_allomorph():
    osc = OSCEngine(dim=2048, seed=0, backend="numpy", max_seq_len=32)

    # Zero spectral collapse: effective frequency dimensionality stays high at L=16..32
    n_bins = osc.slot_dim // 2 + 1
    for length in (16, 24, 32):
        payload = ("abcdefghijklmnopqrstuvwxyz012345")[:length].encode("utf-8")
        v = to_numpy(osc.encode_bytes(payload))
        power = np.abs(np.fft.rfft(v)) ** 2
        d_eff = float((power.sum() ** 2) / (np.sum(power ** 2) + 1e-12))
        assert d_eff > n_bins * 0.35, f"Spectral collapse at L={length}: D_eff={d_eff}/{n_bins}"
        assert osc.decode_bytes(v) == payload

    # Zero anagram collision
    stop_v = osc.bytes_vector("stop")
    pots_v = osc.bytes_vector("pots")
    anagram_cos = abs(float(to_numpy(cosine_similarity(stop_v, pots_v))))
    assert anagram_cos < 0.20, f"Anagram collision: cos(stop, pots)={anagram_cos}"

    # Strong allomorph / stem overlap
    happy_v = osc.bytes_vector("happy")
    happ_v = osc.bytes_vector("happ")
    allomorph_cos = float(to_numpy(cosine_similarity(happy_v, happ_v)))
    assert allomorph_cos > 0.70, f"Allomorph similarity too low: cos(happy, happ)={allomorph_cos}"


def test_osc_meta_roundtrip():
    osc = OSCEngine(dim=2048, seed=0, backend="numpy")
    meta = {
        "case": "title",
        "morph_op": "undouble",
        "leading_space": True,
        "trailing_space": False,
        "continuation": False,
        "raw_surface": "Running",
    }
    mv = osc.encode_meta(meta)
    decoded = osc.decode_meta(mv)
    assert decoded == meta


@pytest.mark.parametrize("dim", [512, 1024, 2048])
@pytest.mark.parametrize("dtype", ["float32", "float16"])
def test_osc_lossless_roundtrip_tricky_strings(dim: int, dtype: str):
    tok = MorphemeTokenizer(dim=dim, seed=0, mode="osc", backend="numpy", dtype=dtype)
    for text in TRICKY_STRINGS:
        encoded = tok.encode(text, dtype=dtype)
        decoded = tok.decode(encoded)
        assert decoded == text, (
            f"Round-trip mismatch at dim={dim}, dtype={dtype}: {text!r} -> {decoded!r}"
        )


@pytest.mark.parametrize("backend", BACKENDS)
def test_ghrr_non_commutative_unbind_anagram_and_batch(backend: str):
    dim = 1024
    a = ghrr_make_unitary(dim, seed=1, backend=backend)
    b = ghrr_make_unitary(dim, seed=2, backend=backend)

    ab = ghrr_bind(a, b)
    ba = ghrr_bind(b, a)
    comm_cos = abs(float(to_numpy(cosine_similarity(ab, ba))))
    assert comm_cos < 0.40, f"GHRR unexpectedly commutative: cos={comm_cos}"

    rec_a = ghrr_unbind(ab, b)
    assert float(to_numpy(cosine_similarity(rec_a, a))) > 0.999

    # Batching support
    batch_a = from_numpy(
        np.stack([to_numpy(ghrr_make_unitary(dim, seed=10 + i)) for i in range(4)], axis=0),
        backend,
        dtype="float32",
    )
    batch_rec = ghrr_unbind(ghrr_bind(batch_a, b), b)
    assert tuple(batch_rec.shape) == (4, dim)
    sims = to_numpy(cosine_similarity(batch_a, batch_rec))
    assert float(np.min(sims)) > 0.999

    # Anagram separation
    cb = ghrr_make_codebook(dim, seed=0, backend=backend)
    s_stop = ghrr_encode_bytes("stop", cb)
    s_pots = ghrr_encode_bytes("pots", cb)
    assert abs(float(to_numpy(cosine_similarity(s_stop, s_pots)))) < 0.20

    with pytest.raises(ValueError):
        ghrr_make_unitary(1002, backend=backend)


def test_qfhr_modular_pack_bundle_and_float_bridge():
    dim = 2048
    codec = QFHRRCodec(dim=dim, bits=4, seed=0)
    a = codec.random(seed=1)
    b = codec.random(seed=2)
    c = codec.random(seed=3)

    # Exact modular bind / unbind
    bound = codec.bind(a, b)
    rec = codec.unbind(bound, b)
    assert np.array_equal(rec, a)
    assert codec.similarity(rec, a) == pytest.approx(1.0, abs=1e-6)

    # Pack / unpack exact byte length (dim // 2 for 4-bit)
    raw_single = codec.pack(a)
    assert len(raw_single) == dim // 2
    assert np.array_equal(codec.unpack(raw_single), a)

    batch = np.stack([a, b, c], axis=0)
    raw_batch = codec.pack(batch)
    assert len(raw_batch) == 3 * (dim // 2)
    assert np.array_equal(codec.unpack(raw_batch), batch)

    # General bit-width pack/unpack (3-bit)
    codec3 = QFHRRCodec(dim=512, bits=3, seed=4)
    p3 = codec3.random(seed=9)
    assert np.array_equal(codec3.unpack(codec3.pack(p3)), p3)

    # Bundle + LUT similarity recovery
    r0, r1, r2 = codec.random(10), codec.random(11), codec.random(12)
    mem = codec.bundle([codec.bind(r0, a), codec.bind(r1, b), codec.bind(r2, c)])
    rec_b = codec.unbind(mem, r1)
    assert codec.similarity(rec_b, b) > 0.35
    assert abs(codec.similarity(rec_b, a)) < 0.15

    # Float bridge fidelity on unitary vector (> 0.98)
    u = to_numpy(make_unitary(dim, seed=7, backend="numpy"))
    u_rt = codec.to_float_vector(codec.from_float_vector(u), backend="numpy")
    assert float(cosine_similarity(u, u_rt)) > 0.98
