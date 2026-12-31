"""Benchmark 1: Legacy v0.1.1 vs morph-hrr v1.0 Algebra, Context, & Lossless Codec.

Compares exact legacy v0.1.1 math (Gaussian non-unitary byte_vectors + commutative
circular convolution + equal-weight 3-slot bundle + per-step normalizing update_context)
against morph-hrr v1.0 across `osc`, `hrr`, `ghrr`, and `qfhr` modes.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from morph_hrr import (
    HolographicContext,
    MorphemeTokenizer,
    QFHRRCodec,
    cosine_similarity,
    make_unitary,
    segment,
    update_context,
)


# ---------------------------------------------------------------------------
# Exact Legacy v0.1.1 Reference Implementation (NumPy float32)
# ---------------------------------------------------------------------------

def _legacy_normalize(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x = x.astype(np.float32, copy=False)
    denom = float(np.sqrt(np.sum(x * x) + eps))
    return (x / denom).astype(np.float32)


def _legacy_bind(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Commutative circular convolution (legacy v0.1.1)."""
    return np.fft.ifft(
        np.fft.fft(a.astype(np.float32)) * np.fft.fft(b.astype(np.float32))
    ).real.astype(np.float32)


def _legacy_unbind(bound: np.ndarray, key: np.ndarray) -> np.ndarray:
    return np.fft.ifft(
        np.fft.fft(bound.astype(np.float32)) * np.conj(np.fft.fft(key.astype(np.float32)))
    ).real.astype(np.float32)


def _legacy_make_unitary(dim: int, seed: int = 0) -> np.ndarray:
    """Legacy v0.1.1 unitary vector with biased +1.0 DC/Nyquist."""
    rng = np.random.default_rng(seed)
    spectrum = np.ones(dim, dtype=np.complex64)
    half = dim // 2
    phases = rng.uniform(0.0, 2.0 * np.pi, max(0, half - 1))
    spectrum[1:half] = np.exp(1j * phases)
    spectrum[half + 1 :] = np.conj(spectrum[1:half][::-1])
    if dim % 2 == 0:
        spectrum[half] = 1.0
    return np.fft.ifft(spectrum).real.astype(np.float32)


class LegacyV011Tokenizer:
    """Exact replica of morph-hrr v0.1.1 MorphemeTokenizer in NumPy float32."""

    def __init__(self, dim: int = 2048, seed: int = 0) -> None:
        self.dim = dim
        self.seed = seed
        rng = np.random.default_rng(seed)
        raw = rng.normal(size=(256, dim)).astype(np.float32)
        norms = np.sqrt(np.sum(raw * raw, axis=-1, keepdims=True) + 1e-6)
        self.byte_vectors = (raw / norms).astype(np.float32)
        self.prefix_role = _legacy_make_unitary(dim, seed=seed + 1_001)
        self.root_role = _legacy_make_unitary(dim, seed=seed + 1_002)
        self.suffix_role = _legacy_make_unitary(dim, seed=seed + 1_003)
        self._roles = {
            "prefix": self.prefix_role,
            "root": self.root_role,
            "suffix": self.suffix_role,
        }

    def bytes_vector(self, text: str) -> np.ndarray:
        if not text:
            return np.zeros((self.dim,), dtype=np.float32)
        acc = self.byte_vectors[ord(text[0]) % 256]
        for ch in text[1:]:
            acc = _legacy_bind(acc, self.byte_vectors[ord(ch) % 256])
        return _legacy_normalize(acc)

    def word_vector(self, word: str) -> np.ndarray:
        prefix, root, suffix = segment(word)
        pieces: list[np.ndarray] = []
        if prefix:
            pieces.append(_legacy_bind(self.prefix_role, self.bytes_vector(prefix)))
        if root:
            pieces.append(_legacy_bind(self.root_role, self.bytes_vector(root)))
        if suffix:
            pieces.append(_legacy_bind(self.suffix_role, self.bytes_vector(suffix)))
        if not pieces:
            return self.bytes_vector(word)
        return _legacy_normalize(np.sum(pieces, axis=0))

    def unbind_role(self, vec: np.ndarray, role_name: str) -> np.ndarray:
        return _legacy_normalize(_legacy_unbind(vec, self._roles[role_name]))


# ---------------------------------------------------------------------------
# Metrics Helpers
# ---------------------------------------------------------------------------

def effective_spectral_dim(vec: np.ndarray) -> float:
    """Participation ratio of FFT power spectrum: (sum |X|^2)^2 / sum |X|^4."""
    v = np.asarray(vec, dtype=np.float64).reshape(-1)
    power = np.abs(np.fft.fft(v)) ** 2
    denom = float(np.sum(power ** 2))
    if denom <= 1e-24:
        return 0.0
    return float((np.sum(power) ** 2) / denom)


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


# ---------------------------------------------------------------------------
# Diverse 56-string Lossless Round-Trip Corpus
# ---------------------------------------------------------------------------

LOSSLESS_CORPUS: list[tuple[str, str]] = [
    # English prose & punctuation
    ("prose_1", "The quick brown fox jumps over the lazy dog."),
    ("prose_2", "Wait—didn't she say, \"Hello, world!\" at 3:45 p.m.?"),
    ("prose_3", "Incomprehensibilities and counterrevolutionaries coexist peacefully."),
    ("prose_4", "She's running faster; he'd stopped earlier; they're unstoppable."),
    ("prose_5", "Hyphenated-words, UPPERCASE, TitleCase, and camelCaseMix."),
    ("prose_6", "Price: $1,234.56 (25% off!) — order #99812-AB."),
    # Morphophonology
    ("morph_1", "running stopped planned sitting hopping"),
    ("morph_2", "happiness cities tried cries babies"),
    ("morph_3", "making believable usable writable adorable"),
    ("morph_4", "unbelievable disconnected characterization establishment"),
    ("morph_5", "reconnecting unhappily overgeneralization internationalization"),
    ("morph_6", "pseudopseudohypoparathyroidism antidisestablishmentarianism"),
    # Python source code
    ("code_py_1", "def compute_norm(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:\n    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(min=eps)"),
    ("code_py_2", "class MorphIndex:\n    def __init__(self, dim: int = 2048):\n        self._vecs = [i ** 2 for i in range(dim) if i % 2 == 0]"),
    ("code_py_3", "@dataclass(frozen=True)\nclass Node:\n    key: str\n    val: dict[str, int] | None = None"),
    # Rust source code
    ("code_rs_1", "pub fn bind_slices<'a>(a: &'a [f32], b: &'a [f32]) -> Vec<f32> { a.iter().zip(b).map(|(x, y)| x * y).collect() }"),
    ("code_rs_2", "match result { Ok(val) => println!(\"ok: {:?}\", val), Err(e) => eprintln!(\"err: {}\", e) }"),
    # JavaScript / TypeScript
    ("code_js_1", "const fetchData = async (url, opts = {}) => (await fetch(url, { ...opts, method: 'GET' })).json();"),
    ("code_js_2", "export interface TokenSpec<T extends string = string> { readonly id: number; surface: T; }"),
    # URLs, paths, JSON, SQL, regex
    ("url_1", "https://api.example.com/v2/models/SmolLM2-135M?format=safetensors&shard=0#layer_1"),
    ("path_1", "/home/dell/Projects/morph-hrr/src/morph_hrr/osc.py"),
    ("json_1", "{\"model\":\"morph-hrr\",\"version\":\"1.0.0\",\"modes\":[\"osc\",\"hrr\",\"ghrr\",\"qfhr\"],\"lossless\":true}"),
    ("sql_1", "SELECT token, COUNT(*) AS freq FROM vocab WHERE length(token) >= 5 GROUP BY 1 ORDER BY 2 DESC LIMIT 50;"),
    ("regex_1", r"([A-Za-z0-9]+(?:[_-][A-Za-z0-9]+)*)|([^\s\x00-\x7f]+)"),
    # Math & science
    ("math_1", "∀x ∈ ℝⁿ, ‖x‖₂ = √(∑ᵢ xᵢ²) ≥ 0; ∫₀^∞ e^{-x²} dx = √π / 2"),
    ("math_2", "α + β ≠ γ; ΔH = -285.8 kJ·mol⁻¹; λ = 632.8 nm"),
    ("math_3", "∇·E = ρ/ε₀, ∇×B = μ₀J + μ₀ε₀ ∂E/∂t"),
    # Multilingual (CJK, Arabic, Turkish, Cyrillic, Greek, Hindi)
    ("cjk_zh", "全息缩减表示（HRR）实现100%无损文本编解码。"),
    ("cjk_ja", "形態素解析とホログラフィック表現による可逆トークナイザー。"),
    ("cjk_ko", "형태소 기반 홀로그래픽 토크나이저 테스트입니다."),
    ("arabic_1", "مرحبا بكم في اختبار التمثيل الهولوغرافي بدون فقدان للبيانات!"),
    ("turkish_1", "İstanbul'da güneşli bir öğleden sonra Türkçe karakter testi: çğıöşü ÇĞİÖŞÜ."),
    ("cyrillic_1", "Привет мир! Голографическое представление без потерь."),
    ("greek_1", "Αλγόριθμος ολογραφικής κωδικοποίησης χωρίς απώλειες."),
    ("devanagari_1", "नमस्ते दुनिया, यह एक परीक्षण है।"),
    # Emojis & ZWJ sequences
    ("emoji_1", "🚀 Morph-HRR v1.0 🧠✨🔥💯"),
    ("emoji_2", "Family emoji test: 👨‍👩‍👧‍👦 and flags: 🇺🇸🇯🇵🇹🇷 and skin tone: 👍🏽"),
    ("emoji_3", "Mix text + emojis 🎉 inside a sentence—with punctuation! ✅"),
    # Whitespace, tabs, newlines, edge cases
    ("edge_empty", ""),
    ("edge_space", " "),
    ("edge_spaces", "    "),
    ("edge_tabs", "\tindented\t\tcolumns\tvalue\n"),
    ("edge_crlf", "line1\r\nline2\r\n\r\nline4\n"),
    ("edge_lead_trail", "   leading and trailing spaces   \n\t"),
    ("edge_long_word", "supercalifragilisticexpialidociousnessificationization"),
    ("edge_long_ident", "very_long_snake_case_identifier_exceeding_single_slot_capacity_for_chunking_test"),
    ("edge_long_url", "https://example.org/a/very/long/path/segment_with_many_parameters_that_must_chunk_cleanly_without_any_byte_loss"),
    ("edge_digits", "0 1 42 3.141592653589793 1e-12 0xDEADBEEF 0b101010"),
    ("edge_punct", "!@#$%^&*()_+-=[]{}|;':\",./<>?`~\\"),
    ("edge_repeats", "aaaaaaaaaaaaaaa bbbbbbbbbbbbbbbb zzzzzzzzzzzzzzzz"),
    ("edge_single_chars", "a b c 1 2 3 ! ? . , \n \t"),
    ("edge_mixed_script", "user_id=42 name=田中太郎 city=İstanbul status=🟢OK"),
    ("edge_shell", "PYTHONPATH=src python -c \"import morph_hrr; print(morph_hrr.__version__)\""),
    ("edge_md", "## Benchmark Results\n- **Exact**: `100.0%` lossless\n- *Latent*: $\\cos(\\hat{y}, y) > 0.99$"),
    ("edge_csv", "id,surface,prefix,root,suffix\n1,unhappiness,un,happy,ness\n2,running,,run,ing"),
    ("edge_binary_like", "chunk00\x01\x02\x03end_safe_utf8_text"),
]


def run_benchmark(dim: int = 2048, seed: int = 0) -> dict[str, Any]:
    legacy = LegacyV011Tokenizer(dim=dim, seed=seed)
    modes = ["osc", "hrr", "ghrr", "qfhr"]
    toks = {m: MorphemeTokenizer(dim=dim, seed=seed, mode=m, backend="numpy") for m in modes}

    # 1. Effective spectral dimension D_eff on len=1..16 words
    sweep_words = [
        "a",                 # len 1
        "to",                # len 2
        "run",               # len 3
        "stop",              # len 4
        "happy",             # len 5
        "apples",            # len 6
        "connect",           # len 7
        "standard",          # len 8
        "benchmark",         # len 9
        "algorithms",        # len 10
        "performance",       # len 11
        "architecture",      # len 12
        "establishment",     # len 13
        "representation",    # len 14
        "morphophonology",   # len 15
        "characterization",  # len 16
    ]
    headline_words = ["a", "happy", "connect", "establishment", "characterization"]

    d_eff_bytes: dict[str, dict[str, float]] = {"legacy_v011": {}, **{m: {} for m in modes}}
    d_eff_word: dict[str, dict[str, float]] = {"legacy_v011": {}, **{m: {} for m in modes}}
    for w in sweep_words:
        d_eff_bytes["legacy_v011"][w] = round(effective_spectral_dim(legacy.bytes_vector(w)), 2)
        d_eff_word["legacy_v011"][w] = round(effective_spectral_dim(legacy.word_vector(w)), 2)
        for m in modes:
            d_eff_bytes[m][w] = round(effective_spectral_dim(toks[m].bytes_vector(w)), 2)
            d_eff_word[m][w] = round(effective_spectral_dim(toks[m].word_vector(w)), 2)

    # 2. Anagram collision rate & cosine
    anagram_pairs = [
        ("stop", "pots"),
        ("live", "evil"),
        ("un", "nu"),
        ("listen", "silent"),
        ("earth", "heart"),
    ]
    anagram_results: dict[str, Any] = {}
    for name, model in [("legacy_v011", legacy), *[(m, toks[m]) for m in modes]]:
        pair_bytes_cos = {}
        pair_word_cos = {}
        for a, b in anagram_pairs:
            pair_bytes_cos[f"{a}/{b}"] = round(_cos(model.bytes_vector(a), model.bytes_vector(b)), 4)
            pair_word_cos[f"{a}/{b}"] = round(_cos(model.word_vector(a), model.word_vector(b)), 4)
        bytes_vals = list(pair_bytes_cos.values())
        word_vals = list(pair_word_cos.values())
        anagram_results[name] = {
            "bytes_cosines": pair_bytes_cos,
            "word_cosines": pair_word_cos,
            "mean_bytes_cosine": round(float(np.mean(bytes_vals)), 4),
            "mean_word_cosine": round(float(np.mean(word_vals)), 4),
            "bytes_collision_rate_gt_0.9": round(float(np.mean([v > 0.90 for v in bytes_vals])), 4),
            "word_collision_rate_gt_0.9": round(float(np.mean([v > 0.90 for v in word_vals])), 4),
        }

    # 3. Allomorph & typo similarity
    allo_pairs = [
        ("happy", "happ"),
        ("running", "run"),
        ("happiness", "happy"),
        ("unhappy", "unhapppy"),
        ("disconnected", "connect"),
    ]
    allomorph_results: dict[str, Any] = {}
    for name, model in [("legacy_v011", legacy), *[(m, toks[m]) for m in modes]]:
        scores = {}
        for a, b in allo_pairs:
            scores[f"{a}~{b}"] = round(_cos(model.word_vector(a), model.word_vector(b)), 4)
        allomorph_results[name] = {
            "pair_cosines": scores,
            "mean_cosine": round(float(np.mean(list(scores.values()))), 4),
        }

    # 4. Slot recovery cosine across 1-, 2-, and 3-slot words
    slot_words = {
        "1_slot": ["happy", "connect", "run", "kind"],
        "2_slot": ["unhappy", "running", "rethink", "happiness"],
        "3_slot": ["unhappiness", "disconnected", "reconnecting", "unbelievable"],
    }
    slot_results: dict[str, Any] = {}
    for name, model in [("legacy_v011", legacy), *[(m, toks[m]) for m in modes]]:
        by_arity: dict[str, float] = {}
        by_role: dict[str, list[float]] = {"prefix": [], "root": [], "suffix": []}
        for arity, words in slot_words.items():
            arity_scores: list[float] = []
            for w in words:
                p, r, s = segment(w)
                wv = model.word_vector(w)
                for role_name, part in (("prefix", p), ("root", r), ("suffix", s)):
                    if not part:
                        continue
                    rec = model.unbind_role(wv, role_name)
                    tgt = model.bytes_vector(part)
                    c = _cos(rec, tgt)
                    arity_scores.append(c)
                    by_role[role_name].append(c)
            by_arity[arity] = round(float(np.mean(arity_scores)), 4)
        all_scores = [v for vals in by_role.values() for v in vals]
        slot_results[name] = {
            "by_arity": by_arity,
            "by_role": {r: round(float(np.mean(vals)), 4) for r, vals in by_role.items()},
            "overall_mean": round(float(np.mean(all_scores)), 4),
        }

    # 5. 128-token HolographicContext vs legacy update_context retention
    rng_ctx = np.random.default_rng(seed + 4242)
    n_ctx = 128
    ctx_tokens = [
        _legacy_normalize(rng_ctx.normal(size=(dim,)).astype(np.float32))
        for _ in range(n_ctx)
    ]
    ctx_keys = [make_unitary(dim, seed=50_000 + i, backend="numpy") for i in range(n_ctx)]

    leg_ctx = np.zeros((dim,), dtype=np.float32)
    step_ctx = np.zeros((dim,), dtype=np.float32)
    holo_ctx = HolographicContext(dim=dim, decay=1.0, backend="numpy")

    for i in range(n_ctx):
        leg_ctx = _legacy_normalize(leg_ctx + _legacy_bind(ctx_tokens[i], ctx_keys[i]))
        step_ctx = update_context(step_ctx, ctx_tokens[i], ctx_keys[i], step=i)
        holo_ctx.add(ctx_tokens[i], ctx_keys[i])

    probe_positions = [0, 32, 64, 96, 127]
    context_retention: dict[str, dict[str, float]] = {
        "legacy_update_context": {},
        "v1_step_update_context": {},
        "v1_holographic_context": {},
    }
    for pos in probe_positions:
        rec_leg = _legacy_normalize(_legacy_unbind(leg_ctx, ctx_keys[pos]))
        rec_step = _legacy_normalize(_legacy_unbind(step_ctx, ctx_keys[pos]))
        rec_holo = holo_ctx.query(ctx_keys[pos])
        context_retention["legacy_update_context"][str(pos)] = round(_cos(rec_leg, ctx_tokens[pos]), 4)
        context_retention["v1_step_update_context"][str(pos)] = round(_cos(rec_step, ctx_tokens[pos]), 4)
        context_retention["v1_holographic_context"][str(pos)] = round(_cos(rec_holo, ctx_tokens[pos]), 4)

    # 6. Lossless round-trip accuracy across 56 diverse strings in float32 & float16
    osc_tok = toks["osc"]
    roundtrip_results: dict[str, Any] = {}
    for dt in ("float32", "float16"):
        exact = 0
        failures: list[dict[str, str]] = []
        total_tokens = 0
        t0 = time.perf_counter()
        for label, s in LOSSLESS_CORPUS:
            mat = osc_tok.encode(s, dtype=dt)
            total_tokens += int(mat.shape[0])
            dec = osc_tok.decode(mat)
            if dec == s:
                exact += 1
            else:
                failures.append({"label": label, "expected": repr(s), "got": repr(dec)})
        elapsed = time.perf_counter() - t0
        roundtrip_results[dt] = {
            "total_strings": len(LOSSLESS_CORPUS),
            "exact_matches": exact,
            "accuracy": round(exact / len(LOSSLESS_CORPUS), 6),
            "total_tokens": total_tokens,
            "elapsed_sec": round(elapsed, 4),
            "failures": failures,
        }

    # 7. Throughput & Memory footprint
    vocab_sample = [
        "happy", "unhappy", "happiness", "unhappiness", "running", "walking",
        "connected", "disconnected", "interconnection", "establishment",
        "antidisestablishmentarianism", "serialize", "deserialization",
        "unserializable", "characterization", "hyperconfigurable",
        "microarchitecture", "reinitializing", "underdocumented", "counterproductive",
    ] * 100  # 2,000 words

    throughput: dict[str, Any] = {}
    # Warm caches first for fair steady-state, AND measure cold (uncached) word_vector throughput
    for name, model in [("legacy_v011", legacy), *[(m, toks[m]) for m in modes]]:
        if hasattr(model, "_word_cache"):
            model._word_cache.clear()
            model._bytes_cache.clear()
        t0 = time.perf_counter()
        for w in vocab_sample[:200]:
            _ = model.word_vector(w)
        cold_dt = time.perf_counter() - t0

        t1 = time.perf_counter()
        if hasattr(model, "encode_words"):
            _ = model.encode_words(vocab_sample)
        else:
            _ = np.stack([model.word_vector(w) for w in vocab_sample], axis=0)
        warm_dt = time.perf_counter() - t1

        throughput[name] = {
            "cold_words_per_sec": round(200 / max(cold_dt, 1e-9), 1),
            "warm_words_per_sec": round(len(vocab_sample) / max(warm_dt, 1e-9), 1),
        }

    # Measure OSC encode/decode throughput on prose
    prose_doc = " ".join([s for _, s in LOSSLESS_CORPUS[:15]])
    osc_tok._pair_cache.clear()
    t0 = time.perf_counter()
    enc_mat = osc_tok.encode(prose_doc, dtype="float32")
    t_enc = time.perf_counter() - t0
    t1 = time.perf_counter()
    _ = osc_tok.decode(enc_mat)
    t_dec = time.perf_counter() - t1
    n_tok = int(enc_mat.shape[0])

    qfhr_codec = QFHRRCodec(dim=dim, bits=4, seed=seed)
    memory_bytes_per_token = {
        "float32": dim * 4,
        "float16": dim * 2,
        "qfhr_4bit_packed": qfhr_codec.bytes_per_vec,
        "qfhr_compression_vs_float32": round((dim * 4) / qfhr_codec.bytes_per_vec, 2),
        "qfhr_compression_vs_float16": round((dim * 2) / qfhr_codec.bytes_per_vec, 2),
    }

    return {
        "dim": dim,
        "seed": seed,
        "spectral_dim": {
            "headline_words": headline_words,
            "bytes_vector": d_eff_bytes,
            "word_vector": d_eff_word,
        },
        "anagram_collisions": anagram_results,
        "allomorph_and_typo_similarity": allomorph_results,
        "slot_recovery_cosine": slot_results,
        "context_retention_128": context_retention,
        "lossless_roundtrip": roundtrip_results,
        "throughput": {
            **throughput,
            "osc_encode_tokens": n_tok,
            "osc_cold_encode_tok_per_sec": round(n_tok / max(t_enc, 1e-9), 1),
            "osc_decode_tok_per_sec": round(n_tok / max(t_dec, 1e-9), 1),
        },
        "memory_bytes_per_token": memory_bytes_per_token,
    }


def main() -> None:
    res = run_benchmark()
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
