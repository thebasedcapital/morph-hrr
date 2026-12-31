"""Benchmark 4: MorphIndex (Float32 & 4-bit qFHRR) vs Legacy v0.1.1 Index vs Char 3-gram TF-IDF.

Evaluates a 1,500+ term real-world corpus (English morphological families,
camelCase/snake_case software code identifiers, and scientific/biomedical compounds)
across 4 query suites:
1. Morphological family Recall@5
2. Typo-corrupted search Top-1 & Top-5 (1-2 char edits)
3. Code identifier cross-style search (snake_case <-> camelCase <-> natural words)
4. Zero-shot algebraic analogy accuracy (prefix/suffix vector surgery)
Plus memory footprint (KB), 4-bit compression ratio, and p50/p95 query latency (ms).
"""
from __future__ import annotations

import json
import math
import time
from collections import Counter
from typing import Any

import numpy as np

from morph_hrr import MorphIndex, segment


# ---------------------------------------------------------------------------
# Corpus Construction (1,500+ real-world terms)
# ---------------------------------------------------------------------------

def build_corpus() -> tuple[list[str], dict[str, list[str]], list[tuple[str, str]], list[tuple[str, str]], list[dict[str, Any]]]:
    """Build >=1,500 unique terms + ground-truth evaluation suites."""
    # 1. English morphological families (24 rich families * ~10-12 forms = ~260 terms)
    family_specs: dict[str, list[str]] = {
        "happy": ["happy", "unhappy", "rehappy", "happiness", "unhappiness", "happily", "unhappily", "happier", "happiest", "overhappy"],
        "walk": ["walk", "walks", "walked", "walking", "walker", "walkers", "rewalk", "outwalk", "walkable", "unwalkable"],
        "connect": ["connect", "connects", "connected", "connecting", "connection", "reconnect", "reconnecting", "reconnected", "disconnect", "disconnected", "interconnect", "unconnected"],
        "serialize": ["serialize", "serializes", "serialized", "serializing", "serialization", "deserialize", "deserialized", "deserializing", "reserialize", "unserializable"],
        "optimize": ["optimize", "optimizes", "optimized", "optimizing", "optimizer", "optimization", "reoptimize", "reoptimized", "unoptimized", "overoptimized"],
        "configure": ["configure", "configured", "configuring", "configuration", "reconfigure", "reconfigured", "misconfigure", "misconfigured", "unconfigured", "hyperconfigurable"],
        "document": ["document", "documented", "documenting", "documentation", "undocumented", "redocument", "overdocumented", "underdocumented", "misdocumented"],
        "compress": ["compress", "compressed", "compressing", "compression", "compressor", "decompress", "decompressed", "recompress", "uncompressed", "incompressible"],
        "encode": ["encode", "encoded", "encoding", "encoder", "decode", "decoded", "decoding", "decoder", "reencode", "unencoded"],
        "valid": ["valid", "validate", "validated", "validating", "validation", "validator", "invalid", "invalidate", "revalidate", "unvalidated"],
        "harmony": ["harmony", "harmonious", "harmonize", "harmonized", "harmonizing", "disharmony", "disharmonious", "unharmonious", "reharmonize"],
        "product": ["product", "productive", "production", "productivity", "reproduce", "reproductive", "overproductive", "underproductive", "counterproductive", "unproductive"],
        "create": ["create", "created", "creating", "creation", "creator", "creative", "recreate", "recreated", "uncreated", "procreate"],
        "build": ["build", "builds", "building", "builder", "rebuild", "rebuilt", "rebuilding", "overbuilt", "underbuilt", "unbuilt"],
        "compute": ["compute", "computed", "computing", "computer", "computation", "recompute", "recomputed", "precompute", "precomputed", "uncomputed"],
        "normal": ["normal", "normalize", "normalized", "normalizing", "normalization", "abnormal", "denormalize", "renormalize", "subnormal"],
        "lock": ["lock", "locks", "locked", "locking", "locker", "unlock", "unlocked", "unlocking", "relock", "deadlock"],
        "load": ["load", "loads", "loaded", "loading", "loader", "unload", "unloaded", "reload", "reloaded", "overload", "overloaded"],
        "sync": ["sync", "synced", "syncing", "synchronize", "synchronized", "synchronization", "desync", "desynchronize", "resync", "async"],
        "trust": ["trust", "trusted", "trusting", "trustworthy", "mistrust", "mistrusted", "untrusted", "retrust", "entrust"],
        "act": ["act", "active", "activate", "activated", "activation", "react", "reaction", "reactive", "deactivate", "inactive", "interact"],
        "form": ["form", "format", "formatted", "formation", "reform", "reformed", "transform", "transformed", "deform", "conform", "inform"],
        "port": ["port", "portable", "import", "imported", "importer", "export", "exported", "exporter", "transport", "reimport", "unportable"],
        "view": ["view", "viewed", "viewing", "viewer", "review", "reviewed", "reviewer", "preview", "overview", "interview"],
    }

    terms: list[str] = []
    seen: set[str] = set()

    def _add(t: str) -> None:
        if t not in seen:
            seen.add(t)
            terms.append(t)

    for fam_words in family_specs.values():
        for w in fam_words:
            _add(w)

    # 2. Additional productive morphological English words (~350 more terms)
    extra_roots = [
        "align", "allocate", "analyze", "anchor", "animate", "annotate", "append", "apply",
        "archive", "assert", "assign", "attach", "audit", "augment", "auth", "balance",
        "batch", "bind", "blend", "block", "boost", "branch", "broadcast", "buffer",
        "bundle", "cache", "calibrate", "cancel", "capture", "chain", "check", "chunk",
        "clamp", "classify", "clean", "clear", "clone", "cluster", "collect", "combine",
        "commit", "compact", "compare", "compile", "complete", "compose", "convert", "copy",
        "count", "cover", "crop", "debug", "decay", "declare", "decrypt", "define",
        "deploy", "derive", "detect", "diffuse", "digest", "dispatch", "display", "distill",
        "divide", "drain", "emit", "encrypt", "enforce", "enhance", "enrich", "eval",
        "expand", "expire", "extract", "factor", "filter", "finalize", "flatten", "flush",
        "fold", "freeze", "gather", "generate", "govern", "graph", "group", "guard",
        "hash", "hydrate", "index", "infer", "ingest", "inject", "inspect", "install",
    ]
    for r in extra_roots:
        for form in (r, f"{r}ed", f"{r}ing", f"re{r}", f"un{r}ed"):
            _add(form)

    # 3. Software engineering code identifiers: snake_case & camelCase pairs (~550 terms)
    verbs = ["get", "set", "fetch", "load", "save", "parse", "encode", "decode", "validate", "compute", "update", "delete", "build", "render", "flush", "sync", "check", "reset"]
    nouns = ["user", "profile", "token", "session", "cache", "index", "config", "buffer", "stream", "matrix", "vector", "schema", "record", "packet", "worker", "socket", "header", "tensor"]
    tails = ["data", "state", "entry", "batch", "table", "count", "score", "graph"]

    code_pairs: list[tuple[str, str]] = []  # (query, expected_target)
    for v in verbs:
        for n in nouns[:10]:
            snake = f"{v}_{n}"
            camel = f"{v}{n.capitalize()}"
            _add(snake)
            _add(camel)
            if len(code_pairs) < 40:
                code_pairs.append((snake, camel))
                code_pairs.append((f"{v} {n}", camel))
                code_pairs.append((camel, snake))
    for v in verbs[:12]:
        for n in nouns[:6]:
            for t in tails[:4]:
                snake3 = f"{v}_{n}_{t}"
                camel3 = f"{v}{n.capitalize()}{t.capitalize()}"
                _add(snake3)
                _add(camel3)
                if len(code_pairs) < 80:
                    code_pairs.append((f"{v} {n} {t}", snake3))
                    code_pairs.append((snake3, camel3))

    # 4. Scientific & biomedical compound terms (~400+ terms)
    bio_prefixes = ["neuro", "cardio", "electro", "photo", "bio", "micro", "macro", "nano", "chemo", "thermo", "immuno", "hepato", "cyto", "geno", "proteo", "spectro", "chrono", "hydro", "cryo", "magneto"]
    bio_roots = ["plasticity", "vascular", "physiology", "synthesis", "chemistry", "biology", "physics", "metrics", "therapy", "pathology", "genesis", "scopy", "dynamics", "kinetics", "morphology", "informatics", "genomics", "transcription", "luminescence", "resonance"]
    for bp in bio_prefixes:
        for br in bio_roots:
            _add(f"{bp}{br}")

    # Typo-corrupted search suite: (corrupted_query, expected_clean_term)
    typo_queries = [
        ("unhapppy", "unhappy"),
        ("runnnning", "running"),
        ("serializze", "serialize"),
        ("optimizze", "optimize"),
        ("connectted", "connect"),
        ("disconnectted", "disconnected"),
        ("hyperconffigurable", "hyperconfigurable"),
        ("underdocummented", "underdocumented"),
        ("compresssion", "compression"),
        ("synchronizze", "synchronize"),
        ("validattion", "validation"),
        ("counterproducttive", "counterproductive"),
        ("deserializze", "deserialize"),
        ("reconfigurre", "reconfigure"),
        ("neuroplastticity", "neuroplasticity"),
        ("electrochemistrry", "electrochemistry"),
        ("thermodynnamics", "thermodynamics"),
        ("immunopatthology", "immunopathology"),
        ("spectrosccopy", "spectroscopy"),
        ("proteoinformattics", "proteoinformatics"),
        ("getUserProflie", "getUserProfile"),
        ("fetch_tokeen", "fetch_token"),
        ("validateSchemaa", "validateSchema"),
        ("compute_matrx", "compute_matrix"),
        ("encode_bufffer", "encode_buffer"),
    ]
    # Ensure every expected_clean_term exists in `terms`
    valid_typos: list[tuple[str, str]] = []
    for q, target in typo_queries:
        _add(target)
        valid_typos.append((q, target))

    # Zero-shot algebraic analogy suite
    analogies: list[dict[str, Any]] = [
        {"base": "unhappy", "set_prefix": "re", "set_suffix": None, "expected": "rehappy"},
        {"base": "walking", "set_prefix": None, "set_suffix": "ed", "expected": "walked"},
        {"base": "walking", "set_prefix": None, "set_suffix": "er", "expected": "walker"},
        {"base": "connected", "set_prefix": "dis", "set_suffix": None, "expected": "disconnected"},
        {"base": "connected", "set_prefix": "re", "set_suffix": None, "expected": "reconnected"},
        {"base": "serialize", "set_prefix": "de", "set_suffix": None, "expected": "deserialize"},
        {"base": "serialized", "set_prefix": "re", "set_suffix": None, "expected": "reserialize"},
        {"base": "optimized", "set_prefix": "re", "set_suffix": None, "expected": "reoptimized"},
        {"base": "configured", "set_prefix": "re", "set_suffix": None, "expected": "reconfigured"},
        {"base": "configured", "set_prefix": "mis", "set_suffix": None, "expected": "misconfigured"},
        {"base": "happy", "set_prefix": None, "set_suffix": "ness", "expected": "happiness"},
        {"base": "happy", "set_prefix": None, "set_suffix": "ly", "expected": "happily"},
        {"base": "locked", "set_prefix": "un", "set_suffix": None, "expected": "unlocked"},
        {"base": "loaded", "set_prefix": "re", "set_suffix": None, "expected": "reloaded"},
        {"base": "loaded", "set_prefix": "un", "set_suffix": None, "expected": "unloaded"},
        {"base": "created", "set_prefix": "re", "set_suffix": None, "expected": "recreated"},
        {"base": "computed", "set_prefix": "re", "set_suffix": None, "expected": "recomputed"},
        {"base": "documented", "set_prefix": "un", "set_suffix": None, "expected": "undocumented"},
        {"base": "compressed", "set_prefix": "un", "set_suffix": None, "expected": "uncompressed"},
        {"base": "trusted", "set_prefix": "un", "set_suffix": None, "expected": "untrusted"},
    ]
    for a in analogies:
        assert a["base"] in seen and a["expected"] in seen, f"Missing analogy term: {a}"

    return terms, family_specs, valid_typos, code_pairs, analogies


# ---------------------------------------------------------------------------
# Baseline 1: Legacy v0.1.1 HRR Index
# ---------------------------------------------------------------------------

class LegacyV011Index:
    def __init__(self, dim: int = 2048, seed: int = 0) -> None:
        self.dim = dim
        rng = np.random.default_rng(seed)
        raw = rng.normal(size=(256, dim)).astype(np.float32)
        raw /= np.sqrt(np.sum(raw * raw, axis=-1, keepdims=True) + 1e-6)
        self.byte_ffts = np.fft.rfft(raw, axis=-1)

        def _u(s: int) -> np.ndarray:
            r = np.random.default_rng(s)
            spec = np.ones(dim, dtype=np.complex64)
            half = dim // 2
            ph = r.uniform(0.0, 2.0 * np.pi, max(0, half - 1))
            spec[1:half] = np.exp(1j * ph)
            spec[half + 1 :] = np.conj(spec[1:half][::-1])
            if dim % 2 == 0:
                spec[half] = 1.0
            return np.fft.rfft(np.fft.ifft(spec).real.astype(np.float32))

        self.p_role = _u(seed + 1_001)
        self.r_role = _u(seed + 1_002)
        self.s_role = _u(seed + 1_003)
        self.items: list[str] = []
        self.vectors: np.ndarray | None = None

    def _encode_word(self, word: str) -> np.ndarray:
        def _b(txt: str) -> np.ndarray:
            acc = self.byte_ffts[ord(txt[0]) % 256].copy()
            for ch in txt[1:]:
                acc = acc * self.byte_ffts[ord(ch) % 256]
            v = np.fft.irfft(acc, n=self.dim).astype(np.float32)
            v /= float(np.sqrt(np.sum(v * v) + 1e-6))
            return np.fft.rfft(v)

        p, r, s = segment(word)
        pieces = []
        if p:
            pieces.append(self.p_role * _b(p))
        if r:
            pieces.append(self.r_role * _b(r))
        if s:
            pieces.append(self.s_role * _b(s))
        if not pieces:
            v = np.fft.irfft(_b(word), n=self.dim).astype(np.float32)
        else:
            v = np.fft.irfft(np.sum(pieces, axis=0), n=self.dim).astype(np.float32)
        v /= float(np.linalg.norm(v) + 1e-8)
        return v

    def add(self, items: list[str]) -> None:
        self.items = list(items)
        self.vectors = np.stack([self._encode_word(t) for t in items], axis=0).astype(np.float32)

    @property
    def memory_bytes(self) -> int:
        return int(self.vectors.nbytes) if self.vectors is not None else 0

    def search(self, query: str, top_k: int = 10) -> list[str]:
        assert self.vectors is not None
        q = self._encode_word(query)
        scores = self.vectors @ q
        top = np.argpartition(-scores, top_k - 1)[:top_k]
        top = top[np.argsort(-scores[top])]
        return [self.items[int(i)] for i in top]

    def search_analogy(self, base: str, set_prefix: str | None, set_suffix: str | None, top_k: int = 5) -> list[str]:
        assert self.vectors is not None
        vec = self._encode_word(base)
        spec = np.fft.rfft(vec)
        p, _, s = segment(base)
        def _b(txt: str) -> np.ndarray:
            acc = self.byte_ffts[ord(txt[0]) % 256].copy()
            for ch in txt[1:]:
                acc = acc * self.byte_ffts[ord(ch) % 256]
            v = np.fft.irfft(acc, n=self.dim).astype(np.float32)
            v /= float(np.sqrt(np.sum(v * v) + 1e-6))
            return np.fft.rfft(v)
        if set_prefix is not None:
            if p:
                spec = spec - self.p_role * _b(p)
            if set_prefix:
                spec = spec + self.p_role * _b(set_prefix)
        if set_suffix is not None:
            if s:
                spec = spec - self.s_role * _b(s)
            if set_suffix:
                spec = spec + self.s_role * _b(set_suffix)
        q = np.fft.irfft(spec, n=self.dim).astype(np.float32)
        q /= float(np.linalg.norm(q) + 1e-8)
        scores = self.vectors @ q
        top = np.argpartition(-scores, top_k - 1)[:top_k]
        top = top[np.argsort(-scores[top])]
        return [self.items[int(i)] for i in top]


# ---------------------------------------------------------------------------
# Baseline 2: Character 3-gram TF-IDF Index
# ---------------------------------------------------------------------------

class Char3GramTFIDFIndex:
    def __init__(self) -> None:
        self.items: list[str] = []
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray | None = None
        self.matrix: np.ndarray | None = None

    @staticmethod
    def _grams(text: str) -> Counter[str]:
        s = f"^{text.lower()}$"
        if len(s) < 3:
            return Counter([s])
        return Counter(s[i : i + 3] for i in range(len(s) - 2))

    def add(self, items: list[str]) -> None:
        self.items = list(items)
        df: Counter[str] = Counter()
        docs = [self._grams(it) for it in items]
        for d in docs:
            for g in d:
                df[g] += 1
        self.vocab = {g: i for i, g in enumerate(sorted(df.keys()))}
        n_docs = len(items)
        v_dim = len(self.vocab)
        self.idf = np.zeros(v_dim, dtype=np.float32)
        for g, idx in self.vocab.items():
            self.idf[idx] = math.log((1.0 + n_docs) / (1.0 + df[g])) + 1.0

        mat = np.zeros((n_docs, v_dim), dtype=np.float32)
        for row, d in enumerate(docs):
            for g, cnt in d.items():
                mat[row, self.vocab[g]] = cnt * self.idf[self.vocab[g]]
        norms = np.linalg.norm(mat, axis=-1, keepdims=True)
        self.matrix = (mat / np.maximum(norms, 1e-8)).astype(np.float32)

    @property
    def memory_bytes(self) -> int:
        return int(self.matrix.nbytes) if self.matrix is not None else 0

    def search(self, query: str, top_k: int = 10) -> list[str]:
        assert self.matrix is not None and self.idf is not None
        q = np.zeros(len(self.vocab), dtype=np.float32)
        for g, cnt in self._grams(query).items():
            idx = self.vocab.get(g)
            if idx is not None:
                q[idx] = cnt * self.idf[idx]
        qn = float(np.linalg.norm(q))
        if qn > 1e-8:
            q /= qn
        scores = self.matrix @ q
        top = np.argpartition(-scores, top_k - 1)[:top_k]
        top = top[np.argsort(-scores[top])]
        return [self.items[int(i)] for i in top]


# ---------------------------------------------------------------------------
# Benchmark Driver
# ---------------------------------------------------------------------------

def _eval_index(
    name: str,
    idx: Any,
    family_specs: dict[str, list[str]],
    typo_queries: list[tuple[str, str]],
    code_pairs: list[tuple[str, str]],
    analogies: list[dict[str, Any]],
) -> dict[str, Any]:
    latencies_ms: list[float] = []

    def _timed_search(q: str, top_k: int) -> list[str]:
        t0 = time.perf_counter()
        res = idx.search(q, top_k=top_k)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        return [r.text if hasattr(r, "text") else r for r in res]

    # 1. Morphological family Recall@5 (and Recall@5 via search_by_root when available)
    fam_recalls: list[float] = []
    fam_root_recalls: list[float] = []
    for root_query, members in family_specs.items():
        member_set = set(members)
        hits = _timed_search(root_query, top_k=5)
        denom = min(5, len(member_set))
        fam_recalls.append(len(set(hits) & member_set) / denom)
        if hasattr(idx, "search_by_root"):
            t0 = time.perf_counter()
            rhits = [r.text for r in idx.search_by_root(root_query, top_k=5)]
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            fam_root_recalls.append(len(set(rhits) & member_set) / denom)

    # 2. Typo-corrupted search Top-1 & Top-5
    typo_top1 = 0
    typo_top5 = 0
    for q, expected in typo_queries:
        hits = _timed_search(q, top_k=5)
        typo_top1 += int(hits[0] == expected)
        typo_top5 += int(expected in hits)

    # 3. Code identifier search Top-1 & Top-5 (excluding exact self match when querying identifier)
    code_top1 = 0
    code_top5 = 0
    for q, expected in code_pairs:
        hits = [h for h in _timed_search(q, top_k=6) if h != q][:5]
        code_top1 += int(len(hits) > 0 and hits[0] == expected)
        code_top5 += int(expected in hits)

    # 4. Zero-shot algebraic analogy Top-1 & Top-5
    analogy_top1: float | None = None
    analogy_top5: float | None = None
    if hasattr(idx, "search_analogy"):
        a1 = 0
        a5 = 0
        for a in analogies:
            t0 = time.perf_counter()
            if isinstance(idx, MorphIndex):
                hits = [
                    r.text
                    for r in idx.search_analogy(
                        a["base"],
                        set_prefix=a["set_prefix"],
                        set_suffix=a["set_suffix"],
                        top_k=5,
                    )
                ]
            else:
                hits = idx.search_analogy(a["base"], a["set_prefix"], a["set_suffix"], top_k=5)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            a1 += int(hits[0] == a["expected"])
            a5 += int(a["expected"] in hits)
        analogy_top1 = round(a1 / len(analogies), 4)
        analogy_top5 = round(a5 / len(analogies), 4)
    else:
        # TF-IDF has no algebraic slot-swap operation
        analogy_top1 = 0.0
        analogy_top5 = 0.0

    mem_kb = idx.memory_bytes / 1024.0
    p50_ms = float(np.percentile(latencies_ms, 50))
    p95_ms = float(np.percentile(latencies_ms, 95))

    return {
        "memory_kb": round(mem_kb, 2),
        "morph_family_recall_at_5": round(float(np.mean(fam_recalls)), 4),
        "morph_family_root_unbind_recall_at_5": (
            round(float(np.mean(fam_root_recalls)), 4) if fam_root_recalls else None
        ),
        "typo_top1_acc": round(typo_top1 / len(typo_queries), 4),
        "typo_top5_acc": round(typo_top5 / len(typo_queries), 4),
        "code_ident_top1_acc": round(code_top1 / len(code_pairs), 4),
        "code_ident_top5_acc": round(code_top5 / len(code_pairs), 4),
        "analogy_top1_acc": analogy_top1,
        "analogy_top5_acc": analogy_top5,
        "latency_p50_ms": round(p50_ms, 3),
        "latency_p95_ms": round(p95_ms, 3),
    }


def run_benchmark(dim: int = 2048, seed: int = 0) -> dict[str, Any]:
    terms, family_specs, typo_queries, code_pairs, analogies = build_corpus()

    idx_f32 = MorphIndex(dim=dim, mode="osc", quantize_bits=None, seed=seed)
    idx_f32.add(terms)

    idx_q4 = MorphIndex(dim=dim, mode="osc", quantize_bits=4, seed=seed)
    idx_q4.add(terms)

    idx_leg = LegacyV011Index(dim=dim, seed=seed)
    idx_leg.add(terms)

    idx_tfidf = Char3GramTFIDFIndex()
    idx_tfidf.add(terms)

    results = {
        "morph_index_float32": _eval_index("morph_index_float32", idx_f32, family_specs, typo_queries, code_pairs, analogies),
        "morph_index_4bit_qfhr": _eval_index("morph_index_4bit_qfhr", idx_q4, family_specs, typo_queries, code_pairs, analogies),
        "legacy_v011_index": _eval_index("legacy_v011_index", idx_leg, family_specs, typo_queries, code_pairs, analogies),
        "char_3gram_tfidf": _eval_index("char_3gram_tfidf", idx_tfidf, family_specs, typo_queries, code_pairs, analogies),
    }
    results["morph_index_4bit_qfhr"]["compression_vs_float32"] = round(
        idx_f32.memory_bytes / max(idx_q4.memory_bytes, 1), 2
    )

    return {
        "corpus_size": len(terms),
        "dim": dim,
        "n_morph_families": len(family_specs),
        "n_typo_queries": len(typo_queries),
        "n_code_queries": len(code_pairs),
        "n_analogy_queries": len(analogies),
        "systems": results,
    }


def main() -> None:
    res = run_benchmark()
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
