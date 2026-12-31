"""Command-line interface for ``morph-hrr``.

Subcommands:
- ``morph-hrr segment <words...>``: Morphological & morphophonological analysis.
- ``morph-hrr similarity <word1> <word2> [--mode ...] [--dim 2048]``: Full & per-slot cosine similarity.
- ``morph-hrr roundtrip <text> [--dim 2048]``: Lossless encode -> decode verification & throughput.
- ``morph-hrr surgery <word> [--set-prefix X] [--set-suffix Y] [--strip]``: Algebraic vector surgery.
- ``morph-hrr index <path> [--out .morph_index.npz] [--bits 4|32] [--dim 2048] [--max-files 2000]``:
  Zero-GPU 4-bit quantized codebase & document indexing.
- ``morph-hrr find <query> [--index .morph_index.npz] [--top-k 10] [--by-root] ...``:
  Instant typo-tolerant, root, affix, and analogy search over an index.
"""
from __future__ import annotations

import argparse
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ._native import HAS_NATIVE
from .index import MorphIndex, _normalize_rows, _pack_q4, _split_identifier_or_text
from .morphemes import analyze, segment
from .tokenizer import MorphemeTokenizer

_SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        "node_modules",
        "target",
        "__pycache__",
        ".venv",
        "dist",
        "build",
    }
)

_INDEX_EXTS: frozenset[str] = frozenset(
    {
        ".py",
        ".rs",
        ".js",
        ".ts",
        ".tsx",
        ".go",
        ".c",
        ".cpp",
        ".h",
        ".md",
        ".txt",
        ".lean",
        ".toml",
    }
)

_DOC_EXTS: frozenset[str] = frozenset({".md", ".txt"})

_C_STYLE_EXTS: frozenset[str] = frozenset({".js", ".ts", ".tsx", ".c", ".cpp", ".h"})

_SYMBOL_PATTERNS_COMMON: tuple[re.Pattern[str], ...] = (
    re.compile(r"^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)"),
    re.compile(r"^\s*class\s+([A-Za-z_]\w*)"),
    re.compile(
        r'^\s*(?:pub(?:\([^)]*\))?\s+)?(?:unsafe\s+)?(?:extern\s+"[^"]+"\s+)?'
        r"(?:async\s+)?(?:fn|struct|enum|trait|type|mod|macro_rules!)\s+([A-Za-z_]\w*)"
    ),
    re.compile(
        r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?"
        r"(?:function\*?\s+|interface\s+|type\s+|enum\s+)([A-Za-z_$][\w$]*)"
    ),
    re.compile(r"^\s*func\s+(?:\([^)]*\)\s*)?([A-Za-z_]\w*)"),
    re.compile(
        r"^\s*(?:private\s+|protected\s+)?(?:theorem|lemma|abbrev|structure|inductive|axiom|opaque)\s+"
        r"([A-Za-z_][\w'.]*)"
    ),
)
_C_METHOD_PATTERN = re.compile(
    r"^\s*(?:public|private|protected|static|async|\s)*(?:[A-Za-z_][\w<>\[\],\s]*\s+)?"
    r"([A-Za-z_]\w*)\s*\([^;]*\)\s*(?::\s*[^\{]+)?\{"
)
_HEADING_RE = re.compile(r"^\s*#{1,6}\s+(.+?)\s*#*\s*$")
_TOKEN_ID_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")
_CONTROL_KEYWORDS: frozenset[str] = frozenset(
    {
        "if",
        "else",
        "elif",
        "for",
        "while",
        "switch",
        "catch",
        "match",
        "return",
        "sizeof",
        "typeof",
        "fn",
        "def",
        "class",
    }
)
_STOP_TOKENS: frozenset[str] = frozenset(
    {
        "self",
        "true",
        "false",
        "none",
        "null",
        "this",
        "that",
        "with",
        "from",
        "import",
        "return",
        "else",
        "elif",
        "pass",
        "raise",
        "assert",
        "async",
        "await",
        "yield",
        "break",
        "continue",
        "while",
        "match",
        "case",
        "impl",
        "trait",
        "struct",
        "enum",
        "const",
        "static",
        "public",
        "private",
        "protected",
        "export",
        "default",
        "function",
        "interface",
        "typeof",
        "sizeof",
        "typedef",
        "void",
        "bool",
        "string",
        "then",
        "when",
        "where",
        "which",
        "they",
        "them",
        "their",
        "there",
        "these",
        "those",
        "have",
        "been",
        "will",
        "were",
        "what",
        "into",
        "over",
        "under",
        "after",
        "before",
        "about",
        "using",
        "must",
        "should",
        "could",
        "would",
        "does",
        "here",
        "just",
        "like",
        "only",
        "also",
        "more",
        "most",
        "some",
        "such",
        "each",
        "every",
        "both",
        "same",
        "other",
        "than",
        "first",
        "last",
        "next",
        "prev",
        "very",
        "well",
        "even",
        "unsafe",
        "extern",
        "crate",
        "super",
        "mut",
        "pub",
        "let",
        "var",
        "func",
        "type",
        "theorem",
        "lemma",
        "class",
        "def",
        "args",
        "kwargs",
        "print",
        "isinstance",
        "getattr",
        "setattr",
        "hasattr",
        "enumerate",
        "range",
        "tuple",
        "list",
        "dict",
        "float32",
        "float16",
        "float64",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "usize",
    }
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="morph-hrr",
        description="Compositional hyperdimensional morphological tokenizer & CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # segment
    p_seg = sub.add_parser(
        "segment",
        help="Analyze words or code identifiers into prefixes, canonical root, suffixes, and edits.",
    )
    p_seg.add_argument("words", nargs="+", help="Words or code identifiers to analyze.")
    p_seg.add_argument(
        "--no-recursive",
        action="store_true",
        help="Only strip one outer layer of affixes.",
    )
    p_seg.add_argument(
        "--no-morphophonology",
        action="store_true",
        help="Disable stem restoration (undoubling, i->y, silent-e).",
    )

    # similarity
    p_sim = sub.add_parser(
        "similarity",
        help="Compute full-vector and per-slot (prefix/root/suffix) cosine similarity.",
    )
    p_sim.add_argument("word1", help="First word or identifier.")
    p_sim.add_argument("word2", help="Second word or identifier.")
    p_sim.add_argument(
        "--mode",
        choices=("osc", "hrr", "ghrr", "qfhr"),
        default="osc",
        help="Vector composition mode (default: osc).",
    )
    p_sim.add_argument("--dim", type=int, default=2048, help="Vector dimension (default: 2048).")
    p_sim.add_argument("--seed", type=int, default=0, help="Deterministic seed (default: 0).")
    p_sim.add_argument(
        "--backend",
        choices=("auto", "numpy", "torch", "mlx"),
        default="auto",
        help="Tensor backend (default: auto).",
    )

    # roundtrip
    p_rt = sub.add_parser(
        "roundtrip",
        help="Encode text into dense OSC vectors, decode back, and report throughput.",
    )
    p_rt.add_argument("text", help="Input text string to encode and decode.")
    p_rt.add_argument("--dim", type=int, default=2048, help="Vector dimension (default: 2048).")
    p_rt.add_argument("--seed", type=int, default=0, help="Deterministic seed (default: 0).")
    p_rt.add_argument(
        "--dtype",
        choices=("float32", "float16"),
        default="float32",
        help="Encoded tensor dtype (default: float32).",
    )
    p_rt.add_argument(
        "--backend",
        choices=("auto", "numpy", "torch", "mlx"),
        default="auto",
        help="Tensor backend (default: auto).",
    )

    # surgery
    p_surg = sub.add_parser(
        "surgery",
        help="Perform algebraic slot surgery on a word vector and decode the resulting vector.",
    )
    p_surg.add_argument("word", help="Base word to encode and manipulate.")
    p_surg.add_argument("--set-prefix", default=None, help="Replace prefix slot with this string.")
    p_surg.add_argument("--set-suffix", default=None, help="Replace suffix slot with this string.")
    p_surg.add_argument("--set-root", default=None, help="Replace root slot with this string.")
    p_surg.add_argument(
        "--strip",
        action="store_true",
        help="Strip all affixes (keep root slot only).",
    )
    p_surg.add_argument("--dim", type=int, default=2048, help="Vector dimension (default: 2048).")
    p_surg.add_argument("--seed", type=int, default=0, help="Deterministic seed (default: 0).")
    p_surg.add_argument(
        "--backend",
        choices=("auto", "numpy", "torch", "mlx"),
        default="auto",
        help="Tensor backend (default: auto).",
    )

    # index
    p_idx = sub.add_parser(
        "index",
        help="Index a codebase or file into a compact 4-bit MorphIndex (.npz).",
    )
    p_idx.add_argument("path", help="Directory or file path to index.")
    p_idx.add_argument(
        "--out",
        default=".morph_index.npz",
        help="Output .npz path (default: .morph_index.npz).",
    )
    p_idx.add_argument(
        "--bits",
        type=int,
        choices=(4, 32),
        default=4,
        help="Vector quantization bits: 4 (q4 packed) or 32 (float32) (default: 4).",
    )
    p_idx.add_argument("--dim", type=int, default=2048, help="Vector dimension (default: 2048).")
    p_idx.add_argument(
        "--max-files",
        type=int,
        default=2000,
        help="Maximum number of files to scan (default: 2000).",
    )

    # find
    p_find = sub.add_parser(
        "find",
        help="Search an indexed codebase (.npz) with typo, root, affix, or analogy queries.",
    )
    p_find.add_argument("query", nargs="?", default="", help="Search query or base symbol.")
    p_find.add_argument(
        "--index",
        default=".morph_index.npz",
        help="Path to .morph_index.npz (default: .morph_index.npz).",
    )
    p_find.add_argument("--top-k", type=int, default=10, help="Number of results (default: 10).")
    p_find.add_argument(
        "--by-root",
        action="store_true",
        help="Search by morphological root subspace (search_by_root).",
    )
    p_find.add_argument("--prefix", default=None, help="Filter/search by prefix slot.")
    p_find.add_argument("--suffix", default=None, help="Filter/search by suffix slot.")
    p_find.add_argument(
        "--analogy-prefix",
        default=None,
        help="Swap prefix on query and search nearest matches (search_analogy).",
    )
    p_find.add_argument(
        "--analogy-suffix",
        default=None,
        help="Swap suffix on query and search nearest matches (search_analogy).",
    )

    return parser


def _cmd_segment(args: argparse.Namespace) -> int:
    recursive = not args.no_recursive
    morpho = not args.no_morphophonology
    for w in args.words:
        a = analyze(w, recursive=recursive, morphophonology=morpho)
        pref = " + ".join(a.prefixes) if a.prefixes else "-"
        suf = " + ".join(a.suffixes) if a.suffixes else "-"
        edits = ", ".join(a.edits) if a.edits else "none"
        print(
            f"{a.surface!r}  [{a.kind}]  prefixes=({pref})  root={a.root!r}  "
            f"suffixes=({suf})  edits=[{edits}]"
        )
        if a.subwords:
            for idx, sw in enumerate(a.subwords):
                sp = " + ".join(sw.prefixes) if sw.prefixes else "-"
                ss = " + ".join(sw.suffixes) if sw.suffixes else "-"
                se = ", ".join(sw.edits) if sw.edits else "none"
                print(
                    f"  subword[{idx}] {sw.surface!r}: prefixes=({sp})  "
                    f"root={sw.root!r}  suffixes=({ss})  edits=[{se}]"
                )
    return 0


def _cmd_similarity(args: argparse.Namespace) -> int:
    tok = MorphemeTokenizer(
        dim=args.dim,
        seed=args.seed,
        mode=args.mode,
        backend=args.backend,
    )
    sims = tok.slot_similarities(args.word1, args.word2)
    a1 = tok.analyze(args.word1)
    a2 = tok.analyze(args.word2)
    print(f"mode={tok.mode}  dim={tok.dim}  backend={tok.backend}")
    print(f"  {args.word1!r} -> prefixes={a1.prefixes}, root={a1.root!r}, suffixes={a1.suffixes}")
    print(f"  {args.word2!r} -> prefixes={a2.prefixes}, root={a2.root!r}, suffixes={a2.suffixes}")
    print(f"  full   : {sims['full']:+.4f}")
    print(f"  prefix : {sims['prefix']:+.4f}")
    print(f"  root   : {sims['root']:+.4f}")
    print(f"  suffix : {sims['suffix']:+.4f}")
    return 0


def _cmd_roundtrip(args: argparse.Namespace) -> int:
    tok = MorphemeTokenizer(
        dim=args.dim,
        seed=args.seed,
        mode="osc",
        backend=args.backend,
        dtype=args.dtype,
    )
    text = args.text
    raw_bytes = len(text.encode("utf-8"))

    t0 = time.perf_counter()
    encoded = tok.encode(text, dtype=args.dtype)
    t1 = time.perf_counter()
    decoded = tok.decode(encoded)
    t2 = time.perf_counter()

    n_tokens = int(encoded.shape[0])
    enc_ms = (t1 - t0) * 1000.0
    dec_ms = (t2 - t1) * 1000.0
    bytes_per_tok = (raw_bytes / n_tokens) if n_tokens > 0 else 0.0
    tok_per_s = (n_tokens / max(t1 - t0, 1e-9)) if n_tokens > 0 else 0.0
    exact = decoded == text

    print(f"exact_match : {exact}")
    print(f"tokens      : {n_tokens}")
    print(f"utf8_bytes  : {raw_bytes}")
    print(f"bytes/token : {bytes_per_tok:.2f}")
    print(f"encode_ms   : {enc_ms:.3f} ms ({tok_per_s:,.0f} tok/s)")
    print(f"decode_ms   : {dec_ms:.3f} ms")
    if not exact:
        print(f"expected    : {text!r}", file=sys.stderr)
        print(f"decoded     : {decoded!r}", file=sys.stderr)
        return 1
    return 0


def _cmd_surgery(args: argparse.Namespace) -> int:
    tok = MorphemeTokenizer(
        dim=args.dim,
        seed=args.seed,
        mode="osc",
        backend=args.backend,
    )
    vec = tok.word_vector(args.word)
    before = tok.decode_morphemes(vec)

    if args.strip:
        vec = tok.strip_affixes(vec)
    if args.set_prefix is not None:
        vec = tok.swap_prefix(vec, args.set_prefix)
    if args.set_suffix is not None:
        vec = tok.swap_suffix(vec, args.set_suffix)
    if args.set_root is not None:
        vec = tok.swap_root(vec, args.set_root)

    after_word = tok.decode_word(vec)
    after_morph = tok.decode_morphemes(vec)
    print(
        f"before : {args.word!r} -> prefixes={before.prefixes}, root={before.root!r}, suffixes={before.suffixes}"
    )
    print(
        f"after  : {after_word!r} -> prefixes={after_morph.prefixes}, "
        f"root={after_morph.root!r}, suffixes={after_morph.suffixes}"
    )
    return 0


def _is_binary_file(path: Path) -> bool:
    try:
        with path.open("rb") as f:
            chunk = f.read(4096)
        return b"\x00" in chunk
    except OSError:
        return True


def _collect_source_files(target: Path, max_files: int) -> list[Path]:
    if target.is_file():
        return [] if _is_binary_file(target) else [target]
    if not target.exists():
        raise FileNotFoundError(f"Path not found: {target}")

    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(target):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
        for fn in sorted(filenames):
            p = Path(dirpath) / fn
            if p.suffix.lower() not in _INDEX_EXTS:
                continue
            if _is_binary_file(p):
                continue
            files.append(p)
            if len(files) >= max_files:
                return files
    return files


def _extract_code_and_doc_items(
    root: Path, files: Sequence[Path]
) -> tuple[list[str], list[dict[str, Any]]]:
    items: list[str] = []
    metas: list[dict[str, Any]] = []
    seen_symbols: set[tuple[str, str]] = set()
    seen_tokens: set[str] = set()
    base_root = root.parent if root.is_file() else root
    is_small_corpus = len(files) <= 15

    for f in files:
        try:
            rel = str(f.relative_to(base_root))
        except ValueError:
            rel = f.name
        is_doc = f.suffix.lower() in _DOC_EXTS
        try:
            text = f.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue

        for lineno, line in enumerate(text.splitlines(), start=1):
            trimmed = line.strip()
            if not trimmed:
                continue
            snippet = trimmed[:120]

            if is_doc:
                hm = _HEADING_RE.match(line)
                if hm:
                    heading = hm.group(1).strip()
                    if heading:
                        items.append(heading)
                        metas.append(
                            {
                                "file": rel,
                                "line": lineno,
                                "kind": "heading",
                                "snippet": snippet,
                            }
                        )
                        seen_tokens.add(heading.lower())
                        continue

            ext = f.suffix.lower()
            patterns = (
                (*_SYMBOL_PATTERNS_COMMON, _C_METHOD_PATTERN)
                if ext in _C_STYLE_EXTS
                else _SYMBOL_PATTERNS_COMMON
            )
            matched_sym = False
            for pat in patterns:
                sm = pat.match(line)
                if sm:
                    sym = sm.group(1)
                    if sym and sym.lower() not in _CONTROL_KEYWORDS:
                        key = (sym, rel)
                        if key not in seen_symbols:
                            seen_symbols.add(key)
                            items.append(sym)
                            metas.append(
                                {
                                    "file": rel,
                                    "line": lineno,
                                    "kind": "symbol",
                                    "snippet": snippet,
                                }
                            )
                        seen_tokens.add(sym.lower())
                        matched_sym = True
                        break
            if matched_sym:
                continue

            if not is_doc and trimmed.startswith(("#", "//", "--", "/*")):
                continue

            for m in _TOKEN_ID_RE.finditer(line):
                tok = m.group(0).strip("_")
                min_len = 3 if is_small_corpus else 5
                if len(tok) < min_len or len(tok) > 48:
                    continue
                low = tok.lower()
                if low in _STOP_TOKENS or low in seen_tokens:
                    continue
                has_struct = ("_" in tok) or (
                    any(c.isupper() for c in tok[1:]) and any(c.islower() for c in tok)
                )
                if not is_small_corpus:
                    if not has_struct and len(tok) < 8:
                        continue
                    # Skip noisy long digit/hex-suffixed test tokens unless symbol
                    if sum(c.isdigit() for c in tok) > 3:
                        continue
                seen_tokens.add(low)
                items.append(tok)
                metas.append(
                    {
                        "file": rel,
                        "line": lineno,
                        "kind": "token",
                        "snippet": snippet,
                    }
                )

    return items, metas


def _batched_add_to_index(
    idx: MorphIndex,
    items: list[str],
    metadata: list[dict[str, Any]],
) -> None:
    """Populate ``MorphIndex`` using batched FFTs (bit-equivalent to ``idx.add``)."""
    if not items:
        return
    enc = idx._encoder
    word_cache: dict[str, np.ndarray | None] = {}
    all_toks: list[str] = []
    item_tok_lists: list[list[str]] = []

    for it in items:
        toks = _split_identifier_or_text(it)
        key_toks = toks if toks else [it]
        item_tok_lists.append(key_toks)
        for t in key_toks:
            if t not in word_cache:
                word_cache[t] = None
                all_toks.append(t)

    segs: list[tuple[str, str, str]] = []
    unique_roots: dict[str, np.ndarray | None] = {}
    unique_prefixes: dict[str, np.ndarray | None] = {}
    unique_suffixes: dict[str, np.ndarray | None] = {}
    missing_grams: set[str] = set()

    for t in all_toks:
        p, r, s = segment(t)
        if not p and not r and not s:
            r = t
        segs.append((p, r, s))
        if p and p not in unique_prefixes:
            unique_prefixes[p] = None
        if s and s not in unique_suffixes:
            unique_suffixes[s] = None
        if r and r not in unique_roots:
            unique_roots[r] = None
            low = r.lower()
            if len(low) > 2:
                padded = f"^{low}$"
                for n in (2, 3):
                    if len(padded) >= n:
                        for i in range(len(padded) - n + 1):
                            g = padded[i : i + n]
                            if g not in enc._ngram_fft_cache:
                                missing_grams.add(g)

    if missing_grams:
        g_list = list(missing_grams)
        half = enc.dim // 2
        spec_g = np.ones((len(g_list), enc.dim), dtype=np.complex128)
        for gi, g in enumerate(g_list):
            rng = np.random.default_rng(enc.seed + 50_000 + enc._stable_hash(g))
            spec_g[gi, 0] = float(rng.choice((-1.0, 1.0)))
            if enc.dim % 2 == 0:
                if half > 1:
                    phases = rng.uniform(0.0, 2.0 * np.pi, half - 1)
                    c = np.exp(1j * phases)
                    spec_g[gi, 1:half] = c
                    spec_g[gi, half + 1 :] = np.conj(c[::-1])
                if half >= 1:
                    spec_g[gi, half] = float(rng.choice((-1.0, 1.0)))
            else:
                if half >= 1:
                    phases = rng.uniform(0.0, 2.0 * np.pi, half)
                    c = np.exp(1j * phases)
                    spec_g[gi, 1 : half + 1] = c
                    spec_g[gi, half + 1 :] = np.conj(c[::-1])
        vecs_g = np.fft.ifft(spec_g, axis=-1).real.astype(np.float32)
        vecs_g /= np.maximum(np.linalg.norm(vecs_g, axis=-1, keepdims=True), 1e-8)
        ffts_g = np.fft.rfft(vecs_g, axis=-1)
        for gi, g in enumerate(g_list):
            if len(enc._ngram_fft_cache) < 32768:
                enc._ngram_fft_cache[g] = ffts_g[gi]

    root_list = list(unique_roots.keys())
    if root_list:
        combined_roots = np.zeros((len(root_list), enc.n_bins), dtype=np.complex128)
        need_norm_idx: list[int] = []
        for ri, r in enumerate(root_list):
            low = r.lower()
            raw = low.encode("utf-8", errors="replace")
            exact = enc.byte_ffts[raw[0]].copy()
            for pos, b in enumerate(raw[1:], start=1):
                exact *= np.roll(enc.byte_ffts[b], pos)
            if len(low) <= 2:
                unique_roots[r] = exact
            else:
                padded = f"^{low}$"
                grams = [
                    padded[i : i + n]
                    for n in (2, 3)
                    if len(padded) >= n
                    for i in range(len(padded) - n + 1)
                ]
                if not grams:
                    unique_roots[r] = exact
                else:
                    gram_sum = np.zeros(enc.n_bins, dtype=np.complex128)
                    for g in grams:
                        gram_sum += enc._ngram_fft(g)
                    gram_sum /= math.sqrt(len(grams))
                    combined_roots[ri] = 0.35 * exact + 0.65 * gram_sum
                    need_norm_idx.append(ri)
        if need_norm_idx:
            sub_v = np.fft.irfft(combined_roots[need_norm_idx], n=enc.dim, axis=-1).astype(
                np.float32
            )
            sub_v /= np.maximum(np.linalg.norm(sub_v, axis=-1, keepdims=True), 1e-8)
            sub_f = np.fft.rfft(sub_v, axis=-1)
            for k, ri in enumerate(need_norm_idx):
                unique_roots[root_list[ri]] = sub_f[k]

    for p in unique_prefixes:
        unique_prefixes[p] = enc.filler_fft(p, typo_tolerant=False)
    for s in unique_suffixes:
        unique_suffixes[s] = enc.filler_fft(s, typo_tolerant=False)

    p_role = enc.prefix_role_fft * (enc.osc_masks["prefix"] if enc.mode == "osc" else 1.0)
    r_role = enc.root_role_fft * (enc.osc_masks["root"] if enc.mode == "osc" else 1.0)
    s_role = enc.suffix_role_fft * (enc.osc_masks["suffix"] if enc.mode == "osc" else 1.0)

    spec_mat = np.zeros((len(all_toks), enc.n_bins), dtype=np.complex128)
    for i, (p, r, s) in enumerate(segs):
        if p:
            spec_mat[i] += p_role * unique_prefixes[p]  # type: ignore[operator]
        if r:
            spec_mat[i] += r_role * unique_roots[r]  # type: ignore[operator]
        if s:
            spec_mat[i] += s_role * unique_suffixes[s]  # type: ignore[operator]

    word_vecs = np.fft.irfft(spec_mat, n=enc.dim, axis=-1).astype(np.float32)
    norms = np.linalg.norm(word_vecs, axis=-1, keepdims=True)
    word_vecs /= np.maximum(norms, 1e-8)
    for i, t in enumerate(all_toks):
        word_cache[t] = word_vecs[i]

    vecs = np.empty((len(items), enc.dim), dtype=np.float32)
    for i, toks in enumerate(item_tok_lists):
        if len(toks) == 1:
            vecs[i] = word_cache[toks[0]]  # type: ignore[assignment]
        else:
            acc = word_cache[toks[0]].copy()  # type: ignore[union-attr]
            for t in toks[1:]:
                acc += word_cache[t]  # type: ignore[operator]
            vecs[i] = acc
    vecs = _normalize_rows(vecs)

    idx.items.extend(items)
    idx.metadata.extend(metadata)
    if idx.quantize_bits == 4:
        packed_new = _pack_q4(vecs)
        idx._packed = (
            packed_new
            if idx._packed is None
            else np.concatenate([idx._packed, packed_new], axis=0)
        )
    else:
        store_dtype = np.float16 if idx.quantize_bits == 16 else np.float32
        vecs_typed = vecs.astype(store_dtype)
        idx._vectors = (
            vecs_typed
            if idx._vectors is None
            else np.concatenate([idx._vectors, vecs_typed], axis=0)
        )


def _cmd_index(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    target = Path(args.path).resolve()
    files = _collect_source_files(target, max_files=max(1, int(args.max_files)))
    items, metas = _extract_code_and_doc_items(target, files)

    idx = MorphIndex(dim=int(args.dim), mode="osc", quantize_bits=int(args.bits), seed=0)
    _batched_add_to_index(idx, items, metas)
    out_path = idx.save(args.out)
    elapsed = time.perf_counter() - t0

    disk_kb = out_path.stat().st_size / 1024.0
    vec_kb = idx.memory_bytes / 1024.0
    f32_kb = (len(idx) * idx.dim * 4) / 1024.0
    ratio = f32_kb / max(vec_kb, 1e-6) if len(idx) > 0 else 1.0

    n_sym = sum(1 for m in metas if m["kind"] == "symbol")
    n_head = sum(1 for m in metas if m["kind"] == "heading")
    n_tok = sum(1 for m in metas if m["kind"] == "token")

    print(f"Indexed {len(idx)} entries ({n_sym} symbols, {n_head} headings, {n_tok} tokens)")
    print(f"files_scanned : {len(files)}")
    print(f"output        : {out_path}")
    print(
        f"index_size    : {disk_kb:.1f} KB on disk | {vec_kb:.1f} KB vectors "
        f"(vs {f32_kb:.1f} KB float32, {ratio:.1f}x smaller)"
    )
    print(f"build_time    : {elapsed:.3f} s")
    print(f"rust_simd     : {'ACTIVE (HAS_NATIVE=True)' if HAS_NATIVE else 'numpy fallback (HAS_NATIVE=False)'}")
    return 0


def _cmd_find(args: argparse.Namespace) -> int:
    has_affix = bool(args.prefix or args.suffix)
    has_analogy = bool(args.analogy_prefix or args.analogy_suffix)
    query = (args.query or "").strip()

    if not query and not has_affix:
        print("Error: query is required unless --prefix or --suffix is specified.", file=sys.stderr)
        return 2

    idx = MorphIndex.load(args.index)

    t0 = time.perf_counter()
    if has_affix:
        mode_label = f"affix(prefix={args.prefix!r}, suffix={args.suffix!r})"
        hits = idx.search_by_affix(
            prefix=args.prefix,
            suffix=args.suffix,
            top_k=int(args.top_k),
        )
    elif has_analogy:
        mode_label = (
            f"analogy(base={query!r}, prefix={args.analogy_prefix!r}, "
            f"suffix={args.analogy_suffix!r})"
        )
        hits = idx.search_analogy(
            query,
            set_prefix=args.analogy_prefix,
            set_suffix=args.analogy_suffix,
            top_k=int(args.top_k),
        )
    elif args.by_root:
        mode_label = f"by_root({query!r})"
        hits = idx.search_by_root(query, top_k=int(args.top_k))
    else:
        mode_label = f"search({query!r})"
        hits = idx.search(query, top_k=int(args.top_k))
    latency_ms = (time.perf_counter() - t0) * 1000.0

    print(
        f"Query {mode_label} | {len(idx)} entries | bits={idx.quantize_bits or 32} | "
        f"latency={latency_ms:.2f} ms"
    )
    if not hits:
        print("  (no results)")
        return 0

    for rank, r in enumerate(hits, start=1):
        meta = r.metadata or {}
        rel_file = meta.get("file", "-")
        line_no = meta.get("line", "-")
        kind = meta.get("kind", "-")
        snippet = meta.get("snippet", "")
        loc = f"{rel_file}:{line_no}" if rel_file != "-" else "-"
        print(f"  {rank:2d}. {r.score:+.4f}  {r.text:<28s}  [{kind:<7s}]  {loc}  | {snippet}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``morph-hrr`` CLI."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "segment":
        return _cmd_segment(args)
    if args.command == "similarity":
        return _cmd_similarity(args)
    if args.command == "roundtrip":
        return _cmd_roundtrip(args)
    if args.command == "surgery":
        return _cmd_surgery(args)
    if args.command == "index":
        return _cmd_index(args)
    if args.command == "find":
        return _cmd_find(args)
    parser.error(f"Unknown command {args.command!r}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
