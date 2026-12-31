"""Command-line interface for ``morph-hrr``.

Subcommands:
- ``morph-hrr segment <words...>``: Morphological & morphophonological analysis.
- ``morph-hrr similarity <word1> <word2> [--mode ...] [--dim 2048]``: Full & per-slot cosine similarity.
- ``morph-hrr roundtrip <text> [--dim 2048]``: Lossless encode -> decode verification & throughput.
- ``morph-hrr surgery <word> [--set-prefix X] [--set-suffix Y] [--strip]``: Algebraic vector surgery.
"""
from __future__ import annotations

import argparse
import sys
import time
from typing import Sequence

from .morphemes import analyze
from .tokenizer import MorphemeTokenizer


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
    parser.error(f"Unknown command {args.command!r}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
