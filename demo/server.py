#!/usr/bin/env python3
"""Optional local inference server for the morph-hrr interactive playground.

Exposes live Python + Rust AVX2 SIMD endpoints over stdlib http.server:
  - GET  /              -> serves demo/index.html
  - GET  /api/health    -> engine status & Rust SIMD flag
  - POST /api/surgery   -> live OSC vector composition, algebraic surgery & OMP decode
  - POST /api/roundtrip -> live float32 + float16 lossless text round-trip
  - POST /api/search    -> live 4-bit qFHRR MorphIndex search / root / analogy

Usage:
  PYTHONPATH=src python demo/server.py --port 8777
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from morph_hrr import HAS_NATIVE, MorphIndex, MorphemeTokenizer, cosine_similarity, unbind  # noqa: E402

DEMO_DIR = Path(__file__).resolve().parent
INDEX_HTML = DEMO_DIR / "index.html"

_CORPUS_TERMS = [
    "happy", "unhappy", "rehappy", "unhappily", "happiness", "happier", "happiest",
    "walk", "walking", "walked", "walker", "rewalking", "unwalked",
    "run", "running", "runner", "runnable", "rerun", "outrun",
    "connect", "connected", "connecting", "connection", "disconnected", "disconnecting",
    "reconnected", "reconnecting", "interconnect", "HTTPSConnection", "HTTPResponse",
    "HTTPServer", "WebSocketConnection", "serialize", "unserializable", "deserialization",
    "reserialized", "serialization", "compute", "recomputing", "computed", "computation",
    "quantize", "unquantizable", "quantization", "establish", "establishment",
    "disestablishment", "antidisestablishmentarianism", "agree", "disagree", "agreement",
    "disagreement", "agreeable", "nation", "national", "international", "multinational",
    "optimize", "optimization", "reoptimize", "optimizer", "configure", "reconfigure",
    "hyperconfigurable", "document", "documented", "undocumented", "underdocumented",
    "university", "language", "hospital", "chocolate", "temperature", "government",
    "different", "library", "mathematics", "elephant", "stop", "pots", "listen", "silent",
]


class EngineState:
    def __init__(self) -> None:
        self.tok = MorphemeTokenizer(dim=2048, mode="osc", backend="numpy")
        self.idx = MorphIndex(dim=2048, quantize_bits=4)
        self.idx.add_many(_CORPUS_TERMS)

    def surgery(self, payload: dict[str, Any]) -> dict[str, Any]:
        word = str(payload.get("word", "unhappy")).strip() or "unhappy"
        op = str(payload.get("op", "identity")).strip()
        arg = str(payload.get("arg", "")).strip()

        t0 = time.perf_counter()
        v_src = self.tok.word_vector(word)
        if op == "swap_prefix":
            v_out = self.tok.swap_prefix(v_src, arg)
        elif op == "swap_suffix":
            v_out = self.tok.swap_suffix(v_src, arg)
        elif op == "swap_root":
            v_out = self.tok.swap_root(v_src, arg)
        elif op == "strip_affixes":
            v_out = self.tok.strip_affixes(v_src)
        else:
            v_out = v_src

        decoded = self.tok.decode_word(v_out)
        morph = self.tok.decode_morphemes(v_out)
        v_target = self.tok.word_vector(decoded) if decoded else v_out
        cos_target = float(cosine_similarity(v_out, v_target))
        cos_src = float(cosine_similarity(v_out, v_src))

        osc = self.tok._osc_np
        assert osc is not None
        unmixed = np.asarray(osc.unmix(np.asarray(v_out, dtype=np.float32)), dtype=np.float32)
        slot_norms = {
            name: round(float(np.linalg.norm(unmixed[s:e])), 4)
            for name, (s, e) in osc.slots.items()
        }

        slot_unbind_cos: dict[str, float] = {}
        for slot_name, slot_text in (
            ("prefix", "".join(morph.prefixes)),
            ("root", morph.root),
            ("suffix", "".join(morph.suffixes)),
        ):
            if slot_text:
                role = getattr(self.tok, f"{slot_name}_role")
                rec = unbind(v_out, role)
                ref = self.tok.bytes_vector(slot_text)
                slot_unbind_cos[slot_name] = round(float(cosine_similarity(rec, ref)), 4)
            else:
                slot_unbind_cos[slot_name] = 0.0

        dt_ms = (time.perf_counter() - t0) * 1000.0
        vec_list = [round(float(x), 4) for x in np.asarray(v_out, dtype=np.float32).tolist()]
        return {
            "word": word,
            "op": op,
            "arg": arg,
            "decoded": decoded,
            "prefixes": list(morph.prefixes),
            "root": morph.root,
            "suffixes": list(morph.suffixes),
            "cos_vs_decoded": round(cos_target, 4),
            "cos_vs_source": round(cos_src, 4),
            "slot_norms": slot_norms,
            "slot_unbind_cos": slot_unbind_cos,
            "latency_ms": round(dt_ms, 3),
            "has_native": bool(HAS_NATIVE),
            "vector": vec_list,
        }

    def roundtrip(self, payload: dict[str, Any]) -> dict[str, Any]:
        text = str(payload.get("text", "Running unhappily on HTTPSConnection! 🚀 日本語"))
        t0 = time.perf_counter()
        pairs = self.tok.tokenize_lossless(text)
        mat_f32 = self.tok.encode(text, dtype="float32")
        dec_f32 = self.tok.decode(mat_f32)
        mat_f16 = self.tok.encode(text, dtype="float16")
        dec_f16 = self.tok.decode(mat_f16)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "text": text,
            "decoded": dec_f32,
            "shape": list(mat_f32.shape),
            "exact_f32": dec_f32 == text,
            "exact_f16": dec_f16 == text,
            "tokens": [{"ws": ws, "tok": t} for ws, t in pairs],
            "latency_ms": round(dt_ms, 3),
            "has_native": bool(HAS_NATIVE),
        }

    def search(self, payload: dict[str, Any]) -> dict[str, Any]:
        query = str(payload.get("query", "unserializble")).strip()
        mode = str(payload.get("mode", "search")).strip()
        top_k = max(1, min(10, int(payload.get("top_k", 5))))
        t0 = time.perf_counter()
        if mode == "root":
            hits = self.idx.search_by_root(query, top_k=top_k)
        elif mode == "analogy":
            hits = self.idx.search_analogy(
                query,
                set_prefix=payload.get("set_prefix"),
                set_suffix=payload.get("set_suffix"),
                top_k=top_k,
            )
        else:
            hits = self.idx.search(query, top_k=top_k)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "query": query,
            "mode": mode,
            "results": [{"text": h.text, "score": round(float(h.score), 4)} for h in hits],
            "latency_ms": round(dt_ms, 3),
            "quantize_bits": 4,
            "has_native": bool(HAS_NATIVE),
        }


def make_handler(state: EngineState) -> type[BaseHTTPRequestHandler]:
    class DemoHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, data: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                if not INDEX_HTML.exists():
                    self._send_json({"error": "index.html not found"}, status=HTTPStatus.NOT_FOUND)
                    return
                raw = INDEX_HTML.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if path == "/api/health":
                self._send_json({
                    "ok": True,
                    "has_native": bool(HAS_NATIVE),
                    "mode": "osc",
                    "dim": 2048,
                    "corpus_terms": len(_CORPUS_TERMS),
                })
                return
            self._send_json({"error": "not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError as exc:
                self._send_json({"error": f"invalid json: {exc}"}, status=HTTPStatus.BAD_REQUEST)
                return
            if path == "/api/surgery":
                self._send_json(state.surgery(payload))
            elif path == "/api/roundtrip":
                self._send_json(state.roundtrip(payload))
            elif path == "/api/search":
                self._send_json(state.search(payload))
            else:
                self._send_json({"error": "not found"}, status=HTTPStatus.NOT_FOUND)

    return DemoHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="morph-hrr interactive demo server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8777)
    args = parser.parse_args()

    state = EngineState()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"morph-hrr demo server listening on http://{args.host}:{args.port} (HAS_NATIVE={HAS_NATIVE})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
