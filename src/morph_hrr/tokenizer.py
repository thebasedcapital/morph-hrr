"""Lossless multi-backend compositional morpheme tokenizer.

Supports four hyperdimensional vector modes across ``numpy``, ``torch``, and ``mlx``:
- ``"osc"`` (default): Orthogonal Subspace Carving + shift-equivariant RFF byte codec +
  Klartag-Hadamard mixing. Enables 100% exact lossless ``decode(encode(text)) == text``,
  cos = 1.0 role unbinding, and exact algebraic word surgery (``swap_prefix``,
  ``swap_suffix``, ``swap_root``, ``strip_affixes``).
- ``"hrr"``: Upgraded unitary rfft/irfft circular convolution with non-commutative
  shift-binding over bytes.
- ``"ghrr"``: Non-commutative SU(2) quaternion block binding.
- ``"qfhr"``: 4-bit quantized-phase FHRR codec.
"""
from __future__ import annotations

import re
from typing import Any, Iterator, Sequence

import numpy as np

from .backends import (
    _ensure_backend,
    from_numpy,
    l2_normalize,
    resolve_backend,
    roll_last,
    to_numpy,
)
from .ghrr import (
    ghrr_bind,
    ghrr_encode_bytes,
    ghrr_make_codebook,
    ghrr_make_unitary,
    ghrr_unbind,
)
from .hrr import (
    bind as hrr_bind,
    bundle as hrr_bundle,
    cosine_similarity,
    make_orthogonal_bank,
    make_unitary,
    normalize as hrr_normalize,
    unbind as hrr_unbind,
)
from .morphemes import (
    DefaultSegmenter,
    MorphemeAnalysis,
    Segmenter,
    _NUMBER_RE,
    _PREFIXES_BY_LEN,
    _SUFFIXES_BY_LEN,
    _is_code_identifier,
    reconstruct_surface,
)
from .osc import OSCEngine
from .qfhr import QFHRRCodec

_VALID_MODES = ("osc", "hrr", "ghrr", "qfhr")

# Lossless tokenizer regex: optional leading whitespace + single token.
# Captures identifiers/words (including snake_case & kebab-case), numbers,
# runs of non-ASCII word characters, or single punctuation/symbol characters.
_LOSSLESS_PAIR_RE = re.compile(
    r"([ \t\r\n\v\f]*)"
    r"([A-Za-z0-9]+(?:[_-][A-Za-z0-9]+)*"
    r"|\d+(?:\.\d+)?"
    r"|[^\sA-Za-z0-9_\-\x00-\x7f]+"
    r"|\S)"
)

_EDIT_OP_TO_ID = {
    "drop_e": 1,
    "y_to_i": 2,
    "y_to_ie": 3,
    "undouble": 4,
}
_ID_TO_EDIT_OP = {v: k for k, v in _EDIT_OP_TO_ID.items()}

_WS_SPECIAL = {
    "": 0,
    " ": 1,
    "\n": 2,
}
_ID_TO_WS_SPECIAL = {v: k for k, v in _WS_SPECIAL.items()}


def _detect_case_id(tok: str) -> int:
    if not tok or not any(c.isalpha() for c in tok):
        return 0
    if tok.islower():
        return 0
    if len(tok) == 1 and tok.isupper():
        return 1
    if tok[0].isupper() and tok[1:].islower() and tok.isalpha():
        return 1
    if tok.isupper() and tok.isalpha():
        return 2
    return 3


def _apply_case_id(s: str, case_id: int) -> str:
    if case_id == 0:
        return s.lower()
    if case_id == 1:
        return s[:1].upper() + s[1:].lower()
    if case_id == 2:
        return s.upper()
    return s


def _split_packed_prefixes(prefix_str: str) -> tuple[str, ...]:
    if not prefix_str:
        return ()
    out: list[str] = []
    cur = prefix_str
    while cur:
        matched = False
        for p in _PREFIXES_BY_LEN:
            if cur.startswith(p):
                out.append(p)
                cur = cur[len(p) :]
                matched = True
                break
        if not matched:
            out.append(cur)
            break
    return tuple(out)


def _split_packed_suffixes(suffix_str: str) -> tuple[str, ...]:
    if not suffix_str:
        return ()
    rev: list[str] = []
    cur = suffix_str
    while cur:
        matched = False
        for s in _SUFFIXES_BY_LEN:
            if cur.endswith(s):
                rev.append(s)
                cur = cur[: len(cur) - len(s)]
                matched = True
                break
        if not matched:
            rev.append(cur)
            break
    return tuple(reversed(rev))


def _encode_edits_compact(edits: tuple[str, ...]) -> bytes | None:
    """Pack morphophonological edit tags into compact 1-byte-per-edit format."""
    if not edits:
        return b""
    if len(edits) > 15:
        return None
    buf = bytearray([len(edits)])
    for tag in edits:
        if "@" in tag:
            op_raw, idx_s = tag.rsplit("@", 1)
            if not idx_s.isdigit():
                return None
            suf_idx = int(idx_s)
        else:
            op_raw, suf_idx = tag, 0
        op_name = op_raw.split(":", 1)[0]
        op_id = _EDIT_OP_TO_ID.get(op_name)
        if op_id is None or suf_idx < 0 or suf_idx > 31:
            return None
        buf.append(((op_id & 0x07) << 5) | (suf_idx & 0x1F))
    return bytes(buf)


def _decode_edits_compact(raw: bytes, root: str) -> tuple[tuple[str, ...], int]:
    """Decode compact edit bytes; returns ``(edits_tuple, bytes_consumed)``."""
    if not raw:
        return (), 0
    count = raw[0]
    if len(raw) < 1 + count:
        return (), 1
    out: list[str] = []
    for b in raw[1 : 1 + count]:
        op_id = (b >> 5) & 0x07
        suf_idx = b & 0x1F
        op_name = _ID_TO_EDIT_OP.get(op_id)
        if op_name is None:
            continue
        if op_name == "undouble":
            ch = root[-1] if root else ""
            out.append(f"undouble:{ch}@{suf_idx}")
        else:
            out.append(f"{op_name}@{suf_idx}")
    return tuple(out), 1 + count


def tokenize_lossless(text: str) -> list[tuple[str, str]]:
    """Split any UTF-8 string into ``(leading_ws, token)`` pairs with exact round-trip.

    Guarantees ``"".join(ws + tok for ws, tok in tokenize_lossless(text)) == text``
    for all inputs including empty strings, trailing whitespace, newlines, tabs,
    code identifiers, CJK, and emojis.
    """
    if not text:
        return []
    pairs: list[tuple[str, str]] = []
    pos = 0
    n = len(text)
    for m in _LOSSLESS_PAIR_RE.finditer(text):
        start, end = m.span()
        if start > pos:
            # Safety fallback if any character wasn't matched.
            pairs.append(("", text[pos:start]))
        pairs.append((m.group(1), m.group(2)))
        pos = end
    if pos < n:
        pairs.append((text[pos:], ""))
    return pairs


class MorphemeTokenizer:
    """Compositional lossless morpheme tokenizer across OSC, HRR, GHRR, and qFHRR."""

    _MAX_CACHE = 65536

    def __init__(
        self,
        dim: int = 2048,
        seed: int = 0,
        mode: str = "osc",
        backend: str = "auto",
        segmenter: Segmenter | None = None,
        dtype: str = "float32",
    ) -> None:
        norm_mode = (mode or "osc").strip().lower()
        if norm_mode == "qfhrr":
            norm_mode = "qfhr"
        if norm_mode not in _VALID_MODES:
            raise ValueError(f"Unknown mode {mode!r}; expected one of {_VALID_MODES}.")

        self.dim = int(dim)
        self.seed = int(seed)
        self.mode = norm_mode
        self.backend = resolve_backend(backend)
        self.dtype = dtype
        self.segmenter: Segmenter = segmenter if segmenter is not None else DefaultSegmenter()

        self._word_cache: dict[str, np.ndarray] = {}
        self._pair_cache: dict[tuple[str, str], tuple[np.ndarray, ...]] = {}
        self._bytes_cache: dict[bytes, np.ndarray] = {}

        self._osc: OSCEngine | None = None
        self._qfhr: QFHRRCodec | None = None

        if self.mode == "osc":
            # Always keep OSCEngine fast on numpy for slot composition & OMP decode;
            # output arrays are converted to ``self.backend`` cleanly in batch.
            self._osc = OSCEngine(dim=self.dim, seed=self.seed, backend=self.backend, max_seq_len=32)
            self._osc_np = (
                self._osc
                if self.backend == "numpy"
                else OSCEngine(dim=self.dim, seed=self.seed, backend="numpy", max_seq_len=32)
            )
            self.prefix_role = self._osc.prefix_role
            self.root_role = self._osc.root_role
            self.suffix_role = self._osc.suffix_role
            self.meta_role = self._osc.meta_role
            slot_dim = self._osc.slot_dim
            self._max_root_bytes = min(20, max(4, slot_dim // 16))
            self._max_affix_bytes = min(16, max(4, slot_dim // 16))
            self._max_meta_bytes = min(20, max(4, slot_dim // 16))
        elif self.mode == "hrr":
            self._osc_np = None
            self.byte_vectors = make_orthogonal_bank(256, self.dim, seed=self.seed, backend="numpy")
            self._hrr_perm = np.random.default_rng(self.seed + 999).permutation(self.dim)
            self.prefix_role = make_unitary(self.dim, seed=self.seed + 1_001, backend=self.backend)
            self.root_role = make_unitary(self.dim, seed=self.seed + 1_002, backend=self.backend)
            self.suffix_role = make_unitary(self.dim, seed=self.seed + 1_003, backend=self.backend)
            self.meta_role = make_unitary(self.dim, seed=self.seed + 1_004, backend=self.backend)
            self._roles_np = {
                "prefix": to_numpy(self.prefix_role).astype(np.float32),
                "root": to_numpy(self.root_role).astype(np.float32),
                "suffix": to_numpy(self.suffix_role).astype(np.float32),
                "meta": to_numpy(self.meta_role).astype(np.float32),
            }
            self._max_root_bytes = 64
            self._max_affix_bytes = 32
            self._max_meta_bytes = 32
        elif self.mode == "ghrr":
            self._osc_np = None
            self.byte_vectors = ghrr_make_codebook(self.dim, seed=self.seed, backend="numpy", vocab_size=256)
            self.prefix_role = ghrr_make_unitary(self.dim, seed=self.seed + 1_001, backend=self.backend)
            self.root_role = ghrr_make_unitary(self.dim, seed=self.seed + 1_002, backend=self.backend)
            self.suffix_role = ghrr_make_unitary(self.dim, seed=self.seed + 1_003, backend=self.backend)
            self.meta_role = ghrr_make_unitary(self.dim, seed=self.seed + 1_004, backend=self.backend)
            self._roles_np = {
                "prefix": to_numpy(self.prefix_role).astype(np.float32),
                "root": to_numpy(self.root_role).astype(np.float32),
                "suffix": to_numpy(self.suffix_role).astype(np.float32),
                "meta": to_numpy(self.meta_role).astype(np.float32),
            }
            self._max_root_bytes = 64
            self._max_affix_bytes = 32
            self._max_meta_bytes = 32
        else:  # qfhr
            self._osc_np = None
            self._qfhr = QFHRRCodec(dim=self.dim, bits=4, seed=self.seed)
            rng = np.random.default_rng(self.seed)
            self._qfhr_bytes = rng.integers(0, self._qfhr.levels, size=(256, self.dim), dtype=np.uint8)
            self._qfhr_roles = {
                "prefix": self._qfhr.random(self.seed + 1_001),
                "root": self._qfhr.random(self.seed + 1_002),
                "suffix": self._qfhr.random(self.seed + 1_003),
                "meta": self._qfhr.random(self.seed + 1_004),
            }
            self.prefix_role = self._qfhr.to_float_vector(self._qfhr_roles["prefix"], backend=self.backend)
            self.root_role = self._qfhr.to_float_vector(self._qfhr_roles["root"], backend=self.backend)
            self.suffix_role = self._qfhr.to_float_vector(self._qfhr_roles["suffix"], backend=self.backend)
            self.meta_role = self._qfhr.to_float_vector(self._qfhr_roles["meta"], backend=self.backend)
            self._max_root_bytes = 64
            self._max_affix_bytes = 32
            self._max_meta_bytes = 32

    # -- morphology --------------------------------------------------------

    def segment(self, word: str) -> tuple[str, str, str]:
        """Return ``(prefix, root, suffix)`` for ``word``."""
        return self.segmenter.segment(word)

    def analyze(self, word: str) -> MorphemeAnalysis:
        """Return structured ``MorphemeAnalysis`` for ``word``."""
        return self.segmenter.analyze(word)

    def tokenize_lossless(self, text: str) -> list[tuple[str, str]]:
        """Split ``text`` into exact ``(leading_ws, token)`` pairs."""
        return tokenize_lossless(text)

    # -- byte/morpheme encoding --------------------------------------------

    def _bytes_vec_np(self, raw: bytes) -> np.ndarray:
        if not raw:
            return np.zeros((self.dim,), dtype=np.float32)
        cached = self._bytes_cache.get(raw)
        if cached is not None:
            return cached

        if self.mode == "osc":
            assert self._osc_np is not None
            if len(raw) <= self._max_root_bytes:
                vec = to_numpy(self._osc_np.bytes_vector(raw)).astype(np.float32)
            else:
                # Fold chunked OSC byte vectors for arbitrarily long standalone bytes_vector queries.
                acc = np.zeros((self.dim,), dtype=np.float32)
                for idx in range(0, len(raw), self._max_root_bytes):
                    chunk = raw[idx : idx + self._max_root_bytes]
                    part = to_numpy(self._osc_np.bytes_vector(chunk)).astype(np.float32)
                    acc += roll_last(part, idx)
                vec = l2_normalize(acc)
        elif self.mode == "hrr":
            acc = self.byte_vectors[raw[0]]
            for b in raw[1:]:
                acc = hrr_bind(acc[self._hrr_perm], self.byte_vectors[b])
            vec = l2_normalize(acc)
        elif self.mode == "ghrr":
            vec = to_numpy(ghrr_encode_bytes(raw, self.byte_vectors)).astype(np.float32)
        else:  # qfhr
            assert self._qfhr is not None
            phases = self._qfhr_bytes[raw[0]].copy()
            for i, b in enumerate(raw[1:], start=1):
                shifted = np.roll(phases, i % self.dim)
                phases = self._qfhr.bind(shifted, self._qfhr_bytes[b])
            vec = self._qfhr.to_float_vector(phases, backend="numpy")

        if len(self._bytes_cache) < self._MAX_CACHE:
            self._bytes_cache[raw] = vec
        return vec

    def bytes_vector(self, text: str | bytes) -> Any:
        """Deterministic canonical vector of shape ``(dim,)`` for ``text``."""
        raw = text.encode("utf-8") if isinstance(text, str) else bytes(text)
        return from_numpy(self._bytes_vec_np(raw), self.backend, dtype="float32")

    # -- holistic composition ----------------------------------------------

    def _compose_osc_np(
        self,
        root_bytes: bytes,
        prefix_bytes: bytes = b"",
        suffix_bytes: bytes = b"",
        meta_bytes: bytes = b"",
    ) -> np.ndarray:
        assert self._osc_np is not None
        full = np.zeros((self.dim,), dtype=np.float32)
        slot_data = (
            ("root", root_bytes),
            ("prefix", prefix_bytes),
            ("suffix", suffix_bytes),
            ("meta", meta_bytes),
        )
        for name, raw in slot_data:
            if raw:
                start, end = self._osc_np.slots[name]
                slot_vec = to_numpy(self._osc_np.encode_bytes(raw)).astype(np.float32)
                full[start:end] = float(self._osc_np.weights[name]) * slot_vec
        norm = float(np.linalg.norm(full))
        if norm > 0.0:
            full /= norm
        return to_numpy(self._osc_np.mix(full)).astype(np.float32)

    def _compose_parts_np(
        self,
        root_bytes: bytes,
        prefix_bytes: bytes = b"",
        suffix_bytes: bytes = b"",
        meta_bytes: bytes = b"",
    ) -> np.ndarray:
        if self.mode == "osc":
            return self._compose_osc_np(root_bytes, prefix_bytes, suffix_bytes, meta_bytes)

        if self.mode == "qfhr":
            assert self._qfhr is not None
            phase_items: list[np.ndarray] = []
            weights: list[float] = []
            slot_specs = (
                ("root", root_bytes, 0.58),
                ("prefix", prefix_bytes, 0.50),
                ("suffix", suffix_bytes, 0.50),
                ("meta", meta_bytes, 0.25),
            )
            for name, raw, w in slot_specs:
                if raw:
                    ph = self._qfhr_bytes[raw[0]].copy()
                    for i, b in enumerate(raw[1:], start=1):
                        ph = self._qfhr.bind(np.roll(ph, i % self.dim), self._qfhr_bytes[b])
                    phase_items.append(self._qfhr.bind(self._qfhr_roles[name], ph))
                    weights.append(w)
            if not phase_items:
                return np.zeros((self.dim,), dtype=np.float32)
            bundled = self._qfhr.bundle(phase_items, weights=weights)
            return self._qfhr.to_float_vector(bundled, backend="numpy")

        pieces: list[np.ndarray] = []
        weights = []
        bind_fn = hrr_bind if self.mode == "hrr" else ghrr_bind
        slot_specs = (
            ("root", root_bytes, 0.72),
            ("prefix", prefix_bytes, 0.42),
            ("suffix", suffix_bytes, 0.42),
            ("meta", meta_bytes, 0.35),
        )
        for name, raw, w in slot_specs:
            if raw:
                filler = self._bytes_vec_np(raw)
                role = self._roles_np[name]
                bound = bind_fn(role, filler) if self.mode == "hrr" else bind_fn(filler, role)
                pieces.append(to_numpy(bound).astype(np.float32))
                weights.append(w)
        if not pieces:
            return np.zeros((self.dim,), dtype=np.float32)
        return to_numpy(hrr_bundle(*pieces, weights=weights)).astype(np.float32)

    def compose_word(
        self,
        root: str | bytes,
        prefix: str | bytes = "",
        suffix: str | bytes = "",
        meta_bytes: bytes = b"",
    ) -> Any:
        """Compose explicit morpheme strings/bytes into a holistic vector."""
        r_b = root.encode("utf-8") if isinstance(root, str) else bytes(root)
        p_b = prefix.encode("utf-8") if isinstance(prefix, str) else bytes(prefix)
        s_b = suffix.encode("utf-8") if isinstance(suffix, str) else bytes(suffix)
        vec = self._compose_parts_np(r_b, p_b, s_b, bytes(meta_bytes))
        return from_numpy(vec, self.backend, dtype="float32")

    def _build_single_meta(
        self,
        ws: str,
        tok: str,
        analysis: MorphemeAnalysis,
    ) -> tuple[bytes, bytes, bytes, bytes] | None:
        """Attempt single-vector lossless slot encoding for ``(ws, tok)``.

        Returns ``(root_b, prefix_b, suffix_b, meta_b)`` if all slots fit within
        exact capacity bounds, or ``None`` if chunking is required.
        """
        prefix_str = "".join(analysis.prefixes)
        root_str = analysis.root
        suffix_str = "".join(analysis.suffixes)

        p_b = prefix_str.encode("utf-8")
        r_b = root_str.encode("utf-8")
        s_b = suffix_str.encode("utf-8")

        ws_mode = _WS_SPECIAL.get(ws, 3)
        ws_b = ws.encode("utf-8") if ws_mode == 3 else b""
        case_id = _detect_case_id(tok)

        slots_fit = (
            len(p_b) <= self._max_affix_bytes
            and len(r_b) <= self._max_root_bytes
            and len(s_b) <= self._max_affix_bytes
        )

        # 1. Direct reconstruction: apply_case(prefix + root + suffix, case_id) == tok
        if (
            slots_fit
            and analysis.kind == "word"
            and not analysis.edits
            and case_id in (0, 1, 2)
            and _apply_case_id(prefix_str + root_str + suffix_str, case_id) == tok
        ):
            flags = (case_id & 0x03) | ((ws_mode & 0x03) << 2) | (0 << 4) | (0 << 5)
            meta_b = b"" if flags == 0 else bytes([flags]) + ws_b
            if len(meta_b) <= self._max_meta_bytes:
                return r_b, p_b, s_b, meta_b

        # 2. Morphophonological reconstruction: apply_case(reconstruct_surface(analysis)) == tok
        if (
            slots_fit
            and analysis.kind == "word"
            and analysis.edits
            and case_id in (0, 1, 2)
            and _apply_case_id(reconstruct_surface(analysis), case_id) == tok
        ):
            packed_edits = _encode_edits_compact(analysis.edits)
            if packed_edits is not None:
                flags = (case_id & 0x03) | ((ws_mode & 0x03) << 2) | (0 << 4) | (1 << 5)
                meta_b = bytes([flags]) + packed_edits + ws_b
                if len(meta_b) <= self._max_meta_bytes:
                    return r_b, p_b, s_b, meta_b

        # 3. Exact surface stored in meta while keeping canonical morphemes in root/prefix/suffix
        tok_b = tok.encode("utf-8")
        flags = (3 & 0x03) | ((ws_mode & 0x03) << 2) | (0 << 4) | (2 << 5)
        if ws_mode == 3:
            if len(tok_b) <= 255:
                meta_b = bytes([flags, len(tok_b)]) + tok_b + ws_b
            else:
                meta_b = b""
        else:
            meta_b = bytes([flags]) + tok_b

        if meta_b and len(meta_b) <= self._max_meta_bytes and slots_fit:
            return r_b, p_b, s_b, meta_b

        return None

    def _encode_pair_rows_np(self, ws: str, tok: str) -> tuple[np.ndarray, ...]:
        key = (ws, tok)
        cached = self._pair_cache.get(key)
        if cached is not None:
            return cached

        analysis = self.analyze(tok) if tok else MorphemeAnalysis("", (), "", (), (), "whitespace")
        single = self._build_single_meta(ws, tok, analysis)
        if single is not None:
            r_b, p_b, s_b, meta_b = single
            rows = (self._compose_parts_np(r_b, p_b, s_b, meta_b),)
        else:
            # Lossless continuation chunking over raw UTF-8 bytes of (ws + tok).
            raw = (ws + tok).encode("utf-8")
            step = self._max_root_bytes
            chunks = [raw[i : i + step] for i in range(0, len(raw), step)] or [b""]
            built: list[np.ndarray] = []
            last_idx = len(chunks) - 1
            for idx, ch in enumerate(chunks):
                cont_flag = 1 if idx < last_idx else 0
                flags = (3 & 0x03) | (0 << 2) | (cont_flag << 4) | (3 << 5)
                built.append(self._compose_parts_np(ch, b"", b"", bytes([flags])))
            rows = tuple(built)

        if len(self._pair_cache) < self._MAX_CACHE:
            self._pair_cache[key] = rows
        return rows

    def _word_vector_np(self, word: str) -> np.ndarray:
        cached = self._word_cache.get(word)
        if cached is not None:
            return cached

        if not word:
            vec = np.zeros((self.dim,), dtype=np.float32)
        else:
            analysis = self.analyze(word)
            single = self._build_single_meta("", word, analysis)
            if single is not None:
                r_b, p_b, s_b, meta_b = single
                vec = self._compose_parts_np(r_b, p_b, s_b, meta_b)
            else:
                # Single-vector best-effort representation for very long tokens.
                p_b = "".join(analysis.prefixes).encode("utf-8")[: self._max_affix_bytes]
                r_raw = (analysis.root or word).encode("utf-8")
                r_b = r_raw[: self._max_root_bytes]
                s_b = "".join(analysis.suffixes).encode("utf-8")[: self._max_affix_bytes]
                meta_b = b""
                if self.mode == "osc":
                    tok_b = word.encode("utf-8")
                    if len(tok_b) + 1 <= self._max_meta_bytes:
                        flags = (3 & 0x03) | (0 << 2) | (0 << 4) | (2 << 5)
                        meta_b = bytes([flags]) + tok_b
                vec = self._compose_parts_np(r_b, p_b, s_b, meta_b)

        if len(self._word_cache) < self._MAX_CACHE:
            self._word_cache[word] = vec
        return vec

    def word_vector(self, word: str) -> Any:
        """Holistic vector of shape ``(dim,)`` for ``word`` in the active backend."""
        return from_numpy(self._word_vector_np(word), self.backend, dtype="float32")

    # -- batched encoding --------------------------------------------------

    def encode(self, text: str, dtype: str | None = None) -> Any:
        """Encode ``text`` into a stacked matrix of shape ``(n_tokens, dim)``."""
        target_dtype = self.dtype if dtype is None else dtype
        pairs = self.tokenize_lossless(text)
        if not pairs:
            return from_numpy(
                np.zeros((0, self.dim), dtype=np.float32),
                self.backend,
                dtype=target_dtype,
            )

        rows: list[np.ndarray] = []
        for ws, tok in pairs:
            rows.extend(self._encode_pair_rows_np(ws, tok))
        mat_np = np.stack(rows, axis=0)
        out = from_numpy(mat_np, self.backend, dtype=target_dtype)
        if self.backend == "mlx":
            import mlx.core as mx

            mx.eval(out)
        return out

    def encode_batch(self, texts: Sequence[str], dtype: str | None = None) -> list[Any]:
        """Encode a sequence of texts into a list of ``(n_tokens_i, dim)`` arrays."""
        return [self.encode(t, dtype=dtype) for t in texts]

    def encode_words(self, words: Sequence[str], dtype: str | None = None) -> Any:
        """Encode a sequence of single words/tokens into shape ``(len(words), dim)``."""
        target_dtype = self.dtype if dtype is None else dtype
        if not words:
            return from_numpy(
                np.zeros((0, self.dim), dtype=np.float32),
                self.backend,
                dtype=target_dtype,
            )
        mat_np = np.stack([self._word_vector_np(w) for w in words], axis=0)
        out = from_numpy(mat_np, self.backend, dtype=target_dtype)
        if self.backend == "mlx":
            import mlx.core as mx

            mx.eval(out)
        return out

    def iter_vectors(self, text: str, dtype: str | None = None) -> Iterator[Any]:
        """Yield token vectors of shape ``(dim,)`` for ``text`` without per-word eval overhead."""
        encoded = self.encode(text, dtype=dtype)
        n = encoded.shape[0]
        if self.backend == "mlx":
            import mlx.core as mx

            for i in range(n):
                yield mx.stop_gradient(encoded[i])
        else:
            for i in range(n):
                yield encoded[i]

    # -- lossless decoding (mode == "osc") ---------------------------------

    def _require_osc(self, action: str) -> OSCEngine:
        if self.mode != "osc" or self._osc_np is None:
            raise NotImplementedError(
                f"{action} requires mode='osc' for exact lossless decoding; current mode is {self.mode!r}."
            )
        return self._osc_np

    def _decode_row(self, row_np: np.ndarray) -> tuple[str, str, bool, bytes | None, MorphemeAnalysis]:
        osc = self._require_osc("Decoding")
        vec = np.asarray(row_np, dtype=np.float32).reshape(-1)
        unmixed = to_numpy(osc.unmix(vec)).astype(np.float32)

        def _slot_bytes(name: str) -> bytes:
            s, e = osc.slots[name]
            sl = unmixed[s:e]
            norm = float(np.linalg.norm(sl))
            if norm < 0.05:
                return b""
            return osc.decode_bytes(sl / norm, osc.slot_dim)

        root_b = _slot_bytes("root")
        prefix_b = _slot_bytes("prefix")
        suffix_b = _slot_bytes("suffix")
        meta_b = _slot_bytes("meta")

        if not meta_b:
            flags = 0
            payload = b""
        else:
            flags = meta_b[0]
            payload = meta_b[1:]

        case_id = flags & 0x03
        ws_mode = (flags >> 2) & 0x03
        cont = bool((flags >> 4) & 1)
        recon_mode = (flags >> 5) & 0x07

        if recon_mode == 3:
            # Raw UTF-8 chunk mode.
            dummy = MorphemeAnalysis(
                surface="",
                prefixes=(),
                root=root_b.decode("utf-8", errors="replace"),
                suffixes=(),
                edits=(),
                kind="word",
            )
            return "", "", cont, root_b, dummy

        prefix_str = prefix_b.decode("utf-8", errors="replace")
        root_str = root_b.decode("utf-8", errors="replace")
        suffix_str = suffix_b.decode("utf-8", errors="replace")
        prefixes = _split_packed_prefixes(prefix_str)
        suffixes = _split_packed_suffixes(suffix_str)

        if recon_mode == 0:
            ws = _ID_TO_WS_SPECIAL.get(ws_mode, "") if ws_mode != 3 else payload.decode("utf-8", errors="replace")
            tok = _apply_case_id(prefix_str + root_str + suffix_str, case_id)
            analysis = MorphemeAnalysis(
                surface=tok,
                prefixes=prefixes,
                root=root_str,
                suffixes=suffixes,
                edits=(),
                kind="word",
            )
            return ws, tok, False, None, analysis

        if recon_mode == 1:
            edits, used = _decode_edits_compact(payload, root_str)
            ws = _ID_TO_WS_SPECIAL.get(ws_mode, "") if ws_mode != 3 else payload[used:].decode("utf-8", errors="replace")
            base_analysis = MorphemeAnalysis(
                surface="",
                prefixes=prefixes,
                root=root_str,
                suffixes=suffixes,
                edits=edits,
                kind="word",
            )
            tok = _apply_case_id(reconstruct_surface(base_analysis), case_id)
            analysis = MorphemeAnalysis(
                surface=tok,
                prefixes=prefixes,
                root=root_str,
                suffixes=suffixes,
                edits=edits,
                kind="word",
            )
            return ws, tok, False, None, analysis

        # recon_mode == 2: exact surface in meta
        if ws_mode == 3:
            if payload:
                tok_len = payload[0]
                tok = payload[1 : 1 + tok_len].decode("utf-8", errors="replace")
                ws = payload[1 + tok_len :].decode("utf-8", errors="replace")
            else:
                tok, ws = "", ""
        else:
            ws = _ID_TO_WS_SPECIAL.get(ws_mode, "")
            tok = payload.decode("utf-8", errors="replace")

        kind = "word"
        if not tok and ws:
            kind = "whitespace"
        elif tok and any(ord(c) > 127 for c in tok):
            kind = "unicode"
        elif tok and _is_code_identifier(tok):
            kind = "code"
        elif tok and _NUMBER_RE.fullmatch(tok):
            kind = "number"
        elif tok and not any(c.isalnum() for c in tok):
            kind = "punct"

        analysis = MorphemeAnalysis(
            surface=tok or ws,
            prefixes=prefixes,
            root=root_str,
            suffixes=suffixes,
            edits=(),
            kind=kind,
        )
        return ws, tok, False, None, analysis

    def decode_word(self, vec: Any) -> str:
        """Recover exact original token string from a single vector (``mode='osc'``)."""
        ws, tok, _, chunk_raw, _ = self._decode_row(to_numpy(vec))
        if chunk_raw is not None:
            return chunk_raw.decode("utf-8", errors="replace")
        return tok if tok else ws

    def decode_morphemes(self, vec: Any) -> MorphemeAnalysis:
        """Recover ``MorphemeAnalysis`` directly from a dense vector (``mode='osc'``)."""
        _, _, _, _, analysis = self._decode_row(to_numpy(vec))
        return analysis

    def decode(self, matrix: Any) -> str:
        """Recover the exact original text from an ``(n_tokens, dim)`` matrix (``mode='osc'``)."""
        self._require_osc("Decoding")
        arr = to_numpy(matrix).astype(np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.shape[0] == 0:
            return ""

        raw_buf = bytearray()
        parts: list[str] = []
        for i in range(arr.shape[0]):
            ws, tok, cont, chunk_raw, _ = self._decode_row(arr[i])
            if chunk_raw is not None:
                raw_buf.extend(chunk_raw)
                if not cont:
                    parts.append(raw_buf.decode("utf-8"))
                    raw_buf.clear()
            else:
                if raw_buf:
                    parts.append(raw_buf.decode("utf-8", errors="replace"))
                    raw_buf.clear()
                parts.append(ws + tok)
        if raw_buf:
            parts.append(raw_buf.decode("utf-8", errors="replace"))
        return "".join(parts)

    def decode_batch(self, matrices: Sequence[Any]) -> list[str]:
        """Decode a sequence of token matrices back to exact strings."""
        return [self.decode(m) for m in matrices]

    # -- algebraic manipulation --------------------------------------------

    def _resolve_role_name(self, role: str | Any) -> str:
        if isinstance(role, str):
            r = role.strip().lower()
            if r in ("prefix", "root", "suffix", "meta"):
                return r
            raise KeyError(f"Unknown role {role!r}; expected 'prefix', 'root', 'suffix', or 'meta'.")
        name = getattr(role, "name", None)
        if isinstance(name, str) and name in ("prefix", "root", "suffix", "meta"):
            return name
        raise KeyError(f"Cannot infer role name from {role!r}.")

    def unbind_role(self, vec: Any, role: str | Any) -> Any:
        """Extract/unbind ``role`` ('prefix', 'root', 'suffix', 'meta', or role handle) from ``vec``."""
        if self.mode == "osc":
            assert self._osc is not None
            role_name = self._resolve_role_name(role)
            return self._osc.extract_slot_lifted(vec, role_name)

        role_name = self._resolve_role_name(role)
        if self.mode == "qfhr":
            assert self._qfhr is not None
            phases = self._qfhr.from_float_vector(vec)
            unbound = self._qfhr.unbind(phases, self._qfhr_roles[role_name])
            return self._qfhr.to_float_vector(unbound, backend=self.backend)

        role_vec = from_numpy(self._roles_np[role_name], self.backend, dtype="float32")
        if self.mode == "hrr":
            return hrr_normalize(hrr_unbind(vec, role_vec))
        return l2_normalize(ghrr_unbind(vec, role_vec))

    def _swap_osc_slot(
        self,
        vec: Any,
        slot_name: str,
        new_text: str | bytes,
        clear_morph_op: bool = False,
    ) -> Any:
        osc = self._require_osc(f"swap_{slot_name}")
        unmixed = to_numpy(osc.unmix(to_numpy(vec).astype(np.float32))).astype(np.float32).copy()
        raw = new_text.encode("utf-8") if isinstance(new_text, str) else bytes(new_text)
        start, end = osc.slots[slot_name]
        if raw:
            slot_vec = to_numpy(osc.encode_bytes(raw)).astype(np.float32)
            unmixed[start:end] = float(osc.weights[slot_name]) * slot_vec
        else:
            unmixed[start:end] = 0.0

        # Reset morpho (when clear_morph_op=True) or stale literal surface (recon_mode == 2)
        # to clean direct mode while preserving ws & simple case.
        ms, me = osc.slots["meta"]
        meta_sl = unmixed[ms:me]
        mnorm = float(np.linalg.norm(meta_sl))
        if mnorm > 0.05:
            old_meta = osc.decode_bytes(meta_sl / mnorm, osc.slot_dim)
            if old_meta:
                old_flags = old_meta[0]
                recon_mode = (old_flags >> 5) & 0x07
                if clear_morph_op or recon_mode == 2:
                    case_id = old_flags & 0x03
                    if case_id == 3:
                        case_id = 0
                    ws_mode = (old_flags >> 2) & 0x03
                    new_flags = case_id | (ws_mode << 2)
                    if new_flags == 0 and ws_mode != 3:
                        unmixed[ms:me] = 0.0
                    elif ws_mode != 3:
                        mvec = to_numpy(osc.encode_bytes(bytes([new_flags]))).astype(np.float32)
                        unmixed[ms:me] = float(osc.weights["meta"]) * mvec
                    else:
                        # Preserve custom whitespace if any, dropping old surface/edits
                        unmixed[ms:me] = 0.0

        norm = float(np.linalg.norm(unmixed))
        if norm > 0.0:
            unmixed /= norm
        mixed = to_numpy(osc.mix(unmixed)).astype(np.float32)
        return from_numpy(mixed, self.backend, dtype="float32")

    def _swap_non_osc_slot(
        self,
        vec: Any,
        slot_name: str,
        new_text: str,
        default_weight: float,
    ) -> Any:
        role_vec = getattr(self, f"{slot_name}_role")
        v_np = to_numpy(vec).astype(np.float32)
        if not new_text:
            return from_numpy(l2_normalize(v_np), self.backend, dtype="float32")

        if self.mode == "hrr":
            new_bound = to_numpy(hrr_bind(role_vec, self.bytes_vector(new_text))).astype(np.float32)
        elif self.mode == "ghrr":
            new_bound = to_numpy(ghrr_bind(self.bytes_vector(new_text), role_vec)).astype(np.float32)
        else:
            raise NotImplementedError(f"swap_{slot_name} not supported for mode={self.mode!r}")

        new_norm = float(np.linalg.norm(new_bound))
        if new_norm > 1e-6:
            v_np = v_np + default_weight * (new_bound / new_norm)
        return from_numpy(l2_normalize(v_np), self.backend, dtype="float32")

    def swap_prefix(self, vec: Any, new_prefix: str) -> Any:
        """Replace the prefix slot in ``vec`` with ``new_prefix``."""
        if self.mode == "osc":
            return self._swap_osc_slot(vec, "prefix", new_prefix, clear_morph_op=False)
        return self._swap_non_osc_slot(vec, "prefix", new_prefix, default_weight=0.60)

    def swap_suffix(self, vec: Any, new_suffix: str) -> Any:
        """Replace the suffix slot in ``vec`` with ``new_suffix``."""
        if self.mode == "osc":
            return self._swap_osc_slot(vec, "suffix", new_suffix, clear_morph_op=True)
        return self._swap_non_osc_slot(vec, "suffix", new_suffix, default_weight=0.60)

    def swap_root(self, vec: Any, new_root: str) -> Any:
        """Replace the root slot in ``vec`` with ``new_root``."""
        if self.mode == "osc":
            return self._swap_osc_slot(vec, "root", new_root, clear_morph_op=True)
        return self._swap_non_osc_slot(vec, "root", new_root, default_weight=0.90)

    def strip_affixes(self, vec: Any) -> Any:
        """Return a vector containing only the canonical root slot of ``vec``."""
        if self.mode == "osc":
            osc = self._require_osc("strip_affixes")
            unmixed = to_numpy(osc.unmix(to_numpy(vec).astype(np.float32))).astype(np.float32).copy()
            for name in ("prefix", "suffix", "meta"):
                s, e = osc.slots[name]
                unmixed[s:e] = 0.0
            norm = float(np.linalg.norm(unmixed))
            if norm > 0.0:
                unmixed /= norm
            return from_numpy(to_numpy(osc.mix(unmixed)).astype(np.float32), self.backend, dtype="float32")
        root_filler = self.unbind_role(vec, "root")
        if self.mode == "hrr":
            return hrr_normalize(hrr_bind(self.root_role, root_filler))
        if self.mode == "ghrr":
            return l2_normalize(ghrr_bind(root_filler, self.root_role))
        assert self._qfhr is not None
        r_ph = self._qfhr.from_float_vector(root_filler)
        return self._qfhr.to_float_vector(self._qfhr.bind(self._qfhr_roles["root"], r_ph), backend=self.backend)

    # -- inspection & diagnostics ------------------------------------------

    def slot_similarities(self, word1: str, word2: str) -> dict[str, float]:
        """Compute full-vector and per-slot cosine similarities between two words."""
        v1 = self.word_vector(word1)
        v2 = self.word_vector(word2)
        full_cos = float(to_numpy(cosine_similarity(v1, v2)))
        out: dict[str, float] = {"full": full_cos}
        for slot in ("prefix", "root", "suffix"):
            u1 = self.unbind_role(v1, slot)
            u2 = self.unbind_role(v2, slot)
            n1 = float(np.linalg.norm(to_numpy(u1)))
            n2 = float(np.linalg.norm(to_numpy(u2)))
            if n1 < 1e-5 or n2 < 1e-5:
                out[slot] = 0.0
            else:
                out[slot] = float(to_numpy(cosine_similarity(u1, u2)))
        return out

    def explain(self, word: str) -> dict[str, Any]:
        """Return segmentation, morphophonological edits, slot norms, and round-trip check."""
        analysis = self.analyze(word)
        vec = self.word_vector(word)
        slot_norms: dict[str, float] = {}
        if self.mode == "osc" and self._osc_np is not None:
            unmixed = to_numpy(self._osc_np.unmix(to_numpy(vec).astype(np.float32))).astype(np.float32)
            for name, (s, e) in self._osc_np.slots.items():
                slot_norms[name] = float(np.linalg.norm(unmixed[s:e]))
            decoded = self.decode_word(vec)
            encoded_mat = self.encode(word)
            roundtrip_text = self.decode(encoded_mat)
            roundtrip_ok = roundtrip_text == word
        else:
            for name in ("prefix", "root", "suffix", "meta"):
                u = to_numpy(self.unbind_role(vec, name))
                slot_norms[name] = float(np.linalg.norm(u))
            decoded = None
            roundtrip_ok = None

        return {
            "surface": word,
            "mode": self.mode,
            "backend": self.backend,
            "dim": self.dim,
            "kind": analysis.kind,
            "prefixes": analysis.prefixes,
            "root": analysis.root,
            "suffixes": analysis.suffixes,
            "edits": analysis.edits,
            "subwords": tuple((sw.prefixes, sw.root, sw.suffixes) for sw in analysis.subwords),
            "slot_norms": slot_norms,
            "decoded_word": decoded,
            "roundtrip_ok": roundtrip_ok,
        }


# Backwards-compatible alias.
HolographicMorphemeTokenizer = MorphemeTokenizer

__all__ = [
    "MorphemeTokenizer",
    "HolographicMorphemeTokenizer",
    "tokenize_lossless",
]
