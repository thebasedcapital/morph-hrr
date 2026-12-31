"""Tests for morphological, morphophonological, and code-identifier segmentation."""
from __future__ import annotations

import pytest

from morph_hrr import (
    PREFIXES,
    SUFFIXES,
    DefaultSegmenter,
    MorphemeAnalysis,
    MorphemeTokenizer,
    Segmenter,
    analyze,
    reconstruct_surface,
    segment,
    split_identifier,
)

FIXED_AND_CORE_CASES = [
    ("international", ("inter", "nation", "al")),
    ("understanding", ("under", "stand", "ing")),
    ("underground", ("under", "ground", "")),
    ("intravenous", ("intra", "ven", "ous")),
    ("preorder", ("pre", "order", "")),
    ("unhappy", ("un", "happy", "")),
    ("unkind", ("un", "kind", "")),
    ("kingdom", ("", "king", "dom")),
    ("walks", ("", "walk", "s")),
    ("disconnected", ("dis", "connect", "ed")),
    ("happy", ("", "happy", "")),
    ("KING", ("", "king", "")),
    ("a", ("", "a", "")),
]

MORPHOPHONOLOGY_CASES = [
    ("running", ("", "run", "ing")),
    ("happiness", ("", "happy", "ness")),
    ("making", ("", "make", "ing")),
    ("cities", ("", "city", "s")),
    ("stopped", ("", "stop", "ed")),
    ("tried", ("", "try", "ed")),
    ("calling", ("", "call", "ing")),
    ("passed", ("", "pass", "ed")),
    ("walking", ("", "walk", "ing")),
]


def test_no_duplicate_affixes():
    assert len(PREFIXES) == len(set(PREFIXES))
    assert len(SUFFIXES) == len(set(SUFFIXES))


@pytest.mark.parametrize("word,expected", FIXED_AND_CORE_CASES)
def test_segment_fixed_and_core(word: str, expected: tuple[str, str, str]):
    assert segment(word) == expected


@pytest.mark.parametrize("word,expected", MORPHOPHONOLOGY_CASES)
def test_segment_morphophonology(word: str, expected: tuple[str, str, str]):
    assert segment(word) == expected


def test_protected_roots_not_false_split():
    for root in ("better", "system", "define", "binary", "integer", "order", "under"):
        assert segment(root) == ("", root, "")


def test_non_alpha_and_empty():
    assert segment("") == ("", "", "")
    assert segment("   ") == ("", "", "")
    p, r, s = segment("123")
    assert (p, r, s) == ("", "123", "")


def test_recursive_multi_affix_and_reconstruct_surface():
    a1 = analyze("antidisestablishmentarianism")
    assert a1.prefixes == ("anti", "dis")
    assert a1.root == "establish"
    assert a1.suffixes == ("ment", "arian", "ism")
    assert reconstruct_surface(a1) == "antidisestablishmentarianism"

    a2 = analyze("unremarkable")
    assert a2.prefixes == ("un", "re")
    assert a2.root == "mark"
    assert a2.suffixes == ("able",)
    assert reconstruct_surface(a2) == "unremarkable"

    a3 = analyze("carelessness")
    assert a3.prefixes == ()
    assert a3.root == "care"
    assert a3.suffixes == ("less", "ness")
    assert reconstruct_surface(a3) == "carelessness"

    for w in ("running", "happiness", "making", "cities", "stopped", "tried"):
        aw = analyze(w)
        assert reconstruct_surface(aw) == w


def test_code_identifier_splitting_and_analysis():
    assert split_identifier("camelCase") == ["camel", "Case"]
    assert split_identifier("PascalCase") == ["Pascal", "Case"]
    assert split_identifier("snake_case") == ["snake", "case"]
    assert split_identifier("kebab-case") == ["kebab", "case"]
    assert split_identifier("HTTPSConnection") == ["HTTPS", "Connection"]
    assert split_identifier("unserializable_data") == ["unserializable", "data"]

    a_http = analyze("HTTPSConnection")
    assert a_http.kind == "code"
    assert [sw.root for sw in a_http.subwords] == ["http", "connect"]
    assert a_http.suffixes == ("s", "ion")

    assert segment("connection") == ("", "connect", "ion")
    assert segment("disconnection") == ("dis", "connect", "ion")
    assert segment("creation") == ("", "create", "ion")

    a_uns = analyze("unserializable_data")
    assert a_uns.kind == "code"
    assert "un" in a_uns.prefixes
    assert "serial" in a_uns.root
    assert "data" in a_uns.root


def test_custom_segmenter_protocol_in_tokenizer():
    class ReversePrefixSegmenter:
        def analyze(self, word: str) -> MorphemeAnalysis:
            if word.startswith("zz") and len(word) > 4:
                return MorphemeAnalysis(
                    surface=word,
                    prefixes=("zz",),
                    root=word[2:],
                    suffixes=(),
                    kind="word",
                )
            return DefaultSegmenter().analyze(word)

        def segment(self, word: str) -> tuple[str, str, str]:
            a = self.analyze(word)
            return ("".join(a.prefixes), a.root, "".join(a.suffixes))

    seg = ReversePrefixSegmenter()
    assert isinstance(seg, Segmenter)

    tok = MorphemeTokenizer(dim=1024, mode="osc", backend="numpy", segmenter=seg)
    assert tok.segment("zzhappy") == ("zz", "happy", "")
    v = tok.word_vector("zzhappy")
    assert tok.decode_word(v) == "zzhappy"
    assert tok.decode_morphemes(v).prefixes == ("zz",)
    assert tok.decode_morphemes(v).root == "happy"
