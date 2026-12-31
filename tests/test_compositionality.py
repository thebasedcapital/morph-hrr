"""Compositionality, multi-mode, and algebraic word-surgery regression suite."""
from __future__ import annotations

import numpy as np
import pytest

from morph_hrr import (
    HolographicMorphemeTokenizer,
    MorphemeTokenizer,
    cosine_similarity,
    unbind,
)
from morph_hrr.backends import HAS_TORCH, from_numpy, to_numpy

BACKENDS = ["numpy"] + (["torch"] if HAS_TORCH else [])
DIM = 2048


def _rand_vec(tag: str, backend: str) -> object:
    rng = np.random.default_rng(abs(hash(tag)) % (2**32))
    v = rng.normal(size=(DIM,)).astype(np.float32)
    v /= np.linalg.norm(v)
    return from_numpy(v, backend, dtype="float32")


# -- 1-5: Headline compositionality tests across numpy & torch (OSC) --------


@pytest.mark.parametrize("backend", BACKENDS)
def test_prefix_recovery_beats_control(backend: str):
    tok = MorphemeTokenizer(dim=DIM, seed=0, mode="osc", backend=backend)
    word = tok.word_vector("unhappy")
    recovered = unbind(word, tok.prefix_role)
    target = tok.bytes_vector("un")
    hrr_cos = float(to_numpy(cosine_similarity(target, recovered)))

    ctrl = unbind(_rand_vec("control-prefix", backend), tok.prefix_role)
    ctrl_cos = abs(float(to_numpy(cosine_similarity(target, ctrl))))

    assert hrr_cos > 0.99, f"OSC prefix recovery cosine {hrr_cos} too low"
    assert hrr_cos > ctrl_cos + 0.80


@pytest.mark.parametrize("backend", BACKENDS)
def test_shared_root_clusters(backend: str):
    tok = MorphemeTokenizer(dim=DIM, seed=0, mode="osc", backend=backend)
    unhappy = tok.word_vector("unhappy")
    happy = tok.word_vector("happy")
    hrr_cos = float(to_numpy(cosine_similarity(unhappy, happy)))

    ctrl_cos = abs(float(to_numpy(cosine_similarity(_rand_vec("a", backend), _rand_vec("b", backend)))))
    assert hrr_cos > 0.65, f"shared-root cosine {hrr_cos} too low"
    assert hrr_cos > ctrl_cos + 0.55


@pytest.mark.parametrize("backend", BACKENDS)
def test_shared_suffix_clusters(backend: str):
    tok = MorphemeTokenizer(dim=DIM, seed=0, mode="osc", backend=backend)
    running = tok.word_vector("running")
    walking = tok.word_vector("walking")
    hrr_cos = float(to_numpy(cosine_similarity(running, walking)))

    ctrl_cos = abs(float(to_numpy(cosine_similarity(_rand_vec("c", backend), _rand_vec("d", backend)))))
    assert hrr_cos > 0.15, f"shared-suffix cosine {hrr_cos} too low"
    assert hrr_cos > ctrl_cos + 0.10


@pytest.mark.parametrize("backend", BACKENDS)
def test_oov_root_family(backend: str):
    tok = MorphemeTokenizer(dim=DIM, seed=0, mode="osc", backend=backend)
    unkind = tok.word_vector("unkind")
    recovered_root = unbind(unkind, tok.root_role)
    hrr_cos = float(to_numpy(cosine_similarity(tok.bytes_vector("kind"), recovered_root)))

    ctrl = unbind(_rand_vec("control-root", backend), tok.root_role)
    ctrl_cos = abs(float(to_numpy(cosine_similarity(tok.bytes_vector("kind"), ctrl))))
    assert hrr_cos > 0.99, f"OOV root recovery cosine {hrr_cos} too low"
    assert hrr_cos > ctrl_cos + 0.80


@pytest.mark.parametrize("backend", BACKENDS)
def test_roles_are_orthogonal(backend: str):
    tok = MorphemeTokenizer(dim=DIM, seed=0, mode="osc", backend=backend)
    pairs = [
        (tok.prefix_role, tok.root_role),
        (tok.prefix_role, tok.suffix_role),
        (tok.root_role, tok.suffix_role),
        (tok.root_role, tok.meta_role),
    ]
    for a, b in pairs:
        cos = abs(float(to_numpy(cosine_similarity(a, b))))
        assert cos < 1e-6, f"roles not orthogonal: cosine {cos}"


# -- Stronger v1.0 margins & algebraic surgery ------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
def test_morphophonological_clustering_and_anagram_separation(backend: str):
    tok = MorphemeTokenizer(dim=DIM, seed=0, mode="osc", backend=backend)

    run_sim = float(to_numpy(cosine_similarity(tok.word_vector("running"), tok.word_vector("run"))))
    hap_sim = float(to_numpy(cosine_similarity(tok.word_vector("happiness"), tok.word_vector("happy"))))
    anagram_sim = abs(float(to_numpy(cosine_similarity(tok.word_vector("stop"), tok.word_vector("pots")))))

    assert run_sim > 0.60, f"running ~ run cosine {run_sim} too low"
    assert hap_sim > 0.60, f"happiness ~ happy cosine {hap_sim} too low"
    assert anagram_sim < 0.20, f"stop !~ pots failed: {anagram_sim}"


@pytest.mark.parametrize("backend", BACKENDS)
def test_algebraic_word_surgery_exact_decode(backend: str):
    tok = MorphemeTokenizer(dim=DIM, seed=0, mode="osc", backend=backend)

    v_unhappy = tok.word_vector("unhappy")
    assert tok.decode_word(tok.swap_prefix(v_unhappy, "re")) == "rehappy"
    assert tok.decode_word(tok.swap_suffix(v_unhappy, "ness")) == "unhappyness"
    assert tok.decode_word(tok.swap_root(v_unhappy, "kind")) == "unkind"
    assert tok.decode_word(tok.strip_affixes(v_unhappy)) == "happy"

    v_composed = tok.compose_word("kind", prefix="un", suffix="ness")
    assert tok.decode_word(v_composed) == "unkindness"

    v_running = tok.word_vector("running")
    assert tok.decode_word(tok.swap_prefix(v_running, "re")) == "rerunning"
    assert tok.decode_word(tok.swap_suffix(v_running, "s")) == "runs"
    assert tok.decode_word(tok.strip_affixes(v_running)) == "run"

    # Mixed-case/code identifier prefix swap should update decoded surface cleanly
    v_code = tok.word_vector("HTTPSConnection")
    m_code = tok.decode_morphemes(v_code)
    assert m_code.kind == "code"
    swapped_code = tok.swap_prefix(v_code, "un")
    assert tok.decode_morphemes(swapped_code).prefixes == ("un",)


@pytest.mark.parametrize("mode", ["osc", "hrr", "ghrr", "qfhr"])
def test_all_four_tokenizer_modes_and_helpers(mode: str):
    assert HolographicMorphemeTokenizer is MorphemeTokenizer
    tok = MorphemeTokenizer(dim=DIM, seed=0, mode=mode, backend="numpy")

    unhappy = tok.word_vector("unhappy")
    happy = tok.word_vector("happy")
    assert float(cosine_similarity(unhappy, happy)) > 0.55

    rec_pref = tok.unbind_role(unhappy, "prefix")
    assert float(cosine_similarity(rec_pref, tok.bytes_vector("un"))) > 0.25

    sims = tok.slot_similarities("unhappy", "happy")
    assert sims["full"] > 0.55
    assert sims["root"] > (0.55 if mode == "qfhr" else 0.70)

    # Batch APIs & iter_vectors
    texts = ["unhappy dogs", "running fast!"]
    mats = tok.encode_batch(texts)
    assert len(mats) == 2
    assert mats[0].shape[1] == DIM
    vecs = list(tok.iter_vectors("hello world"))
    assert len(vecs) == 2

    words_mat = tok.encode_words(["happy", "unhappy"])
    assert words_mat.shape == (2, DIM)

    info = tok.explain("running")
    assert info["root"] == "run"
    assert info["suffixes"] == ("ing",)
    if mode == "osc":
        assert info["roundtrip_ok"] is True
        assert tok.decode_batch(mats) == texts
    else:
        with pytest.raises(NotImplementedError):
            tok.decode(mats[0])
