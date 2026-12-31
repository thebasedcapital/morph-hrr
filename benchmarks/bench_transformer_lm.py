"""Benchmark 3: End-to-End PyTorch Transformer LM (Discrete vs Legacy v0.1.1 vs morph-hrr v1.0).

Trains 3 matched causal Transformers (d_model=128, n_layers=2, n_heads=4) on a
compositional English + Code + Morphological next-token prediction benchmark with:
1. In-distribution validation split (unseen sentence pairings, seen word forms)
2. Zero-shot OOV / novel-morphology test split (genuinely unseen prefix+root+suffix
   combinations such as 'unserializable', 'reoptimize', 'disharmonious',
   'hyperconfigurable', 'underdocumented', 'counterproductive')
3. Typo-corrupted test split (1-char insertions/substitutions/deletions such as
   'runnnning', 'unhapppy', 'connectted')
"""
from __future__ import annotations

import json
import random
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from morph_hrr import segment
from morph_hrr.nn import HoloByteLatentLoss, MorphHRREmbedding, _CausalTransformerBlock


# ---------------------------------------------------------------------------
# Device selection (avoid OOM when GPU free VRAM < 1.5 GB)
# ---------------------------------------------------------------------------

def _select_device() -> torch.device:
    if torch.cuda.is_available():
        try:
            free_bytes, _ = torch.cuda.mem_get_info()
            if free_bytes >= int(1.5 * (1024 ** 3)):
                return torch.device("cuda")
        except Exception:
            pass
    # 2 threads avoids OpenMP barrier overhead on small (B=32, T=6, D=128) tensors.
    torch.set_num_threads(2)
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Legacy v0.1.1 PyTorch-compatible Frontend
# ---------------------------------------------------------------------------

class LegacyV011EmbeddingFrontend(nn.Module):
    """Exact legacy v0.1.1 frontend: Gaussian non-unitary byte_vectors + commutative
    circular convolution + equal-weight 3-slot bundle + linear projection to d_model.
    """

    def __init__(self, d_model: int, hrr_dim: int = 512, seed: int = 0) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.hrr_dim = int(hrr_dim)
        rng = np.random.default_rng(seed)

        raw = rng.normal(size=(256, self.hrr_dim)).astype(np.float32)
        raw /= np.sqrt(np.sum(raw * raw, axis=-1, keepdims=True) + 1e-6)
        self._byte_ffts = np.fft.rfft(raw, axis=-1)

        def _legacy_unitary(s: int) -> np.ndarray:
            r = np.random.default_rng(s)
            spec = np.ones(self.hrr_dim, dtype=np.complex64)
            half = self.hrr_dim // 2
            ph = r.uniform(0.0, 2.0 * np.pi, max(0, half - 1))
            spec[1:half] = np.exp(1j * ph)
            spec[half + 1 :] = np.conj(spec[1:half][::-1])
            if self.hrr_dim % 2 == 0:
                spec[half] = 1.0
            return np.fft.rfft(np.fft.ifft(spec).real.astype(np.float32))

        self._p_role = _legacy_unitary(seed + 1_001)
        self._r_role = _legacy_unitary(seed + 1_002)
        self._s_role = _legacy_unitary(seed + 1_003)
        self._cache: dict[str, np.ndarray] = {}

        self.proj = nn.Sequential(
            nn.Linear(self.hrr_dim, self.d_model),
            nn.LayerNorm(self.d_model),
        )

    @property
    def device(self) -> torch.device:
        return self.proj[0].weight.device

    def _bytes_vec(self, text: str) -> np.ndarray:
        if not text:
            return np.zeros(self.hrr_dim, dtype=np.float32)
        acc = self._byte_ffts[ord(text[0]) % 256].copy()
        for ch in text[1:]:
            acc = acc * self._byte_ffts[ord(ch) % 256]
        v = np.fft.irfft(acc, n=self.hrr_dim).astype(np.float32)
        norm = float(np.sqrt(np.sum(v * v) + 1e-6))
        return (v / norm).astype(np.float32)

    def _word_vec(self, word: str) -> np.ndarray:
        cached = self._cache.get(word)
        if cached is not None:
            return cached
        p, r, s = segment(word)
        pieces = []
        if p:
            pieces.append(self._p_role * np.fft.rfft(self._bytes_vec(p)))
        if r:
            pieces.append(self._r_role * np.fft.rfft(self._bytes_vec(r)))
        if s:
            pieces.append(self._s_role * np.fft.rfft(self._bytes_vec(s)))
        if not pieces:
            vec = self._bytes_vec(word)
        else:
            vec = np.fft.irfft(np.sum(pieces, axis=0), n=self.hrr_dim).astype(np.float32)
            vec = vec / float(np.sqrt(np.sum(vec * vec) + 1e-6))
        self._cache[word] = vec
        return vec

    def encode_batch_tensor(self, batch_tokens: Sequence[Sequence[str]], device: torch.device) -> torch.Tensor:
        bsz = len(batch_tokens)
        seq_len = max(len(s) for s in batch_tokens)
        arr = np.zeros((bsz, seq_len, self.hrr_dim), dtype=np.float32)
        for b, seq in enumerate(batch_tokens):
            for t, tok in enumerate(seq):
                arr[b, t] = self._word_vec(tok)
        return torch.from_numpy(arr).to(device=device)

    def forward(self, x: torch.Tensor | Sequence[Sequence[str]]) -> torch.Tensor:
        if not isinstance(x, torch.Tensor):
            x = self.encode_batch_tensor(x, self.device)
        return self.proj(x)


# ---------------------------------------------------------------------------
# Matched Transformer LM Wrapper (identical backbone across all 3 models)
# ---------------------------------------------------------------------------

class MatchedTransformerLM(nn.Module):
    """Identical 2-layer, 4-head, d_model=128 causal Transformer across frontends."""

    def __init__(
        self,
        frontend_type: str,
        vocab_size: int,
        word_to_id: dict[str, int],
        d_model: int = 128,
        n_layers: int = 2,
        n_heads: int = 4,
        hrr_dim: int = 512,
        max_seq_len: int = 16,
        dropout: float = 0.05,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.frontend_type = frontend_type
        self.word_to_id = word_to_id
        self.unk_id = word_to_id["<UNK>"]
        self.d_model = d_model
        self.vocab_size = vocab_size

        if frontend_type == "discrete":
            self.frontend: nn.Module = nn.Embedding(vocab_size, d_model)
        elif frontend_type == "legacy_v011":
            self.frontend = LegacyV011EmbeddingFrontend(d_model=d_model, hrr_dim=hrr_dim, seed=seed)
        elif frontend_type == "v1_osc_clifford":
            self.frontend = MorphHRREmbedding(
                d_model=d_model,
                hrr_dim=hrr_dim,
                mode="osc",
                seed=seed,
                clifford_morphemes=True,
                dropout=dropout,
            )
        else:
            raise ValueError(f"Unknown frontend_type={frontend_type!r}")

        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [
                _CausalTransformerBlock(d_model, n_heads=n_heads, mlp_ratio=2.0, dropout=dropout)
                for _ in range(n_layers)
            ]
        )
        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        if frontend_type == "v1_osc_clifford":
            self.latent_head = nn.Linear(d_model, hrr_dim)
            self.latent_loss = HoloByteLatentLoss(alpha_mse=1.0, alpha_cos=0.5)
        else:
            self.latent_head = None
            self.latent_loss = None

    def frontend_param_count(self) -> int:
        return sum(p.numel() for p in self.frontend.parameters() if p.requires_grad)

    def forward_encoded(
        self,
        encoded_batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.frontend_type == "discrete":
            h = self.frontend(encoded_batch["ids"])
        elif self.frontend_type == "legacy_v011":
            h = self.frontend(encoded_batch["legacy_hrr"])
        else:
            h = self.frontend(
                encoded_batch["v1_hrr"],
                prefix_ids=encoded_batch["p_ids"],
                suffix_ids=encoded_batch["s_ids"],
            )

        seq_len = h.shape[1]
        pos = torch.arange(seq_len, device=h.device)
        h = self.drop(h + self.pos_emb(pos).unsqueeze(0))
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)
        logits = self.lm_head(h)
        latent_pred = self.latent_head(h) if self.latent_head is not None else None
        return logits, latent_pred


# ---------------------------------------------------------------------------
# Compositional Morphological + Code + English Corpus Builder
# ---------------------------------------------------------------------------

# Each root family defines a domain object + 5 morphological polarity outcomes.
FAMILIES: dict[str, dict[str, str]] = {
    "serial": {"obj": "json", "pos": "valid", "neg": "rejected", "re": "streamed", "excess": "nested", "under": "incomplete"},
    "optimize": {"obj": "pipeline", "pos": "faster", "neg": "slower", "re": "tuned", "excess": "complex", "under": "sluggish"},
    "harmony": {"obj": "chorus", "pos": "peaceful", "neg": "chaotic", "re": "balanced", "excess": "intense", "under": "flat"},
    "configure": {"obj": "cluster", "pos": "ready", "neg": "broken", "re": "updated", "excess": "bloated", "under": "sparse"},
    "document": {"obj": "manual", "pos": "clear", "neg": "obscure", "re": "revised", "excess": "verbose", "under": "missing"},
    "product": {"obj": "output", "pos": "useful", "neg": "harmful", "re": "shipped", "excess": "flooded", "under": "starved"},
    "happy": {"obj": "mood", "pos": "cheerful", "neg": "gloomy", "re": "lifted", "excess": "manic", "under": "muted"},
    "connect": {"obj": "socket", "pos": "online", "neg": "offline", "re": "linked", "excess": "tangled", "under": "weak"},
    "run": {"obj": "worker", "pos": "active", "neg": "halted", "re": "started", "excess": "overheated", "under": "stalled"},
    "valid": {"obj": "schema", "pos": "accepted", "neg": "denied", "re": "checked", "excess": "strict", "under": "fragile"},
    "encode": {"obj": "payload", "pos": "packed", "neg": "corrupt", "re": "wrapped", "excess": "dense", "under": "empty"},
    "compress": {"obj": "archive", "pos": "compact", "neg": "bloated", "re": "shrunk", "excess": "lossy", "under": "raw"},
    "trust": {"obj": "token", "pos": "verified", "neg": "flagged", "re": "audited", "excess": "guarded", "under": "exposed"},
    "load": {"obj": "cache", "pos": "warmed", "neg": "evicted", "re": "fetched", "excess": "thrashing", "under": "cold"},
    "lock": {"obj": "mutex", "pos": "sealed", "neg": "opened", "re": "acquired", "excess": "deadlocked", "under": "racy"},
    "build": {"obj": "binary", "pos": "compiled", "neg": "failed", "re": "linked", "excess": "heavy", "under": "partial"},
}

# Every (root, role) outcome appears in train via seen words, while OOV words are
# genuinely UNSEEN prefix+root+suffix combinations (and typo words have 1-char edits).
MORPH_FORMS: dict[str, dict[str, list[tuple[str, str]]]] = {
    "serial": {
        "train": [("serialize", "pos"), ("serializing", "pos"), ("serialized", "pos"), ("deserialized", "neg"), ("reserialize", "re"), ("overserialized", "excess"), ("underserialized", "under")],
        "oov": [("unserializable", "neg"), ("reserializing", "re"), ("hyperserialized", "excess")],
        "typo": [("seriallize", "pos"), ("deseriallized", "neg")],
    },
    "optimize": {
        "train": [("optimize", "pos"), ("optimizing", "pos"), ("optimized", "pos"), ("unoptimized", "neg"), ("reoptimized", "re"), ("overoptimized", "excess"), ("underoptimized", "under")],
        "oov": [("reoptimize", "re"), ("reoptimizing", "re"), ("misoptimized", "neg")],
        "typo": [("optimizze", "pos"), ("unoptimizd", "neg")],
    },
    "harmony": {
        "train": [("harmony", "pos"), ("harmonious", "pos"), ("harmonize", "pos"), ("unharmonious", "neg"), ("reharmonize", "re"), ("overharmonized", "excess"), ("underharmonized", "under")],
        "oov": [("disharmonious", "neg"), ("disharmony", "neg"), ("reharmonizing", "re")],
        "typo": [("harmmony", "pos"), ("unharmonnious", "neg")],
    },
    "configure": {
        "train": [("configure", "pos"), ("configuring", "pos"), ("configured", "pos"), ("misconfigured", "neg"), ("reconfigure", "re"), ("overconfigured", "excess"), ("underconfigured", "under")],
        "oov": [("hyperconfigurable", "excess"), ("unconfigurable", "neg"), ("reconfiguring", "re")],
        "typo": [("configurre", "pos"), ("misconfigurred", "neg")],
    },
    "document": {
        "train": [("document", "pos"), ("documented", "pos"), ("documenting", "pos"), ("undocumented", "neg"), ("redocument", "re"), ("overdocumented", "excess"), ("underdocument", "under")],
        "oov": [("underdocumented", "under"), ("misdocumented", "neg"), ("redocumenting", "re")],
        "typo": [("docummented", "pos"), ("undocummented", "neg")],
    },
    "product": {
        "train": [("productive", "pos"), ("production", "pos"), ("unproductive", "neg"), ("reproductive", "re"), ("overproductive", "excess"), ("underproductive", "under")],
        "oov": [("counterproductive", "neg"), ("hyperproductive", "excess"), ("reproducing", "re")],
        "typo": [("producttive", "pos"), ("unproducttive", "neg")],
    },
    "happy": {
        "train": [("happy", "pos"), ("happiness", "pos"), ("happily", "pos"), ("unhappy", "neg"), ("rehappy", "re"), ("overhappy", "excess"), ("underhappy", "under")],
        "oov": [("unhappiness", "neg"), ("dishappy", "neg"), ("hyperhappy", "excess")],
        "typo": [("happpy", "pos"), ("unhapppy", "neg")],
    },
    "connect": {
        "train": [("connect", "pos"), ("connecting", "pos"), ("connected", "pos"), ("disconnected", "neg"), ("reconnect", "re"), ("overconnected", "excess"), ("underconnected", "under")],
        "oov": [("reconnecting", "re"), ("unconnected", "neg"), ("hyperconnected", "excess")],
        "typo": [("connectted", "pos"), ("disconnectted", "neg")],
    },
    "run": {
        "train": [("run", "pos"), ("running", "pos"), ("runner", "pos"), ("unrun", "neg"), ("rerun", "re"), ("overrun", "excess"), ("underrun", "under")],
        "oov": [("unrunnable", "neg"), ("rerunning", "re"), ("hyperrunning", "excess")],
        "typo": [("runnnning", "pos"), ("rerunnning", "re")],
    },
    "valid": {
        "train": [("valid", "pos"), ("validate", "pos"), ("validated", "pos"), ("invalid", "neg"), ("revalidate", "re"), ("overvalidated", "excess"), ("undervalidated", "under")],
        "oov": [("unvalidated", "neg"), ("revalidating", "re"), ("hypervalid", "excess")],
        "typo": [("validatted", "pos"), ("invalidd", "neg")],
    },
    "encode": {
        "train": [("encode", "pos"), ("encoding", "pos"), ("encoded", "pos"), ("misencoded", "neg"), ("reencode", "re"), ("overencoded", "excess"), ("underencoded", "under")],
        "oov": [("unencoded", "neg"), ("reencoding", "re"), ("hyperencoded", "excess")],
        "typo": [("encodded", "pos"), ("reencodde", "re")],
    },
    "compress": {
        "train": [("compress", "pos"), ("compressing", "pos"), ("compressed", "pos"), ("uncompressed", "neg"), ("recompress", "re"), ("overcompressed", "excess"), ("undercompressed", "under")],
        "oov": [("incompressible", "neg"), ("recompressing", "re"), ("hypercompressed", "excess")],
        "typo": [("compresssed", "pos"), ("uncompresssed", "neg")],
    },
    "trust": {
        "train": [("trust", "pos"), ("trusted", "pos"), ("trusting", "pos"), ("mistrust", "neg"), ("retrust", "re"), ("overtrusted", "excess"), ("undertrusted", "under")],
        "oov": [("untrusted", "neg"), ("retrusting", "re"), ("hypertrusted", "excess")],
        "typo": [("trustted", "pos"), ("mistrussted", "neg")],
    },
    "load": {
        "train": [("load", "pos"), ("loading", "pos"), ("loaded", "pos"), ("unload", "neg"), ("reload", "re"), ("overloaded", "excess"), ("underloaded", "under")],
        "oov": [("unloaded", "neg"), ("reloading", "re"), ("hyperloaded", "excess")],
        "typo": [("loadded", "pos"), ("reloadded", "re")],
    },
    "lock": {
        "train": [("lock", "pos"), ("locking", "pos"), ("locked", "pos"), ("unlock", "neg"), ("relock", "re"), ("overlocked", "excess"), ("underlocked", "under")],
        "oov": [("unlocked", "neg"), ("relocking", "re"), ("hyperlocked", "excess")],
        "typo": [("lockked", "pos"), ("unlockked", "neg")],
    },
    "build": {
        "train": [("build", "pos"), ("building", "pos"), ("builder", "pos"), ("unbuilt", "neg"), ("rebuild", "re"), ("overbuilt", "excess"), ("underbuilt", "under")],
        "oov": [("rebuilding", "re"), ("misbuilt", "neg"), ("hyperbuilt", "excess")],
        "typo": [("buildding", "pos"), ("rebuildd", "re")],
    },
}


def _make_sentence(root: str, surface: str, role: str, template_idx: int) -> tuple[list[str], int, int]:
    """Return (tokens, outcome_pos, obj_pos) where outcome & obj depend directly on surface."""
    fam = FAMILIES[root]
    obj = fam["obj"]
    outcome = fam[role]

    if template_idx == 0:
        seq = ["the", surface, "->", outcome, "for", obj]
    elif template_idx == 1:
        seq = ["check", surface, "->", outcome, "on", obj]
    elif template_idx == 2:
        seq = ["eval", surface, "->", outcome, "of", obj]
    else:
        seq = ["test", surface, "->", outcome, "in", obj]
    # Predicting seq[3] (outcome) from ["the", surface, "->"] AND seq[5] (obj)
    return seq, 3, 5


def build_datasets(seed: int = 0) -> dict[str, Any]:
    rng = random.Random(seed)
    train_seqs: list[tuple[list[str], int, int]] = []
    val_id_seqs: list[tuple[list[str], int, int]] = []
    oov_seqs: list[tuple[list[str], int, int]] = []
    typo_seqs: list[tuple[list[str], int, int]] = []

    # Rotate which template is held out for val_id so EVERY template word appears heavily in train
    idx_counter = 0
    for root, spec in MORPH_FORMS.items():
        for surface, role in spec["train"]:
            held_t = idx_counter % 4
            idx_counter += 1
            for t_idx in range(4):
                item = _make_sentence(root, surface, role, t_idx)
                if t_idx == held_t:
                    val_id_seqs.append(item)
                else:
                    train_seqs.append(item)

        for surface, role in spec["oov"]:
            for t_idx in range(4):
                oov_seqs.append(_make_sentence(root, surface, role, t_idx))

        for surface, role in spec["typo"]:
            for t_idx in range(4):
                typo_seqs.append(_make_sentence(root, surface, role, t_idx))

    vocab_words = sorted({tok for seq, _, _ in train_seqs for tok in seq})
    vocab = ["<PAD>", "<UNK>", *vocab_words]
    word_to_id = {w: i for i, w in enumerate(vocab)}

    oov_words = {s for spec in MORPH_FORMS.values() for s, _ in spec["oov"]}
    typo_words = {s for spec in MORPH_FORMS.values() for s, _ in spec["typo"]}
    assert not (oov_words & set(vocab)), f"OOV leak: {oov_words & set(vocab)}"
    assert not (typo_words & set(vocab)), f"Typo leak: {typo_words & set(vocab)}"

    rng.shuffle(train_seqs)
    return {
        "vocab": vocab,
        "word_to_id": word_to_id,
        "train": train_seqs,
        "val_id": val_id_seqs,
        "test_oov": oov_seqs,
        "test_typo": typo_seqs,
        "n_oov_unique": len(oov_words),
        "n_typo_unique": len(typo_words),
    }


def _prepare_batches(
    dataset: list[tuple[list[str], int, int]],
    word_to_id: dict[str, int],
    v1_frontend: MorphHRREmbedding,
    legacy_frontend: LegacyV011EmbeddingFrontend,
    device: torch.device,
    batch_size: int = 32,
) -> list[dict[str, Any]]:
    unk_id = word_to_id["<UNK>"]
    batches: list[dict[str, Any]] = []
    for start in range(0, len(dataset), batch_size):
        chunk = dataset[start : start + batch_size]
        inp_tokens = [seq[:-1] for seq, _, _ in chunk]
        tgt_tokens = [seq[1:] for seq, _, _ in chunk]
        bsz = len(chunk)
        seq_len = len(inp_tokens[0])

        ids = torch.tensor(
            [[word_to_id.get(w, unk_id) for w in seq] for seq in inp_tokens],
            dtype=torch.long,
            device=device,
        )
        tgt_ids = torch.tensor(
            [[word_to_id.get(w, unk_id) for w in seq] for seq in tgt_tokens],
            dtype=torch.long,
            device=device,
        )
        v1_hrr, p_ids, s_ids = v1_frontend.encode_tokens(inp_tokens, device=device)
        tgt_hrr, _, _ = v1_frontend.encode_tokens(tgt_tokens, device=device)
        leg_hrr = legacy_frontend.encode_batch_tensor(inp_tokens, device=device)

        batches.append(
            {
                "ids": ids,
                "tgt_ids": tgt_ids,
                "v1_hrr": v1_hrr,
                "p_ids": p_ids,
                "s_ids": s_ids,
                "tgt_hrr": tgt_hrr,
                "legacy_hrr": leg_hrr,
                "outcome_pos": chunk[0][1] - 1,  # 2
                "obj_pos": chunk[0][2] - 1,      # 4
                "bsz": bsz,
                "seq_len": seq_len,
            }
        )
    return batches


def _evaluate_batches(
    model: MatchedTransformerLM,
    batches: list[dict[str, Any]],
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    correct_all = 0
    out_top1 = 0
    out_top5 = 0
    obj_top1 = 0
    n_items = 0

    with torch.no_grad():
        for b in batches:
            logits, _ = model.forward_encoded(b)
            tgt = b["tgt_ids"]
            loss = F.cross_entropy(
                logits.reshape(-1, model.vocab_size),
                tgt.reshape(-1),
                reduction="sum",
            )
            preds = logits.argmax(dim=-1)
            total_loss += float(loss.item())
            total_tokens += int(tgt.numel())
            correct_all += int((preds == tgt).sum().item())

            op = b["outcome_pos"]
            obp = b["obj_pos"]
            top5 = logits[:, op, :].topk(5, dim=-1).indices
            gold_out = tgt[:, op]
            out_top1 += int((top5[:, 0] == gold_out).sum().item())
            out_top5 += int((top5 == gold_out.unsqueeze(1)).any(dim=1).sum().item())
            obj_top1 += int((preds[:, obp] == tgt[:, obp]).sum().item())
            n_items += b["bsz"]

    return {
        "loss": round(total_loss / max(total_tokens, 1), 4),
        "all_token_acc": round(correct_all / max(total_tokens, 1), 4),
        "outcome_top1_acc": round(out_top1 / max(n_items, 1), 4),
        "outcome_top5_acc": round(out_top5 / max(n_items, 1), 4),
        "root_domain_obj_top1_acc": round(obj_top1 / max(n_items, 1), 4),
    }


def _train_model(
    frontend_type: str,
    data: dict[str, Any],
    device: torch.device,
    epochs: int = 50,
    lr: float = 3e-3,
    seed: int = 42,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    vocab = data["vocab"]
    word_to_id = data["word_to_id"]

    model = MatchedTransformerLM(
        frontend_type=frontend_type,
        vocab_size=len(vocab),
        word_to_id=word_to_id,
        d_model=128,
        n_layers=2,
        n_heads=4,
        hrr_dim=512,
        max_seq_len=16,
        dropout=0.05,
        seed=seed,
    ).to(device)

    # Pre-encode splits for deterministic speed without changing math
    v1_ref = (
        model.frontend
        if frontend_type == "v1_osc_clifford"
        else MorphHRREmbedding(128, 512, mode="osc", seed=seed).to(device)
    )
    leg_ref = (
        model.frontend
        if frontend_type == "legacy_v011"
        else LegacyV011EmbeddingFrontend(128, 512, seed=seed).to(device)
    )

    val_batches = _prepare_batches(data["val_id"], word_to_id, v1_ref, leg_ref, device)
    oov_batches = _prepare_batches(data["test_oov"], word_to_id, v1_ref, leg_ref, device)
    typo_batches = _prepare_batches(data["test_typo"], word_to_id, v1_ref, leg_ref, device)

    # Precompute training batch tensors per epoch order
    train_data = data["train"]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    # Encode all unique training items once, then slice/collate per epoch
    all_train_encoded = _prepare_batches(train_data, word_to_id, v1_ref, leg_ref, device, batch_size=len(train_data))[0]
    n_train = len(train_data)
    rng = np.random.default_rng(seed)

    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        perm = torch.from_numpy(rng.permutation(n_train)).to(device)
        for start in range(0, n_train, 32):
            idx = perm[start : start + 32]
            batch = {
                "ids": all_train_encoded["ids"][idx],
                "tgt_ids": all_train_encoded["tgt_ids"][idx],
                "v1_hrr": all_train_encoded["v1_hrr"][idx],
                "p_ids": all_train_encoded["p_ids"][idx],
                "s_ids": all_train_encoded["s_ids"][idx],
                "tgt_hrr": all_train_encoded["tgt_hrr"][idx],
                "legacy_hrr": all_train_encoded["legacy_hrr"][idx],
            }
            logits, latent_pred = model.forward_encoded(batch)
            loss = F.cross_entropy(
                logits.reshape(-1, model.vocab_size),
                batch["tgt_ids"].reshape(-1),
            )
            if latent_pred is not None and model.latent_loss is not None:
                loss = loss + 0.25 * model.latent_loss(latent_pred, batch["tgt_hrr"])

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        scheduler.step()

    train_sec = time.perf_counter() - t0
    val_id = _evaluate_batches(model, val_batches)
    test_oov = _evaluate_batches(model, oov_batches)
    test_typo = _evaluate_batches(model, typo_batches)

    unitary_err = None
    if frontend_type == "v1_osc_clifford" and model.frontend.morpheme_emb is not None:
        unitary_err = model.frontend.morpheme_emb.unitary_error()

    return {
        "frontend_params": model.frontend_param_count(),
        "total_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "train_sec": round(train_sec, 2),
        "in_distribution_val": val_id,
        "zero_shot_oov": test_oov,
        "typo_corrupted": test_typo,
        "clifford_unitary_error": unitary_err,
    }


def run_benchmark(seed: int = 42) -> dict[str, Any]:
    device = _select_device()
    data = build_datasets(seed=seed)

    results: dict[str, Any] = {}
    for ft in ("discrete", "legacy_v011", "v1_osc_clifford"):
        results[ft] = _train_model(ft, data, device=device, epochs=50, lr=3e-3, seed=seed)

    return {
        "device": str(device),
        "vocab_size": len(data["vocab"]),
        "n_train_sequences": len(data["train"]),
        "n_val_id_sequences": len(data["val_id"]),
        "n_oov_sequences": len(data["test_oov"]),
        "n_typo_sequences": len(data["test_typo"]),
        "n_oov_unique_words": data["n_oov_unique"],
        "n_typo_unique_words": data["n_typo_unique"],
        "architecture": {"d_model": 128, "n_layers": 2, "n_heads": 4, "hrr_dim": 512, "epochs": 50},
        "models": results,
    }


def main() -> None:
    res = run_benchmark()
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
