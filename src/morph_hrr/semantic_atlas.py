"""Universal Clifford-Torus Strictly-Unitary Semantic Morpheme Atlas
(inspired by Clifford-VAE, Abid & Furlong, arXiv:2609.28409).

Solves the limitation that random unitary morpheme vectors have zero semantic
similarity (``cos("un-", "non-") == 0.0``) while preserving:
- Exact unit FFT magnitude ``|rfft(v)| == 1.0`` at every optimization step
  (zero projection drift via intrinsic torus phase optimization).
- Exact algebraic invertibility ``cos(unbind(bind(a, b), b), a) > 0.99999``.
- Compact ``.npz`` persistence storing only Fourier phase angles & DC/Nyquist signs.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


# 58 curated linguistic equivalence families (strictly disjoint morphemes).
DEFAULT_MORPHEME_FAMILIES: dict[str, tuple[str, ...]] = {
    "negation": ("un", "in", "im", "il", "ir", "non", "dis", "anti", "de"),
    "support_pro": ("pro", "bene", "eu", "good", "well"),
    "bad_wrong": ("mal", "mis", "dys", "bad", "ill"),
    "repetition": ("re", "retro", "again", "back"),
    "small_size": ("micro", "mini", "nano", "pico", "hypo", "sub", "under", "little"),
    "large_size": ("macro", "mega", "giga", "super", "hyper", "ultra", "over", "maxi", "supra", "arch"),
    "before_time": ("pre", "fore", "ante", "proto", "prior"),
    "after_time": ("post", "after", "meta", "later"),
    "agentive": ("er", "or", "ist", "ant", "ent", "eer", "ian"),
    "abstraction": ("ness", "ity", "ment", "tion", "ation", "sion", "hood", "ship", "ance", "ence"),
    "capability": ("able", "ible", "worthy"),
    "causative": ("ize", "ise", "ify", "ate", "en"),
    "full_quality": ("ful", "ous", "ious", "eous", "ive", "ic", "ical", "ary"),
    "lacking": ("less", "free", "void", "without"),
    "manner_like": ("like", "ish", "esque", "oid", "ly", "wise"),
    "direction_ward": ("ward", "wards", "toward"),
    "together_with": ("co", "con", "com", "syn", "sym", "with"),
    "apart_away": ("ab", "abs", "apo", "away", "apart"),
    "across_between": ("inter", "trans", "dia", "per", "cross"),
    "inside_within": ("intra", "endo", "inner", "within"),
    "outside_beyond": ("extra", "exo", "ecto", "out", "outer", "beyond"),
    "around_near": ("circum", "peri", "para", "ambi", "around"),
    "above_up": ("up", "sur", "epi", "high", "above"),
    "below_down": ("down", "infra", "low", "below"),
    "one_single": ("mono", "uni", "sol", "single", "one"),
    "two_double": ("bi", "di", "du", "duo", "twin", "two"),
    "three_triple": ("tri", "ter", "three"),
    "four_quad": ("quad", "tetra", "four"),
    "half_partial": ("semi", "hemi", "demi", "half"),
    "many_multi": ("poly", "multi", "pluri", "myria", "many"),
    "all_every": ("omni", "pan", "holo", "all", "every"),
    "self_auto": ("auto", "self", "ego", "ipse"),
    "other_diff": ("hetero", "allo", "xeno", "other", "diff"),
    "same_equal": ("homo", "iso", "equi", "par", "same", "equal"),
    "new_young": ("neo", "nov", "new", "fresh"),
    "old_ancient": ("paleo", "archae", "sen", "old", "ancient"),
    "false_fake": ("pseudo", "quasi", "crypto", "false", "fake"),
    "true_real": ("ver", "orth", "real", "true"),
    "life_bio": ("bio", "viv", "vit", "life", "live"),
    "death_necro": ("necro", "mort", "thanat", "dead", "death"),
    "earth_geo": ("geo", "terr", "earth", "land", "ground"),
    "water_hydro": ("hydro", "aqua", "mari", "water", "sea"),
    "fire_pyro": ("pyro", "ign", "fire", "flame"),
    "far_tele": ("tele", "far", "dist"),
    "near_prox": ("prox", "near", "close"),
    "write_graph": ("graph", "gram", "scrib", "script", "write"),
    "time_chron": ("chron", "temp", "time"),
    "sound_phon": ("phon", "son", "aud", "sound", "voice"),
    "heat_thermo": ("thermo", "calor", "heat", "warm"),
    "cold_cryo": ("cryo", "frig", "gel", "cold", "ice"),
    "mind_psych": ("psych", "cogn", "noet", "mind", "think"),
    "light_photo": ("photo", "luc", "lum", "light"),
    "dark_nyct": ("nyct", "obscur", "dark", "night"),
    "see_vis": ("scop", "vis", "vid", "spect", "see", "look"),
    "speak_dict": ("log", "loc", "dict", "speak", "say", "word"),
    "move_kine": ("kine", "mot", "mob", "migr", "move"),
    "love_phil": ("phil", "am", "love", "friend"),
    "fear_phob": ("phob", "phobia", "fear", "dread"),
    "study_ology": ("ology", "logy", "nomy", "study", "science"),
    "measure_meter": ("meter", "metr", "metric", "measure"),
    "fast_tachy": ("tachy", "veloc", "fast", "quick", "rapid"),
    "slow_brady": ("brady", "tard", "slow"),
    "number_arith": ("arithm", "numer", "count", "number"),
    "star_astro": ("astro", "stell", "cosm", "star", "space"),
}

DEFAULT_ANTONYM_PAIRS: tuple[tuple[str, str], ...] = (
    ("negation", "support_pro"),
    ("support_pro", "bad_wrong"),
    ("small_size", "large_size"),
    ("before_time", "after_time"),
    ("full_quality", "lacking"),
    ("together_with", "apart_away"),
    ("inside_within", "outside_beyond"),
    ("above_up", "below_down"),
    ("one_single", "many_multi"),
    ("self_auto", "other_diff"),
    ("same_equal", "other_diff"),
    ("new_young", "old_ancient"),
    ("false_fake", "true_real"),
    ("life_bio", "death_necro"),
    ("water_hydro", "fire_pyro"),
    ("far_tele", "near_prox"),
    ("heat_thermo", "cold_cryo"),
    ("light_photo", "dark_nyct"),
    ("love_phil", "fear_phob"),
    ("fast_tachy", "slow_brady"),
)


def _normalize_morpheme_key(m: str) -> str:
    s = m.strip().lower()
    if s.startswith("-") and len(s) > 1:
        s = s[1:]
    if s.endswith("-") and len(s) > 1:
        s = s[:-1]
    return s


@dataclass
class CliffordSemanticAtlas:
    """Strictly-unitary semantic morpheme atlas on the Clifford torus ``T^{D/2}``.

    Every morpheme is parameterized solely by its Fourier phase angles
    ``theta in [0, 2*pi)^{D/2 - 1}`` and +/-1 DC/Nyquist signs so ``|rfft(v)| == 1.0``
    holds identically at every step without projection.
    """

    dim: int = 512
    seed: int = 0
    families: Mapping[str, Sequence[str]] | None = None
    antonym_pairs: Sequence[tuple[str, str]] | None = None

    def __post_init__(self) -> None:
        if self.dim < 16:
            raise ValueError(f"dim must be >= 16, got {self.dim}")
        self.dim = int(self.dim)
        self.seed = int(self.seed)
        self.is_even = (self.dim % 2) == 0
        self.n_phases = (self.dim // 2 - 1) if self.is_even else (self.dim // 2)

        fam_src = DEFAULT_MORPHEME_FAMILIES if self.families is None else self.families
        ant_src = DEFAULT_ANTONYM_PAIRS if self.antonym_pairs is None else self.antonym_pairs

        # Deduplicate morphemes cleanly while preserving deterministic order.
        morphemes: list[str] = []
        family_names: list[str] = []
        family_ids: list[int] = []
        seen: set[str] = set()
        fam_to_id: dict[str, int] = {}

        for fname, members in fam_src.items():
            fid = fam_to_id.setdefault(fname, len(family_names))
            if fid == len(family_names):
                family_names.append(fname)
            for raw_m in members:
                m = _normalize_morpheme_key(raw_m)
                if not m or m in seen:
                    continue
                seen.add(m)
                morphemes.append(m)
                family_ids.append(fid)

        self.morphemes: tuple[str, ...] = tuple(morphemes)
        self.morpheme_to_idx: dict[str, int] = {m: i for i, m in enumerate(self.morphemes)}
        self.family_names: tuple[str, ...] = tuple(family_names)
        self.family_to_id: dict[str, int] = fam_to_id
        self.family_ids: np.ndarray = np.asarray(family_ids, dtype=np.int32)
        self.antonym_id_pairs: tuple[tuple[int, int], ...] = tuple(
            (fam_to_id[a], fam_to_id[b])
            for a, b in ant_src
            if a in fam_to_id and b in fam_to_id and a != b
        )

        n = len(self.morphemes)
        rng = np.random.default_rng(self.seed)
        self.phases: np.ndarray = rng.uniform(0.0, 2.0 * np.pi, size=(n, self.n_phases)).astype(np.float64)
        self.dc_sign: np.ndarray = rng.choice((-1.0, 1.0), size=(n,)).astype(np.float64)
        self.nyq_sign: np.ndarray | None = (
            rng.choice((-1.0, 1.0), size=(n,)).astype(np.float64) if self.is_even else None
        )
        self.is_fitted: bool = False
        self._vec_cache: np.ndarray | None = None

    def _build_pair_masks(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(self.morphemes)
        fid = self.family_ids
        same_fam = fid[:, None] == fid[None, :]
        eye = np.eye(n, dtype=bool)
        syn_mask = same_fam & (~eye)

        ant_mask = np.zeros((n, n), dtype=bool)
        for f1, f2 in self.antonym_id_pairs:
            m1 = fid == f1
            m2 = fid == f2
            ant_mask |= np.outer(m1, m2) | np.outer(m2, m1)

        unrel_mask = (~same_fam) & (~ant_mask) & (~eye)
        return syn_mask, ant_mask, unrel_mask

    def _cosine_matrix(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute exact cosine matrix ``C`` and ``(cos_p, sin_p)`` from phase angles."""
        cos_p = np.cos(self.phases)
        sin_p = np.sin(self.phases)
        inner = 2.0 * (cos_p @ cos_p.T + sin_p @ sin_p.T)
        dc_term = np.outer(self.dc_sign, self.dc_sign)
        if self.nyq_sign is not None:
            nyq_term = np.outer(self.nyq_sign, self.nyq_sign)
            c_mat = (dc_term + nyq_term + inner) / float(self.dim)
        else:
            c_mat = (dc_term + inner) / float(self.dim)
        return c_mat, cos_p, sin_p

    def _materialize_vectors(self) -> np.ndarray:
        """Convert phase angles & signs to strictly unitary float32 vectors via ``irfft``."""
        n = len(self.morphemes)
        n_rfft = self.dim // 2 + 1
        spec = np.empty((n, n_rfft), dtype=np.complex128)
        spec[:, 0] = self.dc_sign
        spec[:, 1 : 1 + self.n_phases] = np.cos(self.phases) + 1j * np.sin(self.phases)
        if self.nyq_sign is not None:
            spec[:, -1] = self.nyq_sign
        vecs = np.fft.irfft(spec, n=self.dim, axis=-1).astype(np.float32)
        return vecs

    def _vectors(self) -> np.ndarray:
        if self._vec_cache is None:
            self._vec_cache = self._materialize_vectors()
        return self._vec_cache

    def fit(
        self,
        steps: int = 200,
        lr: float = 0.08,
        syn_target: float = 0.78,
        ant_target: float = -0.22,
        use_torch: bool = False,
    ) -> dict[str, float]:
        """Optimize morpheme phase angles on the Clifford torus ``T^{D/2}``.

        Uses Riemannian Adam directly on Fourier phase angles ``theta`` (pure NumPy
        by default, or optional PyTorch ``CliffordTorusEmbedding`` when ``use_torch=True``).
        """
        if len(self.morphemes) == 0:
            self.is_fitted = True
            return {
                "unitary_error": 0.0,
                "mean_synonym_cos": 0.0,
                "mean_unrelated_cos": 0.0,
                "mean_antonym_cos": 0.0,
                "loss": 0.0,
            }

        syn_mask, ant_mask, unrel_mask = self._build_pair_masks()
        n_syn = max(1, int(syn_mask.sum()))
        n_ant = max(1, int(ant_mask.sum()))
        n_unrel = max(1, int(unrel_mask.sum()))

        if use_torch:
            loss_val = self._fit_torch(
                steps=steps,
                lr=lr,
                syn_target=syn_target,
                ant_target=ant_target,
                syn_mask=syn_mask,
                ant_mask=ant_mask,
                unrel_mask=unrel_mask,
                n_syn=n_syn,
                n_ant=n_ant,
                n_unrel=n_unrel,
            )
        else:
            loss_val = self._fit_numpy(
                steps=steps,
                lr=lr,
                syn_target=syn_target,
                ant_target=ant_target,
                syn_mask=syn_mask,
                ant_mask=ant_mask,
                unrel_mask=unrel_mask,
                n_syn=n_syn,
                n_ant=n_ant,
                n_unrel=n_unrel,
            )

        self._vec_cache = None
        self.is_fitted = True

        c_mat, _, _ = self._cosine_matrix()
        return {
            "unitary_error": self.unitary_error(),
            "mean_synonym_cos": float(c_mat[syn_mask].mean()) if syn_mask.any() else 0.0,
            "mean_unrelated_cos": float(c_mat[unrel_mask].mean()) if unrel_mask.any() else 0.0,
            "mean_antonym_cos": float(c_mat[ant_mask].mean()) if ant_mask.any() else 0.0,
            "loss": float(loss_val),
        }

    def _fit_numpy(
        self,
        steps: int,
        lr: float,
        syn_target: float,
        ant_target: float,
        syn_mask: np.ndarray,
        ant_mask: np.ndarray,
        unrel_mask: np.ndarray,
        n_syn: int,
        n_ant: int,
        n_unrel: int,
    ) -> float:
        w_syn = 1.2 / float(n_syn)
        w_ant = (0.9 / float(n_ant)) if ant_mask.any() else 0.0
        w_unrel = 0.8 / float(n_unrel)

        # Precompute weight & target matrices in float32 for fast SIMD BLAS
        W = np.zeros_like(syn_mask, dtype=np.float32)
        T = np.zeros_like(syn_mask, dtype=np.float32)
        W[syn_mask] = w_syn
        T[syn_mask] = syn_target
        if ant_mask.any():
            W[ant_mask] = w_ant
            T[ant_mask] = ant_target
        W[unrel_mask] = w_unrel
        T[unrel_mask] = 0.0

        dc_nyq = np.outer(self.dc_sign, self.dc_sign).astype(np.float32)
        if self.nyq_sign is not None:
            dc_nyq += np.outer(self.nyq_sign, self.nyq_sign).astype(np.float32)

        inv_dim = np.float32(1.0 / float(self.dim))
        two_inv_dim = np.float32(2.0 / float(self.dim))
        inv_d_scale = np.float32(4.0 / float(self.dim))
        grad_scale = np.float32(float(len(self.morphemes)) * 0.25)

        phases = self.phases.astype(np.float32)
        n_ph = self.n_phases
        m = np.zeros_like(phases)
        v = np.zeros_like(phases)
        beta1, beta2, eps = np.float32(0.9), np.float32(0.999), np.float32(1e-8)
        one_minus_b1 = np.float32(1.0 - 0.9)
        one_minus_b2 = np.float32(1.0 - 0.999)
        two_pi = np.float32(2.0 * np.pi)
        last_loss = 0.0

        for step in range(1, int(steps) + 1):
            cos_p = np.cos(phases)
            sin_p = np.sin(phases)
            P = np.concatenate((cos_p, sin_p), axis=1)
            c_mat = dc_nyq * inv_dim + (P @ P.T) * two_inv_dim
            diff = c_mat - T
            g_mat = W * diff
            if step == steps:
                last_loss = float(np.sum(g_mat * diff))

            GP = g_mat @ P
            g_cos = GP[:, :n_ph]
            g_sin = GP[:, n_ph:]
            grad = -inv_d_scale * (sin_p * g_cos - cos_p * g_sin) * grad_scale

            m = beta1 * m + one_minus_b1 * grad
            v = beta2 * v + one_minus_b2 * (grad * grad)
            m_hat = m / np.float32(1.0 - 0.9 ** step)
            v_hat = v / np.float32(1.0 - 0.999 ** step)

            cur_lr = np.float32(
                lr * (0.2 + 0.8 * 0.5 * (1.0 + np.cos(np.pi * (step - 1) / max(1, steps))))
            )
            phases = np.mod(phases - cur_lr * m_hat / (np.sqrt(v_hat) + eps), two_pi)

        self.phases = phases.astype(np.float64)
        return last_loss

    def _fit_torch(
        self,
        steps: int,
        lr: float,
        syn_target: float,
        ant_target: float,
        syn_mask: np.ndarray,
        ant_mask: np.ndarray,
        unrel_mask: np.ndarray,
        n_syn: int,
        n_ant: int,
        n_unrel: int,
    ) -> float:
        import torch
        import torch.nn.functional as F
        from .nn import CliffordTorusEmbedding

        emb = CliffordTorusEmbedding(len(self.morphemes), self.dim, seed=self.seed)
        with torch.no_grad():
            emb.phases.copy_(torch.from_numpy(self.phases.astype(np.float32)))
            emb.dc_sign.copy_(torch.from_numpy(self.dc_sign[:, None].astype(np.float32)))
            if self.nyq_sign is not None and hasattr(emb, "nyq_sign"):
                emb.nyq_sign.copy_(torch.from_numpy(self.nyq_sign[:, None].astype(np.float32)))

        syn_t = torch.from_numpy(syn_mask)
        ant_t = torch.from_numpy(ant_mask)
        unrel_t = torch.from_numpy(unrel_mask)

        opt = torch.optim.Adam([emb.phases], lr=lr)
        last_loss = 0.0
        for _ in range(int(steps)):
            opt.zero_grad()
            w = F.normalize(emb.weight, p=2, dim=-1)
            c_mat = w @ w.T
            loss = 1.2 * ((c_mat[syn_t] - syn_target) ** 2).mean()
            if ant_mask.any():
                loss = loss + 0.9 * ((c_mat[ant_t] - ant_target) ** 2).mean()
            loss = loss + 0.8 * (c_mat[unrel_t] ** 2).mean()
            loss.backward()
            opt.step()
            last_loss = float(loss.item())

        with torch.no_grad():
            self.phases = np.mod(emb.phases.detach().cpu().numpy().astype(np.float64), 2.0 * np.pi)
        return last_loss

    def unitary_error(self) -> float:
        """Return ``max ||rfft(v)| - 1.0|`` across all morpheme vectors."""
        vecs = self._vectors()
        if vecs.shape[0] == 0:
            return 0.0
        spec = np.fft.rfft(vecs, axis=-1)
        return float(np.max(np.abs(np.abs(spec) - 1.0)))

    def encode_morpheme(self, m: str) -> np.ndarray | None:
        """Return the strictly-unitary ``(dim,)`` vector for ``m``, or ``None`` if absent."""
        key = _normalize_morpheme_key(m)
        idx = self.morpheme_to_idx.get(key)
        if idx is None:
            return None
        return self._vectors()[idx].copy()

    def _resolve_vec(self, item: str | np.ndarray) -> np.ndarray:
        if isinstance(item, str):
            v = self.encode_morpheme(item)
            if v is None:
                raise KeyError(f"Morpheme {item!r} not found in CliffordSemanticAtlas.")
            return v
        return np.asarray(item, dtype=np.float32).reshape(-1)

    def similarity(self, m1: str | np.ndarray, m2: str | np.ndarray) -> float:
        """Cosine similarity between two morphemes or vectors."""
        v1 = self._resolve_vec(m1)
        v2 = self._resolve_vec(m2)
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 < 1e-12 or n2 < 1e-12:
            return 0.0
        return float(np.dot(v1, v2) / (n1 * n2))

    def bind(self, a: str | np.ndarray, b: str | np.ndarray) -> np.ndarray:
        """Exact unitary circular convolution ``irfft(rfft(a) * rfft(b))``."""
        va = self._resolve_vec(a)
        vb = self._resolve_vec(b)
        fa = np.fft.rfft(va.astype(np.float64))
        fb = np.fft.rfft(vb.astype(np.float64))
        return np.fft.irfft(fa * fb, n=self.dim).astype(np.float32)

    def unbind(self, bound: str | np.ndarray, key: str | np.ndarray) -> np.ndarray:
        """Exact unitary circular correlation ``irfft(rfft(bound) * conj(rfft(key)))``."""
        vb = self._resolve_vec(bound)
        vk = self._resolve_vec(key)
        fb = np.fft.rfft(vb.astype(np.float64))
        fk = np.fft.rfft(vk.astype(np.float64))
        return np.fft.irfft(fb * np.conj(fk), n=self.dim).astype(np.float32)

    def nearest(self, query: str | np.ndarray, top_k: int = 5) -> list[tuple[str, float]]:
        """Return top-K nearest morphemes in the atlas by cosine similarity."""
        q = self._resolve_vec(query)
        qn = float(np.linalg.norm(q))
        if qn < 1e-12:
            return []
        vecs = self._vectors()
        norms = np.linalg.norm(vecs, axis=-1)
        sims = (vecs @ q) / (np.maximum(norms, 1e-12) * qn)
        order = np.argsort(-sims)[: int(top_k)]
        return [(self.morphemes[int(i)], float(sims[int(i)])) for i in order]

    def save(self, path: str | Path) -> Path:
        """Persist atlas compactly to ``.npz`` (storing only Fourier phase angles & signs)."""
        p = Path(path)
        ant_arr = np.asarray(self.antonym_id_pairs, dtype=np.int32).reshape(-1, 2)
        nyq = self.nyq_sign if self.nyq_sign is not None else np.zeros((0,), dtype=np.float32)
        np.savez_compressed(
            p,
            dim=np.asarray([self.dim], dtype=np.int32),
            seed=np.asarray([self.seed], dtype=np.int32),
            is_fitted=np.asarray([1 if self.is_fitted else 0], dtype=np.int8),
            phases=self.phases.astype(np.float32),
            dc_sign=self.dc_sign.astype(np.float32),
            nyq_sign=nyq.astype(np.float32),
            morphemes=np.asarray(self.morphemes),
            family_names=np.asarray(self.family_names),
            family_ids=self.family_ids,
            antonym_id_pairs=ant_arr,
        )
        return p

    @classmethod
    def load(cls, path: str | Path) -> "CliffordSemanticAtlas":
        """Load a saved ``CliffordSemanticAtlas`` from ``.npz``."""
        with np.load(Path(path), allow_pickle=False) as data:
            dim = int(data["dim"][0])
            seed = int(data["seed"][0])
            morphemes = tuple(str(x) for x in data["morphemes"].tolist())
            family_names = tuple(str(x) for x in data["family_names"].tolist())
            family_ids = data["family_ids"].astype(np.int32)
            ant_arr = data["antonym_id_pairs"]

            fam_dict: dict[str, list[str]] = {fn: [] for fn in family_names}
            for m, fid in zip(morphemes, family_ids):
                fam_dict[family_names[int(fid)]].append(m)
            ant_pairs = [
                (family_names[int(a)], family_names[int(b)])
                for a, b in ant_arr.tolist()
            ]

            atlas = cls(dim=dim, seed=seed, families=fam_dict, antonym_pairs=ant_pairs)
            atlas.phases = data["phases"].astype(np.float64)
            atlas.dc_sign = data["dc_sign"].astype(np.float64)
            nyq = data["nyq_sign"]
            atlas.nyq_sign = nyq.astype(np.float64) if nyq.size > 0 else None
            atlas.is_fitted = bool(int(data["is_fitted"][0]))
            atlas._vec_cache = None
            return atlas


__all__ = [
    "DEFAULT_MORPHEME_FAMILIES",
    "DEFAULT_ANTONYM_PAIRS",
    "CliffordSemanticAtlas",
]
