"""Dependency-free morphological, morphophonological, and code-identifier segmenter.

Provides:
- ``MorphemeAnalysis``: structured morphological decomposition with canonical root,
  outer-to-inner prefixes, inner-to-outer suffixes, reversible edit tags, token kind,
  and compound subword analyses for code identifiers.
- ``analyze(word, recursive=True, morphophonology=True)``: full analysis with English
  morphophonological stem restoration (consonant undoubling, ``i -> y``, silent-``e``)
  and code identifier splitting (camelCase, PascalCase, snake_case, kebab-case, etc.).
- ``split_identifier(token)``: splits code identifiers into subword parts.
- ``segment(word, morphophonology=True, recursive=True)``: backwards-compatible
  ``(prefix, root, suffix)`` API.
- ``Segmenter`` protocol for pluggable custom segmenters (other languages, BPE, etc.).
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Protocol, runtime_checkable

# Keep roots at least this long after affix removal (avoids eating short words).
MIN_ROOT = 3

# High-precision derivational and productive prefixes.
PREFIXES: tuple[str, ...] = (
    "anti", "arch", "auto", "back", "bi", "bio", "circum", "co", "contra",
    "counter", "cyber", "de", "dis", "down", "extra", "fore", "geo", "hemi",
    "hyper", "hypo", "il", "im", "in", "inter", "intra", "ir", "macro",
    "mal", "maxi", "mega", "meta", "micro", "mid", "mini", "mis", "mono",
    "multi", "nano", "neo", "non", "off", "omni", "on", "out", "over", "pan",
    "para", "peri", "poly", "post", "pre", "proto", "pseudo", "re", "retro",
    "self", "semi", "sub", "super", "supra", "sur", "tele", "trans", "tri",
    "ultra", "un", "under", "up", "with",
)

# Deduplicated inflectional + derivational suffixes.
SUFFIXES: tuple[str, ...] = (
    "ization", "isation", "ologist", "aceous", "acious", "itious", "iosity",
    "graphy", "metric", "phobia", "arian", "ality", "ative", "ation", "ology",
    "proof", "wards", "able", "ible", "ment", "ness", "tion", "sion", "ship",
    "hood", "less", "ward", "fold", "like", "free", "ance", "ence", "ency",
    "ator", "ably", "ical", "wise", "ize", "ise", "ify", "ate", "ing", "est",
    "ist", "ism", "ity", "ety", "ery", "ary", "ory", "age", "ant", "ent",
    "dom", "ish", "ful", "ous", "ive", "acy", "ial", "ion", "al", "ic", "ly",
    "ed", "er", "or", "en", "es", "ty", "s",
)

_PREFIXES_BY_LEN: tuple[str, ...] = tuple(
    sorted({p for p in PREFIXES if p}, key=lambda x: (-len(x), x))
)
_SUFFIXES_BY_LEN: tuple[str, ...] = tuple(
    sorted({s for s in SUFFIXES if s}, key=lambda x: (-len(x), x))
)

# Ultra-common words and opaque roots that must never be false-split by affix rules.
PROTECTED_ROOTS: frozenset[str] = frozenset({
    # Core function words & common short words
    "into", "only", "once", "under", "until", "other", "order", "every", "never",
    "being", "doing", "going", "thing", "bring", "water", "after", "paper",
    "power", "super", "hyper", "inter", "meter", "enter", "inner", "outer",
    "upper", "lower", "over", "ever", "even", "open", "often", "real", "read",
    "rest", "red", "run", "code", "core", "cost", "copy", "come", "cold", "cool",
    "deep", "deal", "dear", "dead", "desk", "data", "date", "day", "bit", "big",
    "bin", "bio", "unit", "user", "unix", "stand", "ground", "nation", "happy",
    "kind", "walk", "king", "connect", "establish", "serial", "serialize",
    "optimize", "normalize", "mark", "cover", "build", "write", "make", "take",
    "use", "move", "create", "compile", "city", "stop", "try", "easy", "heavy",
    "call", "pass", "stuff", "buzz", "get", "sit", "plan", "hot", "friend",
    # Common monomorphemic roots ending in pseudo-suffixes (-er, -en, -on, -al, -ic, -or)
    "better", "letter", "matter", "butter", "summer", "hammer", "dinner",
    "manner", "banner", "ladder", "copper", "pepper", "rubber", "number",
    "member", "center", "winter", "finger", "danger", "hunger", "anger",
    "silver", "corner", "master", "sister", "mister", "cancer", "filter",
    "proper", "clever", "modern", "listen", "happen", "garden", "burden",
    "sudden", "broken", "chosen", "frozen", "spoken", "stolen", "cotton",
    "button", "kitten", "mitten", "lesson", "common", "person", "reason",
    "season", "prison", "poison", "dragon", "weapon", "beacon", "action",
    "station", "motion", "notion", "option", "portion", "caution", "section",
    "fraction", "function", "mention", "question", "signal", "normal", "formal",
    "manual", "visual", "casual", "actual", "annual", "mutual", "social",
    "local", "global", "final", "total", "metal", "petal", "vital", "moral",
    "royal", "loyal", "equal", "legal", "public", "static", "basic", "logic",
    "magic", "music", "topic", "panic", "comic", "toxic", "cubic", "metric",
    "factor", "vector", "sector", "doctor", "author", "anchor", "harbor",
    "mirror", "terror", "error", "humor", "honor", "color", "favor", "labor",
    "major", "minor", "prior", "senior", "junior", "motor", "rotor", "donor",
    "tensor", "string", "struct", "system", "problem", "program", "project",
    "subject", "object", "product", "concept", "context", "content", "comment",
    "command", "collect", "correct", "current", "account", "address", "express",
    "impress", "discuss", "success", "access", "process", "provide", "present",
    "service", "support", "import", "export", "return", "control",
    # Opaque de-/co-/bi-/re-/in-/im-/il-/ir-/on-/up- roots
    "define", "derive", "desire", "design", "device", "detail", "decide",
    "declare", "deliver", "develop", "depend", "demand", "debate", "decade",
    "decent", "decline", "default", "defeat", "defend", "degree", "delete",
    "delight", "demon", "denote", "depart", "deposit", "depth", "desert",
    "deserve", "desktop", "despite", "destiny", "destroy", "detect",
    "determine", "devote", "binary", "bishop", "disaster", "distance",
    "display", "disease", "disturb", "distinct", "district", "result",
    "record", "reduce",
    "refer", "reflect", "regard", "region", "relate", "release", "remain",
    "remember", "remove", "repair", "repeat", "replace", "reply", "report",
    "require", "research", "resolve", "respect", "respond", "retain",
    "reveal", "review", "reward", "recipe", "recent", "receive", "recognize",
    "recommend", "include", "income", "index", "indian", "indicate",
    "industry", "infant", "infect", "infer", "inform", "initial", "inject",
    "injure", "inquiry", "insect", "insist", "inspect", "inspire", "install",
    "instance", "instant", "instead", "instinct", "instruct", "insult",
    "insure", "intact", "integer", "intend", "intense", "intent", "interest",
    "interior", "internal", "interpret", "interval", "intimate", "invent",
    "invest", "invite", "involve", "image", "iron", "island", "onion",
    "onset", "onto", "united", "unique", "universe", "series", "species",
    "movie", "cookie", "zombie", "organize", "utilize", "ability", "animal",
    "family", "capital", "hospital", "digital", "original", "special",
})

_CONSERVATIVE_2CHAR_PREFIXES: frozenset[str] = frozenset({
    "de", "co", "bi", "re", "un", "in", "im", "il", "ir", "up", "on",
})

# Valid 2-consonant word-initial onsets in English (used to block impossible splits like co+mpile).
_VALID_CC_ONSETS: frozenset[str] = frozenset({
    "bl", "br", "ch", "cl", "cr", "dr", "dw", "fl", "fr", "gh", "gl", "gn",
    "gr", "kn", "ph", "pl", "pr", "ps", "qu", "sc", "sh", "sk", "sl", "sm",
    "sn", "sp", "sq", "st", "sw", "th", "tr", "tw", "wh", "wr",
})

_VOWELS: frozenset[str] = frozenset("aeiou")
_VOWELS_Y: frozenset[str] = frozenset("aeiouy")

# Consonants that double after short stressed vowels before vowel-initial suffixes.
# Explicitly excludes l, s, f, z (call+ing, pass+ed, stuff+ed, buzz+ing).
_UNDOUBLABLE_CONSONANTS: frozenset[str] = frozenset("bdgkmnprtv")

_VOWEL_INITIAL_SUFFIXES: frozenset[str] = frozenset({
    "ing", "ed", "er", "est", "en", "y", "able", "ible", "ation", "ize",
    "ise", "ity", "ous", "ion", "ive", "age", "ance", "ence", "ant", "ent",
    "ary", "ory", "al",
})

_I_TO_Y_SUFFIXES: frozenset[str] = frozenset({
    "ness", "ly", "es", "ed", "er", "est", "ful", "less", "ment", "al",
    "hood", "ship",
})

_SILENT_E_SUFFIXES: frozenset[str] = frozenset({
    "ing", "ed", "er", "est", "able", "ible", "ation", "ize", "ise", "ity",
    "ous", "ion", "ive", "ary", "ory",
})

# Explicit stems that do NOT take a silent-e (multisyllabic unstressed endings, etc.).
_NO_SILENT_E_STEMS: frozenset[str] = frozenset({
    "visit", "limit", "edit", "exit", "credit", "profit", "benefit", "deposit",
    "inhabit", "exhibit", "inherit", "prohibit", "develop", "gallop", "wallop",
    "bishop", "gossip", "open", "listen", "happen", "enter", "order", "cover",
    "offer", "differ", "suffer", "deliver", "remember", "consider", "wonder",
    "answer", "number", "center", "master", "filter", "alter", "render",
    "hinder", "murder", "gather", "bother", "water", "paper", "power",
    "color", "honor", "favor", "monitor", "factor", "vector", "tutor",
    "mirror", "terror", "error", "sponsor", "sensor", "censor", "mentor",
    "doctor", "author", "anchor", "harbor", "labor", "rumor", "humor",
    "vigor", "rigor", "odor", "vapor", "major", "minor", "prior", "senior",
    "junior", "sector", "actor", "editor", "motor", "rotor", "donor",
    "person", "reason", "season", "prison", "poison", "weapon", "beacon",
    "lesson", "common", "cotton", "button", "dragon", "ribbon", "cannon",
    "lemon", "melon", "wagon", "salon", "gallon", "pardon", "reckon",
    "beckon", "summon", "abandon", "target", "market", "budget", "pocket",
    "rocket", "socket", "ticket", "bucket", "jacket", "packet", "bracket",
    "blanket", "basket", "carpet", "gadget", "widget", "magnet", "planet",
    "closet", "outlet", "offset", "reset", "upset", "forget", "regret",
    "travel", "cancel", "model", "label", "level", "channel", "panel",
    "tunnel", "funnel", "barrel", "quarrel", "shovel", "novel", "rebel",
    "excel", "propel", "compel", "repel", "expel", "dispel", "focus",
    "bonus", "status", "virus", "minus", "plus", "campus", "circus",
    "census", "genius", "radius", "corpus", "cactus", "fungus", "chorus",
    "citrus", "abacus", "syllabus", "stimulus", "octopus", "consensus",
    "format", "combat", "habitat", "acrobat", "diplomat", "thermostat",
    "output", "input", "layout", "cutout", "dropout", "checkout", "workout",
    "hangout", "standout", "callout", "album", "forum", "vacuum", "column",
    "autumn", "setup", "backup", "markup", "walk", "work", "talk", "read",
    "need", "look", "wait", "clean", "play", "stay", "show", "fix", "mix",
    "box", "fox", "tax", "wax", "max", "relax", "connect", "collect",
    "correct", "select", "direct", "detect", "effect", "elect", "expect",
    "infect", "inject", "inspect", "object", "perfect", "project", "protect",
    "reflect", "reject", "respect", "subject", "suspect", "affect", "accept",
    "except", "adapt", "adopt", "attempt", "start", "part", "jump", "help",
    "ask", "check", "test", "burn", "turn", "learn", "earn", "warn", "return",
    "call", "fall", "tell", "sell", "kill", "pull", "roll", "spell", "pass",
    "miss", "kiss", "cross", "press", "stuff", "buzz", "add", "end", "find",
    "mind", "bind", "wind", "send", "lend", "bend", "tend", "spend", "stand",
    "land", "hand", "band", "hold", "fold", "build", "paint", "print", "point",
    "count", "mount", "plant", "want", "grant", "act", "react", "pack",
    "back", "rack", "track", "crack", "stack", "lack", "pick", "kick",
    "stick", "click", "trick", "lock", "rock", "block", "clock", "knock",
    "shock", "cook", "book", "hook", "keep", "sleep", "sweep", "creep",
    "feel", "seem", "meet", "feed", "seed", "weed", "speed", "bleed", "breed",
    "lead", "head", "spread", "break", "speak", "wear", "bear", "tear",
    "fear", "hear", "clear", "appear", "eat", "beat", "heat", "seat",
    "treat", "cheat", "repeat", "claim", "aim", "rain", "train", "chain",
    "gain", "pain", "stain", "drain", "strain", "explain", "complain",
    "contain", "maintain", "obtain", "remain", "retain", "sustain", "fail",
    "mail", "nail", "rail", "sail", "tail", "trail", "detail", "avail",
    "prevail", "boil", "coil", "foil", "oil", "soil", "spoil", "toil",
    "join", "coin", "avoid", "enjoy", "employ", "destroy", "annoy", "deploy",
    "pay", "say", "lay", "delay", "display", "obey", "convey", "survey",
    "grow", "know", "blow", "flow", "glow", "slow", "snow", "throw", "row",
    "allow", "follow", "borrow", "narrow", "own", "down", "crown", "drown",
    "frown", "view", "review", "preview", "chew", "brew", "screw", "draw",
    "saw", "thaw", "assist", "consist", "exist", "insist", "persist",
    "resist", "list", "twist", "rest", "test", "nest", "vest", "request",
    "suggest", "digest", "invest", "harvest", "contest", "protest", "last",
    "fast", "cast", "blast", "coast", "roast", "toast", "boast", "post",
    "host", "cost", "trust", "adjust", "burst", "bus", "gas", "yes",
    "equal", "signal", "program", "commit", "ven",
})

# Explicit stems ending in -us that DO come from silent-e (e.g. use, fuse, cause).
_US_SILENT_E_STEMS: frozenset[str] = frozenset({
    "us", "fus", "abus", "amus", "caus", "paus", "reus", "confus", "refus",
    "accus", "excus", "infus", "diffus", "perus", "misus", "overus", "disus",
    "enthus",
})

# Stems where pre-`ation` is bound (e.g., `cre` + `ation` should be `create` + `ion`).
_ATE_ION_PRE_STEMS: frozenset[str] = frozenset({
    "cre", "rot", "loc", "don", "vac", "cit", "mut", "dur", "not", "rel",
    "dict", "educ", "oper", "gener", "celebr", "separ", "decor", "anim",
    "valid", "evalu", "calcul", "transl", "replic", "duplic", "migr",
    "alloc", "integr", "isol", "stimul", "simul", "emul", "formul", "regul",
    "popul", "modul", "termin", "elimin", "illumin", "coordin", "collabor",
    "concentr", "demonstr", "illustr", "frustr", "vibr", "narr", "navig",
    "activ", "gradu", "evalu", "moder", "deleg", "associ", "initi",
    "medi", "radi", "devi", "viol", "circul", "accumul", "specul",
    "manipul", "articul", "origin", "domin", "design", "altern", "compens",
    "elabor", "incorpor", "penetr", "orchestr", "administr", "indic",
    "dedic", "predic", "communic", "fabric", "complic", "implic", "advoc",
    "evoc", "provoc", "invoc", "facilit", "hesit", "imit", "irrit",
    "agit", "medit", "motiv", "cultiv", "innov", "elev", "captiv",
})

_CONSONANT_LE_PREV: frozenset[str] = frozenset("bcdfgkpstz")

_SPLIT_IDENT_RE = re.compile(
    r"[A-Z]+(?=[A-Z][a-z])"
    r"|[A-Z]?[a-z]+"
    r"|[A-Z]+"
    r"|[0-9]+"
)
_NUMBER_RE = re.compile(r"^[+-]?(?:\d+(?:[.,_]\d+)*|\.\d+)$")


@dataclass(frozen=True, slots=True)
class MorphemeAnalysis:
    """Structured morphological and morphophonological analysis of a token."""

    surface: str
    prefixes: tuple[str, ...]
    root: str
    suffixes: tuple[str, ...]
    edits: tuple[str, ...] = ()
    kind: str = "word"
    subwords: tuple["MorphemeAnalysis", ...] = ()

    @property
    def is_affixed(self) -> bool:
        return bool(self.prefixes or self.suffixes)


@runtime_checkable
class Segmenter(Protocol):
    """Protocol for pluggable morphological segmenters (e.g. non-English, BPE, Morfessor)."""

    def analyze(self, word: str) -> MorphemeAnalysis: ...

    def segment(self, word: str) -> tuple[str, str, str]: ...


def split_identifier(token: str) -> list[str]:
    """Split a code identifier into subword parts.

    Handles ``camelCase``, ``PascalCase``, ``snake_case``, ``SCREAMING_SNAKE_CASE``,
    ``kebab-case``, acronym boundaries (``HTTPSConnection``), and digits (``parseJSON2XML``).
    """
    if not token:
        return []
    parts: list[str] = []
    for chunk in re.split(r"[_\-\s./:]+", token):
        if not chunk:
            continue
        matched = _SPLIT_IDENT_RE.findall(chunk)
        if matched:
            parts.extend(matched)
        else:
            parts.append(chunk)
    return parts


def _is_code_identifier(token: str) -> bool:
    """Return True when ``token`` exhibits code-identifier delimiters or camelCase transitions."""
    if not token or not any(ch.isalnum() for ch in token):
        return False
    if any(ord(ch) > 127 for ch in token):
        return False
    if ("_" in token or "-" in token) and any(ch.isalpha() for ch in token):
        return True
    parts = split_identifier(token)
    return len(parts) > 1


def _valid_2char_prefix(prefix: str, rest: str) -> bool:
    """Check phonotactic & assimilation constraints for 2-letter prefixes."""
    if not rest:
        return False
    first = rest[0]
    if prefix == "im":
        return first in "bmp"
    if prefix == "il":
        return first == "l"
    if prefix == "ir":
        return first == "r"
    if len(rest) >= 2 and rest[0] == rest[1] and rest[0] not in _VOWELS:
        return False
    if len(rest) >= 2 and rest[0] not in _VOWELS_Y and rest[1] not in _VOWELS_Y:
        if rest[:2] not in _VALID_CC_ONSETS:
            return False
    return True


def _strip_one_prefix(stem: str) -> tuple[str, str] | None:
    """Attempt to strip a single longest-matching prefix from ``stem``."""
    for p in _PREFIXES_BY_LEN:
        if not stem.startswith(p):
            continue
        rest = stem[len(p) :]
        if len(rest) < MIN_ROOT:
            continue
        if p in _CONSERVATIVE_2CHAR_PREFIXES and rest not in PROTECTED_ROOTS:
            if not _valid_2char_prefix(p, rest):
                continue
        return p, rest
    return None


def _peel_prefixes_to_protected(stem: str, recursive: bool) -> tuple[tuple[str, ...], str] | None:
    """If peeling 1+ prefixes from ``stem`` reaches a ``PROTECTED_ROOTS`` entry, return them."""
    if stem in PROTECTED_ROOTS:
        return (), stem
    first = _strip_one_prefix(stem)
    if first is None:
        return None
    p, rest = first
    if rest in PROTECTED_ROOTS:
        return (p,), rest
    if recursive:
        sub = _peel_prefixes_to_protected(rest, recursive=True)
        if sub is not None:
            sub_p, root = sub
            return (p, *sub_p), root
    return None


def _should_restore_silent_e(stem: str, suffix: str) -> bool:
    """High-precision check for silent-``e`` restoration on ``stem`` before ``suffix``."""
    if suffix not in _SILENT_E_SUFFIXES:
        return False
    if len(stem) < 2 or stem in _NO_SILENT_E_STEMS:
        return False
    if stem.endswith(("w", "x", "y")):
        return False
    # Special handling for -us stems (use, fuse, cause, etc. vs focus, bonus).
    if stem.endswith("us"):
        return stem in _US_SILENT_E_STEMS
    if stem.endswith(("iz", "is")) and len(stem) >= 4:
        return True
    if stem.endswith(("at", "ut")) and len(stem) >= 4:
        return True
    if stem.endswith(("iv", "ov", "av")) and len(stem) >= 3:
        return True
    if stem.endswith(("dg", "rg", "ng")) and len(stem) >= 4 and stem[-3] in _VOWELS:
        return True
    if stem.endswith("l") and len(stem) >= 4 and stem[-2] in _CONSONANT_LE_PREV:
        return True
    # Soft -ce / -ge / -se stems (force, glance, notice, practice, parse, sense, merge).
    if stem.endswith(("nc", "rc", "ic", "ac", "uc", "oc")) and len(stem) >= 4:
        return True
    if stem.endswith(("rs", "ns", "lv", "rv", "nv")) and len(stem) >= 4:
        return True

    # Single-vowel + single-consonant tail (e.g. mak, tak, writ, cod, compil, mov).
    if len(stem) >= 3 and stem[-1] not in _VOWELS_Y and stem[-2] in _VOWELS:
        if stem[-3] not in _VOWELS:
            # Exclude multisyllabic unstressed -er/-en/-et/-it/-op/-on/-or/-el/-al/-ol/-ul stems.
            tail2 = stem[-2:]
            vowel_groups = sum(
                1 for i, ch in enumerate(stem)
                if ch in _VOWELS_Y and (i == 0 or stem[i - 1] not in _VOWELS_Y)
            )
            if vowel_groups >= 2 and tail2 in {"er", "en", "et", "it", "op", "on", "or", "el", "al", "ol", "ul"}:
                # Allow stressed Latinate silent-e tails like declar/prepar/defin/inspir/ignor/explor/invit/excit/compil.
                if stem[-3:] in {
                    "lar", "par", "pir", "quir", "mir", "sir", "tir", "lor", "nor", "dor",
                    "fin", "min", "lin", "clon", "phon", "tun", "prun", "pil", "fil", "mil",
                    "smil", "rit", "cit", "vit", "nit",
                }:
                    return True
                return False
            return True
    return False


def _restore_stem(stem: str, suffix: str) -> tuple[str, str, str | None]:
    """Apply English morphophonological stem restoration after stripping ``suffix``.

    Returns ``(restored_stem, normalized_suffix, edit_tag_or_None)``.
    """
    # 1. Consonant undoubling (runn+ing -> run+ing). Mutually exclusive with silent-e.
    if (
        suffix in _VOWEL_INITIAL_SUFFIXES
        and len(stem) >= 4
        and stem[-1] == stem[-2]
        and stem[-1] in _UNDOUBLABLE_CONSONANTS
        and stem[-3] in _VOWELS
    ):
        undoubled = stem[:-1]
        if len(undoubled) >= MIN_ROOT:
            return undoubled, suffix, f"undouble:{stem[-1]}"

    # 2. i -> y restoration (happi+ness -> happy+ness, citi+es -> city+s, tri+ed -> try+ed).
    if (
        suffix in _I_TO_Y_SUFFIXES
        and len(stem) >= 3
        and stem[-1] == "i"
        and stem[-2] not in _VOWELS
    ):
        restored = stem[:-1] + "y"
        if suffix == "es":
            return restored, "s", "y_to_ie"
        return restored, suffix, "y_to_i"

    # 3. Silent-e restoration (mak+ing -> make+ing, optimiz+ation -> optimize+ation).
    if _should_restore_silent_e(stem, suffix):
        restored = stem + "e"
        if len(restored) >= MIN_ROOT:
            return restored, suffix, "drop_e"

    return stem, suffix, None


def _strip_one_suffix(
    stem: str,
    morphophonology: bool,
) -> tuple[str, str, str | None] | None:
    """Attempt to strip one outermost suffix from ``stem``.

    Prefers the longest matching suffix whose restored stem resolves directly
    to a ``PROTECTED_ROOTS`` entry (e.g. ``connect + ion`` over ``connec + tion``),
    falling back to longest valid suffix match.
    """
    first_match: tuple[str, str, str | None] | None = None
    for s in _SUFFIXES_BY_LEN:
        if not stem.endswith(s):
            continue
        # Special case: `-ation`/`-tion` when pre-ation stem is a bound `-ate` root (`cre+ation` -> `create+ion`).
        if s == "ation" and stem[: -len(s)] in _ATE_ION_PRE_STEMS:
            continue
        if s == "tion" and stem.endswith("ation") and stem[:-5] in _ATE_ION_PRE_STEMS:
            continue
        # Special case: `-ization`/`-isation` when `optimiz+ation` -> `optimize+ation` applies.
        if s in ("ization", "isation") and morphophonology:
            cand_stem = stem[: -len("ation")]
            if len(cand_stem) >= MIN_ROOT:
                restored, norm_s, edit = _restore_stem(cand_stem, "ation")
                if edit == "drop_e":
                    return restored, norm_s, edit

        raw_stem = stem[: len(stem) - len(s)]
        if not raw_stem:
            continue

        if morphophonology:
            restored, norm_s, edit = _restore_stem(raw_stem, s)
            if len(restored) < MIN_ROOT:
                continue
            cand = (restored, norm_s, edit)
        else:
            if len(raw_stem) < MIN_ROOT:
                continue
            cand = (raw_stem, s, None)

        if first_match is None:
            first_match = cand
        if cand[0] in PROTECTED_ROOTS or _peel_prefixes_to_protected(cand[0], recursive=True) is not None:
            return cand
    return first_match


def _strip_suffixes_loop(
    stem: str,
    recursive: bool,
    morphophonology: bool,
    stop_on_protected: bool = True,
) -> tuple[tuple[str, ...], str, tuple[str, ...], tuple[str, ...], bool]:
    """Strip suffixes outer-to-inner; returns ``(prefixes, root, suffixes, edits, hit_protected)``."""
    rev_suffixes: list[str] = []
    rev_edits: list[tuple[int, str]] = []
    cur = stem
    prefixes: tuple[str, ...] = ()
    hit_protected = False

    max_steps = 8 if recursive else 1
    for _ in range(max_steps):
        if stop_on_protected:
            if cur in PROTECTED_ROOTS:
                hit_protected = True
                break
            hit = _peel_prefixes_to_protected(cur, recursive=recursive)
            if hit is not None:
                prefixes, cur = hit
                hit_protected = True
                break
        step = _strip_one_suffix(cur, morphophonology=morphophonology)
        if step is None:
            break
        next_stem, norm_s, edit = step
        step_idx = len(rev_suffixes)
        rev_suffixes.append(norm_s)
        if edit is not None:
            rev_edits.append((step_idx, edit))
        cur = next_stem

    if stop_on_protected and not hit_protected:
        if cur in PROTECTED_ROOTS:
            hit_protected = True
        else:
            hit = _peel_prefixes_to_protected(cur, recursive=recursive)
            if hit is not None:
                prefixes, cur = hit
                hit_protected = True

    suffixes = tuple(reversed(rev_suffixes))
    n_suf = len(suffixes)
    edits = tuple(
        f"{tag}@{n_suf - 1 - rev_idx}"
        for rev_idx, tag in reversed(rev_edits)
    )
    return prefixes, cur, suffixes, edits, hit_protected


def _analyze_alpha_word(
    surface: str,
    recursive: bool = True,
    morphophonology: bool = True,
) -> MorphemeAnalysis:
    """Analyze a single alphabetic word."""
    w = surface.lower()
    if not w:
        return MorphemeAnalysis(surface=surface, prefixes=(), root="", suffixes=(), edits=(), kind="word")

    if w in PROTECTED_ROOTS:
        return MorphemeAnalysis(surface=surface, prefixes=(), root=w, suffixes=(), edits=(), kind="word")

    # 1. Check if peeling prefixes immediately hits a protected root (e.g. `preorder` -> `pre` + `order`).
    protected_hit = _peel_prefixes_to_protected(w, recursive=recursive)
    if protected_hit is not None:
        prefixes, root = protected_hit
        return MorphemeAnalysis(
            surface=surface,
            prefixes=prefixes,
            root=root,
            suffixes=(),
            edits=(),
            kind="word",
        )

    # 2. Try suffix-first to see if it cleanly resolves to a PROTECTED_ROOTS stem
    #    (protects `interesting`, `coding`, `copied`, `defining`, `preordered`).
    p_prot, r_prot, s_prot, e_prot, hit_prot = _strip_suffixes_loop(
        w, recursive=recursive, morphophonology=morphophonology, stop_on_protected=True
    )
    if hit_prot:
        return MorphemeAnalysis(
            surface=surface,
            prefixes=p_prot,
            root=r_prot,
            suffixes=s_prot,
            edits=e_prot,
            kind="word",
        )

    # 3. Peel unambiguous 3+ char prefixes first (e.g. `intra` in `intravenous`) before
    #    stripping suffixes so 2-char suffixes (`en`) cannot eat the root behind a long prefix.
    pref_list: list[str] = []
    cur = w
    p_steps = 8 if recursive else 1
    for _ in range(p_steps):
        p_res = _strip_one_prefix(cur)
        if p_res is None or len(p_res[0]) < 3:
            break
        pref_list.append(p_res[0])
        cur = p_res[1]

    _, cur, suffixes, edits, _ = _strip_suffixes_loop(
        cur, recursive=recursive, morphophonology=morphophonology, stop_on_protected=True
    )

    # 4. Peel any remaining (e.g. 2-char) prefixes after suffix stripping.
    if cur not in PROTECTED_ROOTS:
        rem_steps = (8 - len(pref_list)) if recursive else (0 if pref_list else 1)
        for _ in range(max(0, rem_steps)):
            if cur in PROTECTED_ROOTS:
                break
            p_res = _strip_one_prefix(cur)
            if p_res is None:
                break
            pref_list.append(p_res[0])
            cur = p_res[1]

    return MorphemeAnalysis(
        surface=surface,
        prefixes=tuple(pref_list),
        root=cur,
        suffixes=suffixes,
        edits=edits,
        kind="word",
    )


def reconstruct_surface(analysis: MorphemeAnalysis) -> str:
    """Reconstruct the lowercased surface spelling from a ``MorphemeAnalysis`` (for word tokens)."""
    if analysis.kind != "word":
        return analysis.surface
    edit_map: dict[int, str] = {}
    for e in analysis.edits:
        if "@" in e:
            tag, idx_s = e.rsplit("@", 1)
            if idx_s.isdigit():
                edit_map[int(idx_s)] = tag
        else:
            edit_map[0] = e

    cur = analysis.root
    for idx, suf in enumerate(analysis.suffixes):
        tag = edit_map.get(idx)
        if tag == "drop_e" and cur.endswith("e"):
            cur = cur[:-1] + suf
        elif tag is not None and tag.startswith("undouble:"):
            ch = tag.split(":", 1)[1]
            cur = cur + ch + suf
        elif tag == "y_to_i" and cur.endswith("y"):
            cur = cur[:-1] + "i" + suf
        elif tag == "y_to_ie" and cur.endswith("y") and suf == "s":
            cur = cur[:-1] + "ies"
        else:
            cur = cur + suf
    return "".join(analysis.prefixes) + cur


def analyze(
    word: str,
    recursive: bool = True,
    morphophonology: bool = True,
) -> MorphemeAnalysis:
    """Analyze ``word`` into prefixes, canonical root, suffixes, edits, and token kind."""
    if word is None:
        return MorphemeAnalysis(surface="", prefixes=(), root="", suffixes=(), edits=(), kind="word")
    if word == "":
        return MorphemeAnalysis(surface="", prefixes=(), root="", suffixes=(), edits=(), kind="word")
    if word.isspace():
        return MorphemeAnalysis(surface=word, prefixes=(), root=word, suffixes=(), edits=(), kind="whitespace")
    if any(ord(ch) > 127 for ch in word):
        return MorphemeAnalysis(surface=word, prefixes=(), root=word, suffixes=(), edits=(), kind="unicode")
    if _NUMBER_RE.fullmatch(word):
        return MorphemeAnalysis(surface=word, prefixes=(), root=word, suffixes=(), edits=(), kind="number")
    if not any(ch.isalnum() for ch in word):
        return MorphemeAnalysis(surface=word, prefixes=(), root=word, suffixes=(), edits=(), kind="punct")

    if _is_code_identifier(word):
        parts = split_identifier(word)
        sub_analyses = tuple(
            analyze(part, recursive=recursive, morphophonology=morphophonology)
            for part in parts
        )
        all_prefixes = tuple(p for sw in sub_analyses for p in sw.prefixes)
        all_suffixes = tuple(s for sw in sub_analyses for s in sw.suffixes)
        all_edits = tuple(e for sw in sub_analyses for e in sw.edits)
        joined_root = "_".join(sw.root for sw in sub_analyses if sw.root)
        return MorphemeAnalysis(
            surface=word,
            prefixes=all_prefixes,
            root=joined_root,
            suffixes=all_suffixes,
            edits=all_edits,
            kind="code",
            subwords=sub_analyses,
        )

    if word.isalpha():
        return _analyze_alpha_word(word, recursive=recursive, morphophonology=morphophonology)

    # Mixed alphanumeric non-split token (e.g., "a1" or "12px" if not split).
    return MorphemeAnalysis(surface=word, prefixes=(), root=word.lower(), suffixes=(), edits=(), kind="word")


def segment(
    word: str,
    morphophonology: bool = True,
    recursive: bool = True,
) -> tuple[str, str, str]:
    """Return ``(prefix, root, suffix)`` for ``word``; affixes are ``""`` when absent."""
    if not word:
        return ("", "", "")
    w = word.strip()
    if not w:
        return ("", "", "")
    if not w.isalpha():
        return ("", w.lower(), "")
    analysis = _analyze_alpha_word(w, recursive=recursive, morphophonology=morphophonology)
    return ("".join(analysis.prefixes), analysis.root, "".join(analysis.suffixes))


class DefaultSegmenter:
    """Default English + code-identifier morphological segmenter implementing ``Segmenter``."""

    def __init__(self, recursive: bool = True, morphophonology: bool = True) -> None:
        self.recursive = recursive
        self.morphophonology = morphophonology

    def analyze(self, word: str) -> MorphemeAnalysis:
        return analyze(word, recursive=self.recursive, morphophonology=self.morphophonology)

    def segment(self, word: str) -> tuple[str, str, str]:
        return segment(word, morphophonology=self.morphophonology, recursive=self.recursive)


__all__ = [
    "PREFIXES",
    "SUFFIXES",
    "MIN_ROOT",
    "PROTECTED_ROOTS",
    "MorphemeAnalysis",
    "Segmenter",
    "DefaultSegmenter",
    "split_identifier",
    "reconstruct_surface",
    "analyze",
    "segment",
]
