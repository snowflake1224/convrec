"""Comparative requests: "funnier than the last one", "darker than that", "like <book> but shorter".

A comparative has three parts: an *anchor* book (the last one shown, the last one the user liked, or one they name), an
*attribute* ("funny", "dark", "short") and a *direction* (more / less of it). It is parsed either by the LLM extractor
(structured JSON) or by the modest rule parser here, then applied as a Rocchio-style move of the anchor embedding
toward (or away from) the attribute embedding (`rocchio_query`) before retrieval. Length and publication year are
not well represented in a text embedding, so "shorter/longer/newer/older" are handled as numeric constraints
relative to the anchor instead (`numeric_spec`).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np

# adjective -> (base attribute text); comparative surface forms the rules understand without "more"
_ADJ = {
    "funnier": "funny", "funnier": "funny", "sadder": "sad", "darker": "dark", "lighter": "light", "happier": "happy",
    "gentler": "gentle", "quieter": "quiet", "wilder": "wild", "weirder": "weird", "sweeter": "sweet",
    "bleaker": "bleak", "edgier": "edgy", "deeper": "deep", "simpler": "simple", "harder": "hard", "easier": "easy",
    "angrier": "angry", "scarier": "scary", "cheerier": "cheerful", "warmer": "warm", "colder": "cold",
    "heavier": "heavy", "sillier": "silly", "smarter": "smart", "stranger": "strange", "bolder": "bold",
    "calmer": "calm", "cozier": "cozy", "sexier": "sexy", "shorter": "short", "longer": "long", "newer": "new",
    "older": "old", "faster": "fast", "slower": "slow", "richer": "rich", "lyrical": "lyrical", "romantic": "romantic",
}
_NUMERIC = {  # attribute word -> (kind, sign): sign=-1 means "smaller value of `kind`" when direction is "more"
    "short": ("pages", -1), "brief": ("pages", -1), "quick": ("pages", -1), "slim": ("pages", -1),
    "long": ("pages", +1), "lengthy": ("pages", +1), "thick": ("pages", +1), "substantial": ("pages", +1),
    "new": ("year", +1), "newer": ("year", +1), "recent": ("year", +1), "modern": ("year", +1),
    "contemporary": ("year", +1), "old": ("year", -1), "older": ("year", -1), "vintage": ("year", -1),
    "ancient": ("year", -1), "dated": ("year", -1),
}
_SHOWN = r"(?:the\s+)?(?:last|previous|latest|first|top)\s+(?:one|book|recommendation|suggestion|result|pick|poem|poems)|" \
         r"(?:that|this)(?:\s+(?:one|book|poem|collection))?|it|them|those|these|" \
         r"the\s+one\s+(?:you\s+)?(?:just\s+)?(?:showed|gave|recommended|suggested|mentioned)"
_LIKED = r"(?:the\s+)?(?:last|latest|most\s+recent|previous)\s+(?:one|book|poem|poems|collection)?\s*(?:i|that\s+i)\s+" \
         r"(?:read|liked|loved|enjoyed|finished)"
_MORE_STOP = {"about", "of", "from", "by", "like", "books", "book", "poems", "poem", "poetry", "than", "to", "in", "on",
              "with", "and", "or", "the", "a", "an", "for", "such", "similar", "stuff", "things", "authors", "author"}
_KNOWN_ADJ = set(_ADJ.values()) | set(_NUMERIC) | {
    "dark", "bright", "hopeful", "serious", "humorous", "emotional", "political", "spiritual", "philosophical",
    "depressing", "upbeat", "playful", "intense", "violent", "sad", "funny", "light", "happy", "gentle", "romantic",
    "lyrical", "accessible", "abstract", "experimental", "traditional", "personal", "cheerful", "melancholy",
    "melancholic", "bleak", "uplifting", "sensual", "erotic", "religious", "nature", "political", "surreal"}


@dataclass
class Comparative:
    anchor_kind: str = "last_shown"      # last_shown | last_liked | named | named_author
    anchor_title: str = ""               # for named / named_author
    attribute: str = ""                  # free text, e.g. "funny"
    direction: int = 1                   # +1 more of the attribute, -1 less
    source: str = "rule"

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


def numeric_spec(attribute: str, direction: int) -> Optional[tuple[str, int]]:
    """('pages'|'year', -1|+1): which numeric feature to move and in which direction, or None."""
    a = re.sub(r"[^a-z ]", "", attribute.lower()).strip()
    a = a[5:].strip() if a.startswith("more ") else a
    if a in _NUMERIC:
        kind, sign = _NUMERIC[a]
        return kind, sign * (1 if direction >= 0 else -1)
    return None


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().replace("’", "'")).strip()


def _adjective(word: str) -> Optional[str]:
    w = word.lower()
    if w in _ADJ:
        return _ADJ[w]
    if w.endswith("ier") and len(w) >= 6:       # creepier -> creepy, wittier -> witty
        return w[:-3] + "y"
    return None


def _anchor_from(ref: str, lexicon) -> tuple[str, str]:
    """Reference phrase -> (anchor_kind, title/author)."""
    ref = ref.strip(" .,!?")
    if re.fullmatch(_LIKED, ref):
        return "last_liked", ""
    if lexicon is not None:
        from .extractor import _toks
        toks = _toks(ref)
        best = None
        for s, e, (attr, value, _ref) in lexicon.find(toks):
            if attr in ("book", "author") and (best is None or e - s > best[1] - best[0]):
                best = (s, e, attr, value)
        if best:
            return ("named" if best[2] == "book" else "named_author"), best[3]
    if re.fullmatch(_SHOWN, ref):
        return "last_shown", ""
    return "last_shown", ""


_ATTR = r"(?P<attr>(?:(?:a\s+)?(?:bit|little|tad|touch|lot|way)\s+)?(?:(?:much|far|even)\s+)?(?:more|less|fewer)\s+[a-z\-]+|[a-z]+ier|[a-z]+er)"


def parse_comparative(text: str, lexicon=None) -> Optional[Comparative]:
    """Rule fallback. Handles:
      * "<attr> than <ref>"        funnier than the last one / more romantic than Leaves of Grass / less sad than that
      * "not as <adj> as <ref>"    not as dark as that
      * "like <ref> but <attr>"    like Leaves of Grass but shorter / similar to that but a bit funnier
      * "<attr> please / ones"     something lighter, a bit more hopeful, make it shorter (anchor = last shown)
    Returns None if the utterance does not look comparative."""
    t = _norm(text)

    def mk(attr_phrase, ref, forced_dir=None, strict=False):
        attr_phrase = re.sub(r"\b(a\s+)?(bit|little|tad|touch|lot|way|much|far|even)\b", "", attr_phrase).strip()
        direction, adj = 1, None
        m = re.match(r"(more|less|fewer)\s+([a-z\-]+)", attr_phrase)
        if m:
            direction, adj = (-1 if m.group(1) in ("less", "fewer") else 1), m.group(2)
            if adj in _MORE_STOP or (strict and adj not in _KNOWN_ADJ):
                return None
        else:
            adj = _adjective(attr_phrase)
            if adj is None:
                return None
        if forced_dir is not None:
            direction = forced_dir
        kind, title = _anchor_from(ref, lexicon) if ref else ("last_shown", "")
        return Comparative(kind, title, adj, direction, "rule")

    m = re.search(r"\bnot\s+as\s+(?P<adj>[a-z\-]+)\s+as\s+(?P<ref>.+)$", t)
    if m:
        return Comparative(*_anchor_from(m.group("ref"), lexicon), m.group("adj"), -1, "rule")

    m = re.search(_ATTR + r"\s+than\s+(?P<ref>.+)$", t)
    if m:
        c = mk(m.group("attr"), m.group("ref"))
        if c:
            return c

    m = re.search(r"\b(?:like|similar\s+to|such\s+as|in\s+the\s+vein\s+of|same\s+as)\s+(?P<ref>.+?)\s*(?:,\s*)?\b(?:but|though|only|except)\b\s+(?:make\s+it\s+|with\s+|that\s+is\s+|that's\s+)?(?P<attr>.+)$", t)
    if m:
        c = mk(re.sub(r"[.!?]+$", "", m.group("attr")).strip(), m.group("ref"))
        if c is None:  # "but shorter" handled above; "but with more X" -> strip leading "with"
            m2 = re.search(_ATTR, m.group("attr"))
            c = mk(m2.group("attr"), m.group("ref")) if m2 else None
        if c:
            return c

    m = re.search(r"\b(?:something|ones?|stuff|books?|poems?|make\s+it|but|go|a\s+bit|bit|little|tad)\s+" + _ATTR + r"(?:\s+(?:please|now|this\s+time))?\s*[.!?]*$", t)
    if m:
        c = mk(m.group("attr"), "", strict=True)
        if c:
            return c
    m = re.match(r"^\s*" + _ATTR + r"(?:\s+(?:ones?|please|then))?\s*[.!?]*$", t)
    if m:
        return mk(m.group("attr"), "", strict=True)
    return None


# ---------------------------------------------------------------------------------------------- Rocchio shift
def attribute_vector(encoder, attribute: str, center: np.ndarray) -> np.ndarray:
    """Unit vector for an attribute word, with the corpus-mean direction removed. Short strings embed close to each
    other (cosine ~0.5 between unrelated tags), so without centering the shift would mostly add a generic
    'short-text' component."""
    e = encoder.encode([attribute, f"{attribute} books"], query=False)
    v = e.mean(0) - center
    n = np.linalg.norm(v)
    return (v / n).astype(np.float32) if n > 1e-8 else np.zeros_like(center)


def rocchio_query(anchor: np.ndarray, attr_vec: np.ndarray, direction: int, beta: float) -> np.ndarray:
    """q = normalize(anchor + direction * beta * attribute) with unit-length inputs."""
    a = anchor / max(np.linalg.norm(anchor), 1e-8)
    q = a + float(direction) * beta * attr_vec
    return (q / max(np.linalg.norm(q), 1e-8)).astype(np.float32)
