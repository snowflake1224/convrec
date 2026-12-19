"""Preference extraction: free text -> structured (attr, value, polarity, confidence, scope).

Two interchangeable implementations behind `PreferenceExtractor`; both return an `Intent` from `parse()`:
  * RuleExtractor  - offline, deterministic, lexicon built from the user's own catalog.
  * LLMExtractor   - any chat-completion callable (OpenAI-compatible and Anthropic helpers in `convrec.llm`); asks for a
                     structured intent (want/avoid values, scope, contradiction cue, comparative), grounds every value
                     against the catalog and falls back to RuleExtractor on any failure.
`extract()` returns just the preference list (kept for backwards compatibility).
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, asdict, field
from difflib import get_close_matches
from typing import Callable, Optional

import pandas as pd

from .comparative import Comparative, parse_comparative
from .data import canon_tag
from .llm import make_complete, openai_compatible_complete, anthropic_complete, redact, have_key  # noqa: F401

ATTRS = ("genre", "tag", "author", "series", "book", "keyword")
_PRIORITY = {"author": 0, "series": 1, "book": 2, "tag": 3, "genre": 4}


@dataclass
class Preference:
    attr: str
    value: str                  # normalised lowercase string (title for books)
    polarity: int = 1           # +1 like / -1 dislike
    conf: float = 0.6
    scope: str = "unspecified"  # "now" (session-only) | "lasting" | "unspecified"
    source: str = "rule"
    ref: str = ""               # work_id for books (optional grounding)

    @property
    def key(self):
        return (self.attr, self.value)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**d)


@dataclass
class Intent:
    """Structured reading of one user turn."""
    prefs: list = field(default_factory=list)
    comparative: Optional[Comparative] = None
    scope: str = "unspecified"           # utterance-level scope: now | lasting | unspecified
    contradiction_cue: bool = False      # the user signals a departure from their usual taste
    source: str = "rule"

    def to_dict(self):
        return dict(prefs=[p.to_dict() for p in self.prefs], scope=self.scope, source=self.source,
                    contradiction_cue=self.contradiction_cue,
                    comparative=self.comparative.to_dict() if self.comparative else None)


class PreferenceExtractor:
    name = "base"

    def extract(self, utterance: str) -> list[Preference]:  # pragma: no cover - interface
        raise NotImplementedError

    def parse(self, utterance: str) -> Intent:
        """Full structured intent. Subclasses that only implement `extract` get a preferences-only intent."""
        return Intent(prefs=self.extract(utterance), source=self.name)


def _toks(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower().replace("’", "'"))


class Lexicon:
    """phrase (token tuple) -> (attr, value, ref). Built from the catalog, so it adapts to user data."""

    AMBIGUOUS_TAGS = {"black", "available", "considering", "at home", "asap", "new", "old", "box 3", "bookcase",
                      "cover love", "craft", "contemporary", "english", "american", "british", "adult", "art",
                      "collection", "award winners", "awarded"}

    def __init__(self):
        self.phrases: dict[tuple, tuple] = {}
        self.names: dict[str, list[str]] = {a: [] for a in ("author", "series", "book", "tag", "genre")}
        self.max_len = 1

    def add(self, attr, value, ref=""):
        value = value.strip().lower()
        t = tuple(_toks(value))
        if not t:
            return
        if attr in ("author", "series", "book"):
            self.names[attr].append(value)
        elif attr in ("tag", "genre"):
            self.names[attr].append(value)
        cur = self.phrases.get(t)
        if cur is None or _PRIORITY[attr] < _PRIORITY[cur[0]]:
            self.phrases[t] = (attr, value, ref)
        self.max_len = max(self.max_len, len(t))

    @classmethod
    def from_catalog(cls, cat: pd.DataFrame, tag_vocab) -> "Lexicon":
        lx = cls()
        for t in tag_vocab:
            if t not in cls.AMBIGUOUS_TAGS:
                lx.add("tag", t)
        for g in {g for g in cat["genre"] if g}:
            lx.add("genre", g)
        surname_count: dict[str, int] = {}
        for a in set(cat["author"]) - {""}:
            parts = _toks(a)
            if parts:
                surname_count[parts[-1]] = surname_count.get(parts[-1], 0) + 1
        for a in set(cat["author"]) - {""}:
            lx.add("author", a)
            parts = _toks(a)
            if len(parts) >= 2 and len(parts[-1]) >= 5 and surname_count[parts[-1]] == 1 \
                    and (parts[-1],) not in lx.phrases:
                lx.phrases[(parts[-1],)] = ("author", a.lower(), "")
        for s in set(cat["series"]) - {""}:
            s2 = re.sub(r"\s+series$", "", s.strip(), flags=re.I)
            if len(_toks(s2)) >= 2:
                lx.add("series", s2)
        for w, t in zip(cat["work_id"], cat["title"]):
            if len(_toks(t)) >= 2:
                lx.add("book", t, ref=str(w))
        return lx

    def find(self, tokens: list[str]) -> list[tuple[int, int, tuple]]:
        """Longest-match, non-overlapping mentions -> (start, end, (attr, value, ref))."""
        out, i = [], 0
        while i < len(tokens):
            hit = None
            for n in range(min(self.max_len, len(tokens) - i), 0, -1):
                ph = tuple(tokens[i:i + n])
                m = self.phrases.get(ph)
                if m is None and n >= 1:
                    c = tuple(_toks(canon_tag(" ".join(ph))))
                    m = self.phrases.get(c) if c != ph else None
                    if m is not None and m[0] not in ("tag", "genre"):
                        m = None
                if m is not None:
                    hit = (i, i + n, m)
                    break
            if hit:
                out.append(hit)
                i = hit[1]
            else:
                i += 1
        return out


_NEG = [("don t", 0.7), ("dont", 0.7), ("doesn t", 0.7), ("isn t", 0.7), ("wasn t", 0.7), ("didn t", 0.7),
        ("can t stand", 0.9), ("sick of", 0.9), ("tired of", 0.9), ("bored of", 0.8), ("bored with", 0.8),
        ("no more", 0.8), ("no longer", 0.8), ("anymore", 0.8), ("not", 0.7), ("no", 0.7), ("never", 0.9),
        ("hate", 0.9), ("hated", 0.9), ("hates", 0.9), ("dislike", 0.8), ("avoid", 0.9), ("without", 0.7),
        ("skip", 0.7), ("nothing", 0.7), ("enough", 0.7), ("over", 0.0), ("stop", 0.7)]
_NEG_CUES = {tuple(c.split()): w for c, w in _NEG if w > 0}
_POS = [("love", 0.9), ("loved", 0.9), ("adore", 0.9), ("favorite", 0.9), ("favourite", 0.9), ("obsessed", 0.9),
        ("big fan", 0.9), ("passionate", 0.9), ("like", 0.75), ("enjoy", 0.75), ("into", 0.75), ("want", 0.75),
        ("looking for", 0.75), ("interested in", 0.75), ("craving", 0.8), ("fan of", 0.85), ("in the mood for", 0.8),
        ("recommend", 0.7), ("suggest", 0.7), ("more", 0.7), ("read", 0.65), ("something", 0.65)]
_POS_CUES = {tuple(c.split()): w for c, w in _POS}
_NOW = ["this time", "today", "tonight", "right now", "for now", "at the moment", "in the mood", "mood for",
        "currently", "this week", "this weekend", "lately", "just now", "this once", "for a change"]
_LASTING = ["always", "usually", "in general", "generally", "from now on", "no longer", "anymore", "any more",
            "my taste", "changed", "going forward", "permanently", "for good", "these days", "i m over", "all the time"]
_CUES = ["usually", "normally", "typically", "for a change", "this time", "instead", "not in the mood", "something different",
         "change of pace", "but today", "but tonight", "forget", "switch", "these days", "no longer", "anymore",
         "for once", "mix it up", "tired of", "sick of"]
_STOP = set("""a an the i me my we you your it its is am are was be been being do does did have has had will would
could should can to of in on at for with and or but if then so than that this these those there here what which who
about as by from into like want looking something anything some any more less please give show find recommend
suggest read reading book books novel novels one ones kind type sort bit little really very just also too much
many lot lots not no never dont don t isn wasn doesn didn im ive id ill m s ve ll d""".split())


def _has(tokens_str: str, phrases) -> bool:
    return any(re.search(r"\b" + re.escape(p) + r"\b", tokens_str) for p in phrases)


class RuleExtractor(PreferenceExtractor):
    name = "rule"

    def __init__(self, lexicon: Lexicon, max_keywords: int = 4):
        self.lx, self.max_keywords = lexicon, max_keywords

    @staticmethod
    def _split_clauses(text: str) -> list[tuple[str, bool]]:
        """Split into clauses; second element marks a clause whose polarity is inverted by 'instead of'."""
        t = text.lower().replace("’", "'")
        t = re.sub(r"\b(anything|everything|all) but\b", "not", t)
        t = re.sub(r"\b(other than|apart from|except for|except)\b", "not", t)
        parts: list[tuple[str, bool]] = []
        for sent in re.split(r"[.;!?\n]+", t):
            m = re.split(r"\b(?:instead of|rather than|as opposed to)\b", sent)
            if len(m) > 1:
                parts.append((m[0], False))
                parts.append(("not " + " ".join(m[1:]), False))
                continue
            for c in re.split(r"\b(?:but|however|although|though|whereas)\b", sent):
                if c.strip():
                    parts.append((c, False))
        return parts

    def extract(self, utterance: str) -> list[Preference]:
        prefs: dict[tuple, Preference] = {}
        full = " ".join(_toks(utterance))
        utt_scope = "now" if _has(full, _NOW) else ("lasting" if _has(full, _LASTING) else "unspecified")
        for clause, _ in self._split_clauses(utterance):
            toks = _toks(clause)
            if not toks:
                continue
            cs = " ".join(toks)
            scope = "now" if _has(cs, _NOW) else ("lasting" if _has(cs, _LASTING) else utt_scope)
            mentions = self.lx.find(toks)
            used = set()
            for s, e, (attr, value, ref) in mentions:
                used.update(range(s, e))
                pol, conf = self._polarity(toks, s)
                p = Preference(attr, value, pol, conf, scope, "rule", ref)
                old = prefs.get(p.key)
                if old is None or p.conf > old.conf:
                    prefs[p.key] = p
            neg_clause = self._clause_negative(toks)
            if not neg_clause:
                kws = [t for i, t in enumerate(toks) if i not in used and t not in _STOP and len(t) > 2
                       and not t.isdigit()]
                for kw in kws[: self.max_keywords]:
                    p = Preference("keyword", kw, 1, 0.4, scope, "rule")
                    prefs.setdefault(p.key, p)
        return list(prefs.values())

    def parse(self, utterance: str) -> Intent:
        prefs = self.extract(utterance)
        comp = parse_comparative(utterance, self.lx)
        if comp is not None:
            # the attribute words ("funnier", "that") must not become free-text keywords
            prefs = [p for p in prefs if p.attr != "keyword"]
            if comp.anchor_kind in ("named", "named_author"):
                prefs = [p for p in prefs if not (p.attr in ("book", "author") and p.value == comp.anchor_title)]
        full = " ".join(_toks(utterance))
        scope = "now" if _has(full, _NOW) else ("lasting" if _has(full, _LASTING) else "unspecified")
        return Intent(prefs, comp, scope, _has(full, _CUES), "rule")

    @staticmethod
    def _clause_negative(toks) -> bool:
        s = " ".join(toks)
        return any(re.search(r"\b" + re.escape(" ".join(c)) + r"\b", s) for c in _NEG_CUES)

    @staticmethod
    def _polarity(toks, start) -> tuple[int, float]:
        """Left-to-right scan of the clause up to the mention. A negation cue negates everything after it
        (so 'not fantasy or romance' negates both) until a later positive/'want' cue that is not itself
        governed by the negation ('don't want' stays negative, 'not in the mood for X today, I want Y' flips)."""
        neg, pos_w, neg_end = 0.0, 0.6, -10
        i = 0
        while i < start:
            hit = None
            for n in (3, 2, 1):
                ph = tuple(toks[i:i + n])
                if ph in _NEG_CUES and not (ph == ("over",)):
                    hit = ("neg", n, _NEG_CUES[ph])
                    break
                if ph in _POS_CUES or ph in _RESET:
                    hit = ("pos", n, _POS_CUES.get(ph, 0.7))
                    break
            if hit is None:
                i += 1
                continue
            kind, n, w = hit
            if kind == "neg":
                neg, neg_end = max(w, neg) if neg else w, i + n
            elif not (neg and i - neg_end < 2):
                neg, pos_w = 0.0, max(w, 0.6)
            i += n
        if neg:
            return -1, neg
        return 1, pos_w


_RESET = {tuple(c.split()) for c in ["want", "wanna", "prefer", "need", "looking for", "try", "give me", "how about",
                                      "craving", "d like", "love", "loved", "like", "enjoy", "into", "fan of"]}


# ----------------------------------------------------------------------------------------------
PROMPT = """You turn one message from a user of a book recommender into structured intent.
Return ONLY one JSON object, no prose, with exactly these keys:
{{"preferences": [{{"attr": one of ["genre","tag","author","series","book","keyword"], "value": string,
                   "polarity": "like" or "dislike", "confidence": number 0-1,
                   "scope": "now" | "lasting" | "unspecified"}}],
 "scope": "now" | "lasting" | "unspecified",
 "contradiction_cue": true or false,
 "comparative": null or {{"anchor": {{"type": "last_shown" | "last_liked" | "named" | "named_author", "title": string or null}},
                         "attribute": string, "direction": "more" or "less"}}}}
Rules:
- "tag"/"genre" are themes and kinds of books, "author"/"series"/"book" are named entities (full name), "keyword" is anything else (mood, style).
- Negations, "instead of", "not in the mood for", "tired of" give polarity "dislike".
- scope "now" = only for this session/mood ("today", "this time", "for now"); "lasting" = a permanent taste change ("from now on", "no longer", "I've changed"); otherwise "unspecified".
- contradiction_cue is true when the user signals that this departs from or reverses what they usually like ("usually I love X but", "for a change", "forget X").
- comparative is for requests relative to a specific book: "funnier than the last one" -> anchor last_shown, attribute "funny", direction "more"; "like <title> but shorter" -> anchor named with that title, attribute "short"; "less dark than that" -> direction "less". Use null if the message is not comparative. Do not also list the attribute or anchor as a preference.
Known tags (prefer these spellings): {tags}
Message: {utterance}
JSON:"""


def _parse_json(txt: str):
    """The JSON value (object or array, whichever starts first) embedded in the model's reply."""
    cands = sorted((m.start(), pat) for pat in (r"\{.*\}", r"\[.*\]") if (m := re.search(pat, txt, flags=re.S)))
    for _, pat in cands:
        try:
            return json.loads(re.search(pat, txt, flags=re.S).group(0))
        except json.JSONDecodeError:
            continue
    raise ValueError("no JSON object in LLM output")


_parse_json_array = _parse_json  # backwards-compatible name


class LLMExtractor(PreferenceExtractor):
    """`complete` is any callable str->str (see `convrec.llm.make_complete`), so tests inject a stub and users plug in
    any provider. Every value the model returns is grounded against the catalog (exact, canonical-tag, then fuzzy match;
    unknown tags become keywords) and any failure - network, bad JSON, empty reply - degrades to the rule extractor."""
    name = "llm"

    def __init__(self, complete: Callable[[str], str], lexicon: Lexicon, fallback: Optional[PreferenceExtractor] = None,
                 n_tags_in_prompt: int = 60):
        self.complete, self.lx = complete, lexicon
        self.fallback = fallback if fallback is not None else RuleExtractor(lexicon)
        self.tags_hint = ", ".join(lexicon.names["tag"][:n_tags_in_prompt])
        self.last_error: Optional[str] = None
        self.n_fallbacks = 0
        self.n_calls = 0
        self.last_raw: Optional[str] = None     # kept in memory only, for debugging; never written to disk

    def _ground(self, attr, value) -> tuple[str, str, str]:
        v = value.strip().lower()
        if attr in ("tag", "genre"):
            v = canon_tag(v)
            pool = self.lx.names["tag"] + self.lx.names["genre"]
            if v in pool:
                return ("genre" if v in self.lx.names["genre"] and v not in self.lx.names["tag"] else "tag"), v, ""
            m = get_close_matches(v, pool, n=1, cutoff=0.85)
            return ("tag", m[0], "") if m else ("keyword", v, "")
        if attr in ("author", "series", "book"):
            pool = self.lx.names[attr]
            if v in pool:
                ref = self.lx.phrases.get(tuple(_toks(v)), ("", "", ""))[2] if attr == "book" else ""
                return attr, v, ref
            m = get_close_matches(v, pool, n=1, cutoff=0.8)
            if m:
                ref = self.lx.phrases.get(tuple(_toks(m[0])), ("", "", ""))[2] if attr == "book" else ""
                return attr, m[0], ref
            return "keyword", v, ""
        return "keyword", v, ""

    def _ground_comparative(self, c) -> Optional[Comparative]:
        if not isinstance(c, dict):
            return None
        attribute = str(c.get("attribute") or "").strip().lower()
        if not attribute:
            return None
        d = str(c.get("direction", "more")).strip().lower()
        direction = -1 if d.startswith(("less", "-", "fewer", "down", "decr")) else 1
        anc = c.get("anchor") or {}
        kind = str(anc.get("type", "last_shown")).lower()
        title = str(anc.get("title") or "").strip().lower()
        if kind not in ("last_shown", "last_liked", "named", "named_author"):
            kind = "named" if title else "last_shown"
        if kind in ("named", "named_author") and title:
            a, v, _ = self._ground("book" if kind == "named" else "author", title)
            if a == "keyword":  # the other entity type?
                a, v, _ = self._ground("author" if kind == "named" else "book", title)
            if a == "keyword":
                kind, title = "named", title        # unknown to the catalog; the resolver will fall back
            else:
                kind, title = ("named" if a == "book" else "named_author"), v
        elif kind in ("named", "named_author"):
            kind = "last_shown"
        return Comparative(kind, title, attribute, direction, "llm")

    def parse(self, utterance: str) -> Intent:
        try:
            self.n_calls += 1
            raw = self.complete(PROMPT.format(tags=self.tags_hint, utterance=utterance))
            self.last_raw = raw
            data = _parse_json(raw)
            legacy = isinstance(data, list)
            items = data if legacy else data.get("preferences") or []
            iscope = "unspecified" if legacy else data.get("scope", "unspecified")
            iscope = iscope if iscope in ("now", "lasting", "unspecified") else "unspecified"
            cue = False if legacy else bool(data.get("contradiction_cue", False))
            comp = parse_comparative(utterance, self.lx) if legacy else self._ground_comparative(data.get("comparative"))
            out = []
            for it in items:
                if not isinstance(it, dict):
                    continue
                attr = str(it.get("attr", "keyword")).lower()
                if attr not in ATTRS or not str(it.get("value", "")).strip():
                    continue
                pol = -1 if str(it.get("polarity", "like")).lower().startswith("dis") else 1
                scope = it.get("scope", "unspecified")
                scope = scope if scope in ("now", "lasting") else iscope
                try:
                    conf = float(min(1.0, max(0.0, float(it.get("confidence", 0.7)))))
                except (TypeError, ValueError):
                    conf = 0.7
                a, v, ref = self._ground(attr, str(it["value"]))
                out.append(Preference(a, v, pol, conf, scope, "llm", ref))
            if not out and comp is None:
                if not legacy and isinstance(data, dict) and "preferences" in data:
                    self.last_error = None          # valid reply: nothing to extract; let the rules look for keywords
                    return Intent(self.fallback.extract(utterance), None, iscope, cue, "llm")
                raise ValueError("LLM returned no usable preferences")
            self.last_error = None
            return Intent(out, comp, iscope, cue, "llm")
        except Exception as e:  # noqa: BLE001 - network/JSON/anything: degrade, never crash a conversation
            self.last_error = redact(f"{type(e).__name__}: {e}")
            self.n_fallbacks += 1
            return self.fallback.parse(utterance) if hasattr(self.fallback, "parse") else \
                Intent(self.fallback.extract(utterance), source="rule")

    def extract(self, utterance: str) -> list[Preference]:
        return self.parse(utterance).prefs


def build_extractor(kind: str, lexicon: Lexicon, complete: Optional[Callable[[str], str]] = None) -> PreferenceExtractor:
    """kind: 'rule' | 'llm' | 'auto' (llm if an API key is configured or `complete` is given, else rule)."""
    if kind == "rule":
        return RuleExtractor(lexicon)
    if kind == "llm":
        return LLMExtractor(complete or make_complete(), lexicon)
    if kind == "auto":
        keyed = have_key() or bool(os.environ.get("OPENAI_API_KEY") or os.environ.get("ANTHROPIC_API_KEY"))
        return build_extractor("llm" if (complete or keyed) else "rule", lexicon, complete)
    raise ValueError(f"unknown extractor kind {kind!r}")
