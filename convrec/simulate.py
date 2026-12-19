"""Simulated users for evaluation.

Honesty notes (also repeated in the results write-up):
  * Utterances are generated from *templates* filled with attributes mined from the user's real reading history, so
    they are far cleaner than real chat. Family "A" uses phrasings the RuleExtractor's cue lists were written for;
    family "B" is a paraphrase set that deliberately avoids those cues, to expose the extractor's limits.
  * The targets (held-out later interactions rated >= 4) are real; the conversations are not.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from .extractor import Lexicon

TAG_TPL_A = ["I'd like something about {t}.", "Looking for {t} books.", "Recommend me some {t}.", "I love {t}."]
AUTH_TPL_A = ["I love {a}.", "Do you have anything by {a}?", "I'm a big fan of {a}."]
BOTH_TPL_A = ["I enjoy {a} and {t}.", "Looking for {t}, maybe something like {a}."]
NEG_A = [" But not {n}.", " I don't like {n}.", " No {n} please."]
PIVOT_A = ["I'm not in the mood for {A} today, I want something {B} this time.",
           "Not {A} today - give me {B} instead.", "Give me {B} instead of {A}, just for tonight."]

TAG_TPL_B = ["I've been devouring {t} lately.", "{T} is totally my thing right now.", "Surprise me with {t}.",
             "My shelf is full of {t}; hit me with more."]
AUTH_TPL_B = ["Hit me with {a}, can't get enough.", "{a} is a favorite of mine.", "Anything {a} wrote, I'm in."]
BOTH_TPL_B = ["{a} and {t} are my jam."]
NEG_B = [" {n} bores me to tears.", " Steer clear of {n}.", " {n} isn't my thing."]
PIVOT_B = ["Forget {A} tonight, {B} is what I'm craving.", "I'm so over {A}. Need some {B}.",
           "{A} again? Nah, {B} this time."]


def user_bucket(user_id: str) -> int:
    return int(hashlib.md5(str(user_id).encode()).hexdigest(), 16) % 10


def split_users(user_ids, n_train=None):
    tr = [u for u in user_ids if user_bucket(u) <= 6]
    va = [u for u in user_ids if user_bucket(u) == 7]
    te = [u for u in user_ids if user_bucket(u) >= 8]
    return tr, va, te


def top_keys(art, items, attr, n=3, min_count=2):
    """Most frequent `attr::value` keys among `items`, restricted to values the extractor lexicon can recognise."""
    if len(items) == 0:
        return []
    counts = np.asarray(art.K[items].sum(0)).ravel()
    out = []
    for c in np.argsort(-counts)[: 400]:
        if counts[c] < min_count:
            break
        a, v = art.col_key[c].split("::", 1)
        if a != attr:
            continue
        if attr == "tag" and v not in art.lex.names["tag"]:
            continue
        if attr == "tag" and v in Lexicon.AMBIGUOUS_TAGS:
            continue
        out.append(v)
        if len(out) >= n:
            break
    return out


@dataclass
class Utterance:
    text: str
    gold: list  # [(attr, value, polarity)]
    kind: str = "standard"


def opening(art, items, ratings, rng: np.random.RandomState, family="A") -> Utterance:
    liked = items[ratings >= art.cfg.positive_rating]
    tags = top_keys(art, liked, "tag", 4)
    auths = top_keys(art, liked, "author", 2)
    disliked = items[(ratings > 0) & (ratings <= 2)]
    negs = [t for t in top_keys(art, disliked, "tag", 3, min_count=2) if t not in tags]
    mode = rng.choice(["tag", "author", "both", "generic"], p=[0.45, 0.2, 0.25, 0.1])
    if mode in ("author", "both") and not auths:
        mode = "tag"
    if mode in ("tag", "both") and not tags:
        mode = "generic"
    A = family == "A"
    gold = []
    if mode == "generic":
        text = "Recommend me something good."
    elif mode == "tag":
        t = tags[rng.randint(min(2, len(tags)))]
        text = (TAG_TPL_A if A else TAG_TPL_B)[rng.randint(4)].format(t=t, T=t.title())
        gold.append(("tag", t, 1))
    elif mode == "author":
        a = auths[0]
        text = (AUTH_TPL_A if A else AUTH_TPL_B)[rng.randint(3)].format(a=a.title())
        gold.append(("author", a, 1))
    else:
        t, a = tags[0], auths[0]
        text = (BOTH_TPL_A if A else BOTH_TPL_B)[rng.randint(2 if A else 1)].format(a=a.title(), t=t)
        gold += [("tag", t, 1), ("author", a, 1)]
    if negs and rng.rand() < 0.3 and mode != "generic":
        n = negs[0]
        text += (NEG_A if A else NEG_B)[rng.randint(3)].format(n=n)
        gold.append(("tag", n, -1))
    return Utterance(text, gold)


def pivot_pair(art, items, ratings, hold_items, hold_ratings):
    """A = user's dominant liked tag in history; B = tag common among later positives but not A.
    Returns (A, B, relevant_B_items) or None."""
    liked = items[ratings >= art.cfg.positive_rating]
    hp = hold_items[hold_ratings >= art.cfg.positive_rating]
    tagsA = top_keys(art, liked, "tag", 1, min_count=3)
    if not tagsA or len(hp) == 0:
        return None
    A = tagsA[0]
    candB = [t for t in top_keys(art, hp, "tag", 6, min_count=1) if t != A]
    ka = art.key2col.get(f"tag::{A}")
    for B in candB:
        kb = art.key2col.get(f"tag::{B}")
        if kb is None or ka is None:
            continue
        hasB = np.asarray(art.K[hp][:, kb].todense()).ravel() > 0
        hasA = np.asarray(art.K[hp][:, ka].todense()).ravel() > 0
        relB = hp[hasB & ~hasA]
        if len(relB) >= 1:
            return A, B, relB
    return None


def pivot_utterance(A, B, rng, family="A") -> Utterance:
    tpl = (PIVOT_A if family == "A" else PIVOT_B)[rng.randint(3)]
    return Utterance(tpl.format(A=A, B=B), [("tag", A, -1), ("tag", B, 1)], "pivot")
