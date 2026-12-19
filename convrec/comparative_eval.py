"""Simulated evaluation of comparative requests ("funnier than the last one", "shorter than that").

What this does and does not show (repeated in results.md):
  * Anchor: the user's most recent *liked* history book, injected as "the book the bot just showed". It was not
    chosen by this system.
  * Attribute concepts are groups of shelf tags (funny = humor/comedy, dark = horror/gothic/death/grief, ...). Ground
    truth is "a held-out liked book that carries one of the concept's tags and the anchor does not". Shelf tags are
    noisy and are also part of the text the encoder sees, so this measures whether the shift moves retrieval toward
    the attribute, not whether humans agree the result is "funnier".
  * "attribute_only (names the tag)" is a strong reference that is told the ground-truth tag outright.
  * The "LLM stub" returns the correct structure for each template (oracle parse). It tests the plumbing from
    structured intent to ranking, not the accuracy of any real LLM.
"""
from __future__ import annotations

import copy
import json
import re

import numpy as np

from .comparative import parse_comparative
from .evaluate import K, boot_ci, rank_metrics
from .extractor import LLMExtractor, RuleExtractor

CONCEPTS = {  # adjective -> (surface comparative, tags counted as "has the attribute")
    "funny": ("funnier", {"humor", "comedy"}),
    "dark": ("darker", {"horror", "gothic", "death", "grief"}),
    "sad": ("sadder", {"grief", "death", "tragedy"}),
    "romantic": ("more romantic", {"romance", "romanticism"}),
    "spiritual": ("more spiritual", {"spirituality", "religion", "mysticism", "buddhism", "zen", "sufism"}),
    "political": ("more political", {"politics", "social justice"}),
    "philosophical": ("more philosophical", {"philosophy"}),
    "historical": ("more historical", {"history", "historical", "historical fiction"}),
    "feminist": ("more feminist", {"feminism", "feminist", "women authors", "women writers"}),
    "religious": ("more religious", {"religion", "christianity", "islam", "theology"}),
    "mythological": ("more mythological", {"mythology", "folklore", "fairy tales", "epic"}),
}
TPL_A = ["{c} than the last one.", "I'd like something {c} than that.", "Can I get {c} than that one, please?",
         "Give me something {c} than the last one."]
TPL_B = ["Keep that vibe but turn up the {adj}.", "That's close - dial the {adj} up a notch.",
         "Same kind of thing, just with a lot of {adj} in it."]
TPL_LESS_A = ["{c} than the last one.", "Something {c} than that, please."]
NUMERIC = {  # name -> (surface, kind, sign)
    "shorter": ("shorter", "pages", -1), "longer": ("longer", "pages", +1),
    "newer": ("newer", "year", +1), "older": ("older", "year", -1),
}


def concept_masks(art):
    out = {}
    for name, (_, tags) in CONCEPTS.items():
        cols = [art.key2col[f"tag::{t}"] for t in tags if f"tag::{t}" in art.key2col]
        out[name] = (np.asarray(art.K[:, cols].sum(1)).ravel() > 0) if cols else np.zeros(art.n, bool)
    return out


def _last_liked(art, u):
    it, r = art.user_hist[u]
    liked = it[r >= art.cfg.positive_rating]
    return int(liked[-1]) if len(liked) else None


def make_cases(art, users, masks, rng, min_targets=2):
    """One 'more X' case per user: anchor lacks concept X, >= min_targets held-out liked books have it."""
    cases = []
    for u in users:
        a = _last_liked(art, u)
        if a is None:
            continue
        hi, hr = art.user_hold[u]
        liked = set(int(i) for i in hi[hr >= art.cfg.positive_rating])
        best = None
        for name, m in masks.items():
            if m[a]:
                continue
            tg = {i for i in liked if m[i]}
            if len(tg) >= min_targets and (best is None or len(tg) > len(best[1])):
                best = (name, tg)
        if best:
            cases.append(dict(u=u, anchor=a, concept=best[0], targets=best[1], liked=liked))
    return cases


def make_less_cases(art, users, masks):
    """'less X' cases: the anchor carries concept X; success = results that do not."""
    cases = []
    for u in users:
        a = _last_liked(art, u)
        if a is None:
            continue
        hi, hr = art.user_hold[u]
        liked = set(int(i) for i in hi[hr >= art.cfg.positive_rating])
        names = [n for n, m in masks.items() if m[a]]
        if names and liked:
            cases.append(dict(u=u, anchor=a, concept=names[0], liked=liked))
    return cases


def _session(rec, u, anchor):
    s = rec.start_session(u)
    s.last_recs = [anchor]
    s.excluded.add(anchor)
    return s


def _top(rec, s, k=K):
    idx, *_ = rec.rank(s, k, mark_shown=False)
    return [int(i) for i in idx]


class ShiftOnly(RuleExtractor):
    """Rule parser with every ordinary preference removed, so only the comparative shift can move the ranking
    (the plain rule parser also records e.g. tag=romance for "more romantic", which helps for reasons unrelated to
    the Rocchio shift)."""

    def parse(self, utterance):
        it = super().parse(utterance)
        it.prefs = []
        return it


def stub_complete_for(table):
    """LLM stub: returns the structured JSON registered for the utterance found in the prompt."""
    def complete(prompt):
        utt = prompt.rsplit("Message:", 1)[1].rsplit("\nJSON:", 1)[0].strip()
        return json.dumps(table[utt])
    return complete


def _utt(rng, concept, family):
    c, _ = CONCEPTS[concept][0], None
    if family == "A":
        return TPL_A[rng.randint(len(TPL_A))].format(c=c)
    return TPL_B[rng.randint(len(TPL_B))].format(adj=concept)


def _comp_json(concept, direction="more", kind="last_shown"):
    return {"preferences": [], "scope": "unspecified", "contradiction_cue": False,
            "comparative": {"anchor": {"type": kind, "title": None}, "attribute": concept, "direction": direction}}


def eval_more(art, ranker, cases, masks, beta=None, profile_w=None, seed=17, families=("A", "B"), only=None):
    """Returns {condition: {metric: [per-user values]}}."""
    from .recommender import ConvRec
    cfg = copy.copy(art.cfg)
    if beta is not None:
        cfg.rocchio_beta = beta
    if profile_w is not None:
        cfg.rocchio_profile_weight = profile_w
    rng = np.random.RandomState(seed)
    stub_table, utts = {}, []
    for cs in cases:
        row = {}
        for f in families:
            t = _utt(rng, cs["concept"], f)
            stub_table[t] = _comp_json(cs["concept"])
            row[f] = t
        utts.append(row)
    rule = RuleExtractor(art.lex)
    shift_only = ShiftOnly(art.lex)
    stub = LLMExtractor(stub_complete_for(stub_table), art.lex)
    res = {}

    def add(cond, cs, top):
        m = masks[cs["concept"]]
        r = res.setdefault(cond, {})
        rm = rank_metrics(top, cs["targets"])
        r.setdefault("recall@10 (target = liked + has attribute)", []).append(rm["recall"])
        r.setdefault("recall@10 (all later liked)", []).append(rank_metrics(top, cs["liked"])["recall"])
        r.setdefault("attribute share@10", []).append(float(np.mean([m[i] for i in top])) if top else 0.0)
        r.setdefault("cosine to anchor@10", []).append(float(np.mean(art.emb[top] @ art.emb[cs["anchor"]])) if top else 0.0)

    def run(cond, cs, text, extractor, beta_override=None):
        if only is not None and cond[0] not in only:
            return type("S", (), {"shift": None})()
        rec = ConvRec(art, extractor, ranker, adaptive_questions=False)
        rec.cfg = copy.copy(cfg)
        if beta_override is not None:
            rec.cfg.rocchio_beta = beta_override
        s = _session(rec, cs["u"], cs["anchor"])
        rec.observe(s, text)
        add(cond, cs, _top(rec, s))
        return s

    parsed = {f: [] for f in families}
    fa, fb = families[0], families[-1]
    for cs, row in zip(cases, utts):
        names = CONCEPTS[cs["concept"]][1]
        tagname = sorted(t for t in names if t in art.lex.names["tag"])
        run("1. no comparative (history + memory only)", cs, "Recommend me something good.", rule)
        run("2. anchor only: same anchor, no shift (stub, beta=0)", cs, row[fb], stub, beta_override=0.0)
        if tagname:
            run("3. reference: attribute only, names the tag outright", cs, f"I'd like something about {tagname[0]}.", rule)
        run("4. Rocchio shift only (LLM stub = oracle parse)", cs, row[fb], stub)
        run("5. Rocchio shift only (rule parser, phrasing A)", cs, row[fa], shift_only)
        s = run("6. rule parser, phrasing A, as shipped (shift + tag prefs it also finds)", cs, row[fa], rule)
        parsed[fa].append(s.shift is not None)
        if fb != fa:
            s = run("7. rule parser, phrasing B (paraphrase)", cs, row[fb], rule)
            parsed[fb].append(s.shift is not None)
    out = {k: v for k, v in res.items()}
    out["_parse_rate"] = {f: float(np.mean(v)) if v else float("nan") for f, v in parsed.items()}
    return out


def eval_less(art, ranker, cases, masks, seed=19):
    from .recommender import ConvRec
    rng = np.random.RandomState(seed)
    rule = RuleExtractor(art.lex)
    res = {}

    def add(cond, cs, top):
        m = masks[cs["concept"]]
        r = res.setdefault(cond, {})
        r.setdefault("attribute share@10 (lower is better)", []).append(float(np.mean([m[i] for i in top])) if top else 0.0)
        r.setdefault("cosine to anchor@10", []).append(float(np.mean(art.emb[top] @ art.emb[cs["anchor"]])) if top else 0.0)
        r.setdefault("recall@10 (all later liked)", []).append(rank_metrics(top, cs["liked"])["recall"])

    for cs in cases:
        c = CONCEPTS[cs["concept"]][0]
        word = {"funny": "less funny", "dark": "less dark", "sad": "less sad"}.get(cs["concept"], "less " + cs["concept"])
        text = TPL_LESS_A[rng.randint(2)].format(c=word)
        for cond, t, beta in (("anchor only (beta=0)", text, 0.0), ("'less X than that' (rule parser)", text, None)):
            rec = ConvRec(art, rule, ranker, adaptive_questions=False)
            rec.cfg = copy.copy(art.cfg)
            if beta is not None:
                rec.cfg.rocchio_beta = beta
            s = _session(rec, cs["u"], cs["anchor"])
            rec.observe(s, t)
            add(cond, cs, _top(rec, s))
    return res


def eval_numeric(art, ranker, users, seed=23):
    from .recommender import ConvRec
    cat = art.cat
    pages, year = cat["num_pages"].to_numpy(float), cat["publication_year"].to_numpy(float)
    rule = RuleExtractor(art.lex)
    out = {}
    for name, (word, kind, sign) in NUMERIC.items():
        vals = pages if kind == "pages" else year
        res = {}
        n = 0
        for u in users:
            a = _last_liked(art, u)
            if a is None or np.isnan(vals[a]) or vals[a] <= 0:
                continue
            hi, hr = art.user_hold[u]
            liked = set(int(i) for i in hi[hr >= art.cfg.positive_rating])
            ref = vals[a]
            ok = (lambda v: v <= ref * 0.85) if (kind == "pages" and sign < 0) else \
                 (lambda v: v >= ref * 1.15) if kind == "pages" else \
                 (lambda v: v >= ref + 5) if sign > 0 else (lambda v: v <= ref - 5)
            tg = {i for i in liked if not np.isnan(vals[i]) and vals[i] > 0 and ok(vals[i])}
            if len(tg) < 2:
                continue
            n += 1
            for cond, text in (("no comparative", "Recommend me something good."),
                               ("comparative (rule parser)", f"{word.title()} than the last one.")):
                rec = ConvRec(art, rule, ranker, adaptive_questions=False)
                s = _session(rec, u, a)
                rec.observe(s, text)
                top = _top(rec, s)
                r = res.setdefault(cond, {})
                r.setdefault("recall@10 (target = liked + satisfies constraint)", []).append(rank_metrics(top, tg)["recall"])
                r.setdefault(f"share of top-10 satisfying '{word}'", []).append(
                    float(np.mean([(not np.isnan(vals[i]) and vals[i] > 0 and ok(vals[i])) for i in top])) if top else 0.0)
        out[word] = dict(n=n, res=res)
    return out


def eval_parse(art, users, seed=29):
    """Rule-parser accuracy on generated comparatives, and its false-positive rate on ordinary requests."""
    from .simulate import opening
    rng = np.random.RandomState(seed)
    ok = {"A": [], "B": []}
    for i in range(300):
        name = list(CONCEPTS)[i % len(CONCEPTS)]
        for f in "AB":
            t = _utt(rng, name, f)
            c = parse_comparative(t, art.lex)
            ok[f].append(bool(c and c.attribute == name and c.direction == 1 and c.anchor_kind == "last_shown"))
    fp, n = 0, 0
    for u in users:
        it, r = art.user_hist[u]
        for fam in "AB":
            n += 1
            fp += parse_comparative(opening(art, it, r, rng, fam).text, art.lex) is not None
    return dict(accuracy_A=float(np.mean(ok["A"])), accuracy_B=float(np.mean(ok["B"])), false_positive=fp, n_ordinary=n)


def tune(art, ranker, val_users, masks, betas=(0.4, 0.8, 1.2, 2.0, 3.0, 4.0), pws=(0.5, 1.0, 2.0)):
    cases = make_cases(art, val_users, masks, np.random.RandomState(1))
    rows = []
    for b in betas:
        for pw in pws:
            r = eval_more(art, ranker, cases, masks, beta=b, profile_w=pw, families=("A",), only="5")
            key = "5. Rocchio shift only (rule parser, phrasing A)"
            rows.append((b, pw, float(np.mean(r[key]["recall@10 (target = liked + has attribute)"])),
                         float(np.mean(r[key]["attribute share@10"])), float(np.mean(r[key]["cosine to anchor@10"]))))
    return len(cases), rows


def summarize_block(res):
    out = {}
    for cond, d in res.items():
        if cond.startswith("_"):
            continue
        out[cond] = {m: boot_ci(v) for m, v in d.items()}
    return out
