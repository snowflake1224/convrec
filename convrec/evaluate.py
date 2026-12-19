"""Honest simulated-user evaluation. See `simulate.py` for what is and is not realistic."""
from __future__ import annotations

import copy
import json
import math
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from .extractor import RuleExtractor
from .memory import MemoryStore
from .ranker import FEATURES, Ranker
from .recommender import Artifacts, ConvRec
from .simulate import opening, pivot_pair, pivot_utterance, split_users

K = 10
COL = {n: i for i, n in enumerate(FEATURES)}


def rank_metrics(ranked, pos: set, k=K):
    ranked = list(ranked[:k])
    hits = [1 if i in pos else 0 for i in ranked]
    dcg = sum(h / math.log2(r + 2) for r, h in enumerate(hits))
    idcg = sum(1 / math.log2(r + 2) for r in range(min(len(pos), k)))
    rr = next((1 / (r + 1) for r, h in enumerate(hits) if h), 0.0)
    return dict(recall=sum(hits) / max(len(pos), 1), ndcg=dcg / idcg if idcg else 0.0, hit=float(any(hits)), mrr=rr)


def boot_ci(x, n=1000, seed=0):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return (float("nan"),) * 3
    rng = np.random.RandomState(seed)
    m = [x[rng.randint(0, len(x), len(x))].mean() for _ in range(n)]
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def paired_diff_ci(a, b, n=2000, seed=0):
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.RandomState(seed)
    m = [d[rng.randint(0, len(d), len(d))].mean() for _ in range(n)]
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def eligible_users(art: Artifacts, n_max, seed=7, min_hist=10):
    _, _, te = split_users(sorted(u for u in art.user_hist if u in art.user_hold))
    rng = np.random.RandomState(seed)
    te = [u for u in rng.permutation(te)
          if len(art.user_hist[u][0]) >= min_hist and (art.user_hold[u][1] >= art.cfg.positive_rating).sum() >= 1]
    return te[:n_max]


def _pos(art, u):
    hi, hr = art.user_hold[u]
    return set(int(i) for i in hi[hr >= art.cfg.positive_rating])


def _ranked(rec: ConvRec, sess, text, by=None):
    rec.observe(sess, text)
    idx, _, c, F, _ = rec.rank(sess, K, mark_shown=False)
    if by is not None and len(c):
        o = np.argsort(-F[:, COL[by]])
        return c[o][:K]
    return idx


# ------------------------------------------------------------------------------------------ standard
def eval_standard(art: Artifacts, ranker: Ranker, users, family="A", seed=11):
    rng = np.random.RandomState(seed)
    full = ConvRec(art, RuleExtractor(art.lex), ranker, adaptive_questions=False)
    heur = ConvRec(art, RuleExtractor(art.lex), None, adaptive_questions=False)
    cold_full = ConvRec(art, RuleExtractor(art.lex), ranker, use_history=False, adaptive_questions=False,
                        memory_kwargs=dict(use_ltm=False))
    cold_heur = ConvRec(art, RuleExtractor(art.lex), None, use_history=False, adaptive_questions=False,
                        memory_kwargs=dict(use_ltm=False))
    res = defaultdict(lambda: defaultdict(list))
    for n, u in enumerate(users):
        items, ratings = art.user_hist[u]
        pos = _pos(art, u)
        utt = opening(art, items, ratings, rng, family).text
        hist = set(items.tolist())
        # random / popularity
        pool = np.array([i for i in range(art.n) if i not in hist])
        rnd = rng.choice(pool, K, replace=False)
        pop_rank = [i for i in np.argsort(-art.pop) if i not in hist][:K]
        # CF only (history, no utterance)
        s = full.start_session(u)
        c, F, _ = full.features(s)
        cf_rank = c[np.argsort(-F[:, COL["cf_sim"]])][:K] if len(c) else []
        out = {
            "random": rnd, "popularity": pop_rank, "cf_only (history)": cf_rank,
            "text_only (utterance, no history)": _ranked(cold_heur, cold_heur.start_session(u), utt, by="hybrid"),
            "memory + heuristic scorer": _ranked(heur, heur.start_session(u), utt),
            "memory + LambdaRank (full)": _ranked(full, full.start_session(u), utt),
            "cold-start: utterance only + LambdaRank": _ranked(cold_full, cold_full.start_session(u), utt),
        }
        for name, ranked in out.items():
            for m, v in rank_metrics(ranked, pos).items():
                res[name][m].append(v)
    return {k: {m: v for m, v in d.items()} for k, d in res.items()}


# ------------------------------------------------------------------------------------------ pivot / persistence
def _share(art, ranked, key):
    c = art.key2col.get(key)
    if c is None or len(ranked) == 0:
        return 0.0
    return float((np.asarray(art.K[list(ranked)][:, c].todense()).ravel() > 0).mean())


def eval_pivot(art: Artifacts, ranker: Ranker, users, family="A", seed=13, use_ranker=True):
    rng = np.random.RandomState(seed)
    scorer = ranker if use_ranker else None
    cfg_nodamp = copy.copy(art.cfg)
    cfg_nodamp.session_override = 1.0

    def mk(flat=False, nodamp=False, use_hist=True, ltm=True):
        a = art
        if nodamp:
            a = copy.copy(art)
            a.cfg = cfg_nodamp
        r = ConvRec(a, RuleExtractor(art.lex), scorer, use_history=use_hist, adaptive_questions=False,
                    memory_kwargs=dict(flat=flat, use_ltm=ltm))
        return r

    variants = {
        "history only (no utterance)": mk(),
        "flat memory (no contradiction handling)": mk(flat=True),
        "dual memory, no session damping": mk(nodamp=True),
        "dual memory + contradiction routing": mk(),
        "cold: utterance only (no history)": mk(use_hist=False, ltm=False),
    }
    res = defaultdict(lambda: defaultdict(list))
    ev = defaultdict(list)
    n_used = 0
    for u in users:
        items, ratings = art.user_hist[u]
        hi, hr = art.user_hold[u]
        pp = pivot_pair(art, items, ratings, hi, hr)
        if pp is None:
            continue
        A, B, relB = pp
        utt = pivot_utterance(A, B, rng, family)
        posAll, relB = _pos(art, u), set(int(i) for i in relB)
        n_used += 1
        for name, rec in variants.items():
            with tempfile.TemporaryDirectory() as td:
                rec.store = MemoryStore(td, art.cfg, art.sim_fn)
                s = rec.start_session(u)
                w_before = s.memory.L.get(f"tag::{A}", {}).get("w")
                text = "Recommend me something good." if name.startswith("history only") else utt.text
                prefs, events = rec.observe(s, text)
                idx, *_ = rec.rank(s, K, mark_shown=False)
                m = rank_metrics(idx, relB)
                res[name]["B-recall@10"].append(m["recall"])
                res[name]["B-hit@10"].append(m["hit"])
                res[name]["A-share@10"].append(_share(art, idx, f"tag::{A}"))
                res[name]["B-share@10"].append(_share(art, idx, f"tag::{B}"))
                if name.startswith("dual memory + contradiction"):
                    ev["detected_reversal_on_A"].append(any(e.kind == "reversal" and e.new.value == A for e in events))
                    ev["extractor_got_A_neg_B_pos"].append(
                        any(p.value == A and p.polarity < 0 for p in prefs) and any(p.value == B and p.polarity > 0 for p in prefs))
                rec.end_session(s)
                # next session, no statement
                s2 = rec.start_session(u)
                rec.observe(s2, "Recommend me something good.")
                idx2, *_ = rec.rank(s2, K, mark_shown=False)
                m2 = rank_metrics(idx2, posAll)
                res[name]["session2 recall@10 (all later likes)"].append(m2["recall"])
                res[name]["session2 A-share@10"].append(_share(art, idx2, f"tag::{A}"))
                if name.startswith("dual memory + contradiction") or name.startswith("flat"):
                    wa = s2.memory.L.get(f"tag::{A}", {}).get("w", 0.0)
                    tag = "dual" if name.startswith("dual") else "flat"
                    ev[f"next-session: A still positive in long-term memory ({tag})"].append(float(wa > 0))
                    if w_before is not None:
                        ev[f"next-session: change in long-term weight of A ({tag})"].append(wa - w_before)
    return {k: dict(v) for k, v in res.items()}, {k: v for k, v in ev.items()}, n_used


def eval_false_positive(art, users, family="A", seed=5):
    """On ordinary (non-contradicting) openings, how often does the memory raise a contradiction event?"""
    rng = np.random.RandomState(seed)
    rec = ConvRec(art, RuleExtractor(art.lex), None, adaptive_questions=False)
    n = fp = 0
    for u in users:
        items, ratings = art.user_hist[u]
        utt = opening(art, items, ratings, rng, family)
        if any(g[2] < 0 for g in utt.gold):
            continue
        s = rec.start_session(u)
        _, ev = rec.observe(s, utt.text)
        n += 1
        fp += any(e.kind in ("reversal", "pivot") for e in ev)
    return fp, n


# ------------------------------------------------------------------------------------------ questions
def eval_questions(art, ranker, users, seed=21, max_q=3):
    """Oracle simulated user answers yes iff >= 30% of their later-liked books carry the asked attribute."""
    rng = np.random.RandomState(seed)
    out = {}
    for name, theta, mq in [("no questions", 2.0, 0), ("always ask (theta=0)", 0.0, max_q),
                            (f"adaptive (theta={art.cfg.theta})", art.cfg.theta, max_q), ("adaptive (theta=0.95)", 0.95, max_q)]:
        a = copy.copy(art)
        a.cfg = copy.copy(art.cfg)
        a.cfg.theta, a.cfg.max_questions = theta, mq
        rec = ConvRec(a, RuleExtractor(art.lex), ranker, adaptive_questions=mq > 0)
        r = defaultdict(list)
        rng2 = np.random.RandomState(seed)
        for u in users:
            items, ratings = art.user_hist[u]
            hi, hr = art.user_hold[u]
            posl = hi[hr >= art.cfg.positive_rating]
            pos = set(int(i) for i in posl)
            utt = opening(art, items, ratings, rng2, "A").text
            s = rec.start_session(u)
            resp = rec.respond(s, utt, K)
            nq = 0
            while resp.question is not None and nq < mq:
                q = resp.question
                key = f"{q.attr}::{q.value}"
                col = art.key2col.get(key)
                share = float((np.asarray(art.K[posl][:, col].todense()).ravel() > 0).mean()) if col is not None else 0.0
                ans = "yes" if share >= 0.3 else "no"
                resp = rec.respond(s, ans, K)
                nq += 1
            s.excluded = set(items.tolist())          # score the final ranking as a fresh first page
            idx, *_ = rec.rank(s, K, mark_shown=False)
            m = rank_metrics(idx, pos)
            for k, v in m.items():
                r[k].append(v)
            r["n_questions"].append(nq)
        out[name] = dict(r)
    return out


# ------------------------------------------------------------------------------------------ extractor
def eval_extractor(art, users, family, seed=3, extractor=None):
    from .extractor import RuleExtractor as RE
    rng = np.random.RandomState(seed)
    ex = extractor or RE(art.lex)
    tp = fp = fn = pol_ok = pol_n = 0
    for u in users:
        items, ratings = art.user_hist[u]
        ut = opening(art, items, ratings, rng, family)
        if rng.rand() < 0.4:
            pp = pivot_pair(art, items, ratings, *art.user_hold[u])
            if pp:
                ut = pivot_utterance(pp[0], pp[1], rng, family)
        got = {(p.attr, p.value): p.polarity for p in ex.extract(ut.text) if p.attr != "keyword"}
        gold = {(a, v): pol for a, v, pol in ut.gold}
        for k in gold:
            if k in got:
                tp += 1
                pol_n += 1
                pol_ok += got[k] == gold[k]
            else:
                fn += 1
        fp += sum(1 for k in got if k not in gold)
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return dict(precision=p, recall=r, f1=2 * p * r / max(p + r, 1e-9), polarity_acc=pol_ok / max(pol_n, 1),
                n_utterances=len(users))


def summarize(d, metrics=("recall", "ndcg", "hit", "mrr")):
    return {name: {m: boot_ci(v[m]) for m in metrics if m in v} for name, v in d.items()}


# ------------------------------------------------------------------------------------------ orchestration / report
def run_all(art: Artifacts, ranker: Ranker, n_users=300):
    users = eligible_users(art, 4000)
    out = dict(meta=dict(n_users=n_users, n_catalog=art.n, n_eval_pool=len(users), k=K, tau_eff=art.cfg.tau_eff,
                         tag_pair_cos=getattr(art, "tag_pair_cos", None)))
    out["standardA"] = summarize(eval_standard(art, ranker, users[:n_users], "A"))
    out["standardB"] = summarize(eval_standard(art, ranker, users[:n_users], "B"))
    piv = {}
    for fam in "AB":
        for ur in (True, False):
            r, ev, n = eval_pivot(art, ranker, users[:n_users], fam, use_ranker=ur)
            piv[f'{fam}_{"ltr" if ur else "heuristic"}'] = dict(
                n=n, res={k: {m: boot_ci(v) for m, v in d.items()} for k, d in r.items()},
                events={k: (float(np.nanmean(v)), len(v)) for k, v in ev.items()})
    fp, n = eval_false_positive(art, users[:n_users])
    piv["false_positive"] = dict(fp=fp, n=n)
    out["pivot"] = piv
    out["questions"] = summarize(eval_questions(art, ranker, users[:n_users]),
                                 metrics=("recall", "ndcg", "hit", "mrr", "n_questions"))
    out["extractor"] = {f: eval_extractor(art, users[:max(n_users, 300)], f) for f in "AB"}
    out["comparative"] = run_comparative(art, ranker, users)
    return out


def run_comparative(art, ranker, users):
    """Comparative-request evaluation (see comparative_eval.py); `users` should be a large pool, few qualify."""
    from . import comparative_eval as C
    masks = C.concept_masks(art)
    cases = C.make_cases(art, users, masks, np.random.RandomState(5))
    more = C.eval_more(art, ranker, cases, masks)
    lc = C.make_less_cases(art, users, masks)
    return dict(
        more=dict(n=len(cases), parse_rate=more["_parse_rate"], res=C.summarize_block(more)),
        less=dict(n=len(lc), res=C.summarize_block(C.eval_less(art, ranker, lc, masks))),
        numeric={k: dict(n=v["n"], res=C.summarize_block(v["res"])) for k, v in C.eval_numeric(art, ranker, users).items()},
        parse=C.eval_parse(art, users), n_users_considered=len(users))


def _f(t):
    m, lo, hi = t
    return f"{m:.3f} [{lo:.3f}, {hi:.3f}]"


def format_report(res) -> str:
    L = []
    meta = res.get("meta", {})
    L.append(f"_Simulated-user evaluation; {meta.get('n_users')} test users, catalog {meta.get('n_catalog')} works, "
             f"k={meta.get('k', 10)}. Values are mean [95% bootstrap CI over users]._\n")
    for fam, title in (("standardA", "Opening request, phrasing family A (matches extractor cues)"),
                       ("standardB", "Opening request, phrasing family B (paraphrases)")):
        if fam not in res:
            continue
        L.append(f"### Standard session: {title}\n")
        L.append("| system | Recall@10 | NDCG@10 | Hit@10 | MRR |\n|---|---|---|---|---|")
        for name, d in res[fam].items():
            L.append(f"| {name} | {_f(d['recall'])} | {_f(d['ndcg'])} | {_f(d['hit'])} | {_f(d['mrr'])} |")
        L.append("")
    if "pivot" in res:
        pv = res["pivot"]
        for key in ("A_ltr", "A_heuristic", "B_ltr", "B_heuristic"):
            if key not in pv:
                continue
            fam, sc = key.split("_")
            L.append(f"### Contradiction (pivot) sessions, phrasing {fam}, scorer={'LambdaRank' if sc=='ltr' else 'heuristic'} "
                     f"(n={pv[key]['n']} users)\n")
            L.append("| variant | B-recall@10 | A-share@10 | B-share@10 | next-session recall@10 | next-session A-share@10 |\n|---|---|---|---|---|---|")
            for name, d in pv[key]["res"].items():
                L.append(f"| {name} | {_f(d['B-recall@10'])} | {_f(d['A-share@10'])} | {_f(d['B-share@10'])} | "
                         f"{_f(d['session2 recall@10 (all later likes)'])} | {_f(d['session2 A-share@10'])} |")
            ev = pv[key]["events"]
            L.append("\nMemory events: " + "; ".join(f"{k}: {v[0]:.2f} (n={v[1]})" for k, v in ev.items()) + "\n")
        if "false_positive" in pv:
            f = pv["false_positive"]
            L.append(f"Contradiction false-positive rate on ordinary requests: {f['fp']}/{f['n']} = {f['fp']/max(f['n'],1):.1%}\n")
    if "questions" in res:
        L.append("### Clarifying questions (oracle answers; family A)\n")
        L.append("| policy | Recall@10 | NDCG@10 | Hit@10 | avg questions |\n|---|---|---|---|---|")
        for name, d in res["questions"].items():
            L.append(f"| {name} | {_f(d['recall'])} | {_f(d['ndcg'])} | {_f(d['hit'])} | {d['n_questions'][0]:.2f} |")
        L.append("")
    if "extractor" in res:
        L.append("### Rule extractor accuracy on generated utterances\n")
        L.append("| phrasing | precision | recall | F1 | polarity acc. |\n|---|---|---|---|---|")
        for fam, d in res["extractor"].items():
            L.append(f"| {fam} | {d['precision']:.3f} | {d['recall']:.3f} | {d['f1']:.3f} | {d['polarity_acc']:.3f} |")
        L.append("")
    if "comparative" in res:
        L.extend(format_comparative(res["comparative"]))
    return "\n".join(L)


def format_comparative(cp) -> list:
    L = ["### Comparative requests (simulated; read the caveats in results.md)\n"]
    p = cp.get("parse")
    if p:
        L.append(f"Rule parser on generated comparatives: phrasing A (in-pattern) {p['accuracy_A']:.0%} exact, phrasing B "
                 f"(paraphrase) {p['accuracy_B']:.0%}; flagged as comparative on {p['false_positive']}/{p['n_ordinary']} "
                 "ordinary requests.\n")
    if "more" in cp:
        m = cp["more"]
        L.append(f"**'More X than the last one'** ({m['n']} users; rule-parser parse rate A={m['parse_rate'].get('A', float('nan')):.2f}, "
                 f"B={m['parse_rate'].get('B', float('nan')):.2f})\n")
        mets = list(next(iter(m["res"].values())).keys())
        L.append("| condition | " + " | ".join(mets) + " |\n|---|" + "---|" * len(mets))
        for cond, d in m["res"].items():
            L.append(f"| {cond} | " + " | ".join(_f(d[k]) for k in mets) + " |")
        L.append("")
    if "less" in cp:
        m = cp["less"]
        L.append(f"**'Less X than that'** ({m['n']} users; anchor carries the attribute)\n")
        mets = list(next(iter(m["res"].values())).keys())
        L.append("| condition | " + " | ".join(mets) + " |\n|---|" + "---|" * len(mets))
        for cond, d in m["res"].items():
            L.append(f"| {cond} | " + " | ".join(_f(d[k]) for k in mets) + " |")
        L.append("")
    for word, m in cp.get("numeric", {}).items():
        L.append(f"**'{word.title()} than the last one'** (numeric constraint relative to the anchor; {m['n']} users)\n")
        mets = list(next(iter(m["res"].values())).keys())
        L.append("| condition | " + " | ".join(mets) + " |\n|---|" + "---|" * len(mets))
        for cond, d in m["res"].items():
            L.append(f"| {cond} | " + " | ".join(_f(d[k]) for k in mets) + " |")
        L.append("")
    return L
