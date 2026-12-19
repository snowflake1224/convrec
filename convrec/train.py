"""Train the LightGBM LambdaRank reranker on simulated sessions built from real histories.

For each training user: history = first 80% of their interactions (temporal), a session is simulated from the history
(opening utterance, or a pivot utterance), and the label of a candidate is whether the user *later* liked it
(rating >= 4 in the held-out 20%; for pivot sessions, only held-out likes that carry the pivot tag count)."""
from __future__ import annotations

import numpy as np

from .config import Config
from .extractor import RuleExtractor
from .ranker import FEATURES, Ranker
from .recommender import Artifacts, ConvRec
from .simulate import opening, pivot_pair, pivot_utterance, split_users


def _labels(art, c, hold_items, hold_ratings, rel_override=None):
    lab = np.zeros(len(c), dtype=np.float32)
    gain = {int(i): (2 if r >= 5 else 1) for i, r in zip(hold_items, hold_ratings) if r >= art.cfg.positive_rating}
    if rel_override is not None:
        rel_override = set(int(i) for i in rel_override)
        gain = {i: g for i, g in gain.items() if i in rel_override}
    for j, i in enumerate(c):
        lab[j] = gain.get(int(i), 0)
    return lab


def build_rank_dataset(art: Artifacts, users, seed=0, pivot_frac=0.25, family_b_frac=0.3, comp_frac=0.2, verbose=True):
    from .comparative_eval import _utt, concept_masks, make_cases
    rng = np.random.RandomState(seed)
    masks = concept_masks(art) if comp_frac > 0 else {}
    rec = ConvRec(art, RuleExtractor(art.lex), ranker=None, adaptive_questions=False)
    Xs, ys, gs = [], [], []
    for n, u in enumerate(users):
        if u not in art.user_hist or u not in art.user_hold:
            continue
        items, ratings = art.user_hist[u]
        hi, hr = art.user_hold[u]
        if (hr >= art.cfg.positive_rating).sum() == 0:
            continue
        fam = "B" if rng.rand() < family_b_frac else "A"
        rel = None
        utt = None
        anchor = None
        if rng.rand() < comp_frac:
            case = make_cases(art, [u], masks, rng)
            if case:
                anchor, rel = case[0]["anchor"], case[0]["targets"]
                utt = type("U", (), {"text": _utt(rng, case[0]["concept"], "A")})()
        if utt is None and rng.rand() < pivot_frac:
            pp = pivot_pair(art, items, ratings, hi, hr)
            if pp is not None:
                A, B, relB = pp
                utt, rel = pivot_utterance(A, B, rng, fam), relB
        if utt is None:
            utt = opening(art, items, ratings, rng, fam)
        sess = rec.start_session(u)
        if anchor is not None:            # comparative session: "the last book shown" is the user's latest liked book
            sess.last_recs = [anchor]
            sess.excluded.add(anchor)
        rec.observe(sess, utt.text)
        c, F, _ = rec.features(sess)
        if len(c) == 0:
            continue
        y = _labels(art, c, hi, hr, rel)
        if y.max() == 0:
            continue
        Xs.append(F)
        ys.append(y)
        gs.append(len(c))
        if verbose and (n + 1) % 500 == 0:
            print(f"[train] {n+1}/{len(users)} users, {len(gs)} groups")
    return np.vstack(Xs), np.concatenate(ys), gs


def train_ranker(art: Artifacts, n_train=3000, n_val=500, verbose=True) -> Ranker:
    cfg = art.cfg
    ids = [u for u in art.user_hist if u in art.user_hold]
    tr, va, _ = split_users(sorted(ids))
    rng = np.random.RandomState(cfg.seed)
    tr = list(rng.permutation(tr)[:n_train])
    va = list(rng.permutation(va)[:n_val])
    X, y, g = build_rank_dataset(art, tr, seed=1, verbose=verbose)
    Xv, yv, gv = build_rank_dataset(art, va, seed=2, verbose=verbose)
    if verbose:
        print(f"[train] train rows {len(y):,} groups {len(g):,}; val rows {len(yv):,} groups {len(gv):,}; "
              f"pos rate {float((y>0).mean()):.4f}")
    r = Ranker.train(X, y, g, Xv, yv, gv, cfg)
    r.save(cfg.path("ranker"))
    if verbose:
        print(f"[train] best_iter {r.meta['best_iteration']}  val ndcg@10 {r.meta['val_ndcg10']:.4f}")
        print("[train] gain:", {k: round(v) for k, v in sorted(r.meta['importance'].items(), key=lambda x: -x[1])})
    return r
