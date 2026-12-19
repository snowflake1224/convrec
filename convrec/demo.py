"""Two-(and more)-session contradiction demo on real reading histories."""
from __future__ import annotations

import tempfile

import numpy as np

from .evaluate import eligible_users
from .extractor import RuleExtractor
from .memory import MemoryStore
from .ranker import Ranker
from .recommender import Artifacts, ConvRec
from .simulate import pivot_pair, top_keys


def _show(title, resp, art, n=5, mem=None):
    print(f"\n--- {title}")
    if resp.prefs:
        print("  extracted:", "; ".join(f"{'+' if p.polarity > 0 else '-'}{p.attr}:{p.value}({p.scope},{p.conf:.2f})"
                                          for p in resp.prefs if p.attr != "keyword") or "(none)")
    for line in resp.explanation:
        print("  memory:", line)
    for i, r in enumerate(resp.recs[:n], 1):
        print(f"  {i}. {r['title'][:55]} - {r['author']}  [{', '.join(r['why'])}]")
    if resp.question:
        print("  BOT asks:", resp.question.text)
    if mem is not None:
        top = sorted(mem.L.items(), key=lambda kv: -abs(kv[1]["w"]))[:6]
        print("  long-term memory:", ", ".join(f"{k.split('::')[1]}={e['w']:+.2f}" for k, e in top))


def run_demo(art: Artifacts, ranker=None, user=None, extractor=None, scripted=None):
    cfg = art.cfg
    if user is None:
        for u in eligible_users(art, 200):
            it, rt = art.user_hist[u]
            hi, hr = art.user_hold[u]
            if pivot_pair(art, it, rt, hi, hr):
                user = u
                break
    items, ratings = art.user_hist[user]
    hi, hr = art.user_hold[user]
    A, B, _ = pivot_pair(art, items, ratings, hi, hr)
    print(f"User {user[:8]}... has read {len(items)} books; dominant liked tag A='{A}', later-liked tag B='{B}'")
    with tempfile.TemporaryDirectory() as td:
        rec = ConvRec(art, extractor or RuleExtractor(art.lex), ranker, store=MemoryStore(td, cfg, art.sim_fn))
        script = scripted or [
            ("SESSION 1 - ordinary request", f"I'd like something about {A}."),
            ("SESSION 2 - contradicts long-term taste", f"I'm not in the mood for {A} today, I want something {B} this time."),
            ("SESSION 2, user answers the scope question", "just for now"),
            ("SESSION 3 - next day, no statement", "Recommend me something good."),
            ("SESSION 4 - same pivot again (2nd distinct session)", f"Not {A} for me, I want {B} instead."),
            ("SESSION 5 - no statement: has the change become lasting?", "Recommend me something good."),
        ]
        sess = None
        for label, text in script:
            if label.startswith("SESSION") and "answers" not in label:
                if sess is not None:
                    rec.end_session(sess)
                sess = rec.start_session(user)
            print(f"\n======== {label}\nUSER: {text}")
            resp = rec.respond(sess, text, k=5)
            _show(label, resp, art, mem=sess.memory)
        rec.end_session(sess)
