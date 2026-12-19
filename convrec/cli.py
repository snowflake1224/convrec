from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import Config


def _cfg(a) -> Config:
    p = Path(a.work_dir) / "config.json"
    cfg = Config.load(p) if p.exists() and a.cmd != "build" else Config()
    cfg.raw_dir, cfg.work_dir = a.raw_dir or cfg.raw_dir, a.work_dir
    if getattr(a, "genres", None):
        cfg.genres = tuple(a.genres.split(","))
    for f in ("min_work_interactions", "tau", "theta"):
        v = getattr(a, f, None)
        if v is not None:
            setattr(cfg, f, v)
    return cfg


def _extractor(a, art):
    from .extractor import build_extractor
    return build_extractor(a.extractor, art.lex)


def main(argv=None):
    ap = argparse.ArgumentParser("convrec", description="Conversational book recommender with dual memory")
    ap.add_argument("cmd", choices=["build", "train", "demo", "chat", "eval", "extract"])
    ap.add_argument("text", nargs="?", help="utterance for `extract`")
    ap.add_argument("--raw-dir", default=None, help="folder with the Goodreads files (build only)")
    ap.add_argument("--work-dir", default="data/work")
    ap.add_argument("--genres", default=None, help="comma list of byGenre subsets, e.g. poetry,children")
    ap.add_argument("--min-work-interactions", type=int, default=None, dest="min_work_interactions")
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--theta", type=float, default=None)
    ap.add_argument("--extractor", default="auto", choices=["rule", "llm", "auto"], help="auto = LLM if CONVREC_LLM_API_KEY is set, else rules")
    ap.add_argument("--user", default=None)
    ap.add_argument("--n-users", type=int, default=300)
    ap.add_argument("--n-train", type=int, default=3000)
    ap.add_argument("--liked", default=None, help="chat: comma-separated titles you already like")
    a = ap.parse_intermixed_args(argv)
    cfg = _cfg(a)

    from .recommender import Artifacts, ConvRec
    from .ranker import Ranker
    if a.cmd == "build":
        Artifacts.build(cfg)
        return
    art = Artifacts.load(cfg)
    ranker = Ranker.load(cfg.path("ranker"))
    if a.cmd == "train":
        from .train import train_ranker
        train_ranker(art, n_train=a.n_train)
    elif a.cmd == "extract":
        ex = _extractor(a, art)
        it = ex.parse(a.text or "")
        print(f"extractor={ex.name} source={it.source} scope={it.scope} contradiction_cue={it.contradiction_cue}")
        for p in it.prefs:
            print(" ", p)
        if it.comparative:
            print("  comparative:", it.comparative)
        if getattr(ex, "last_error", None):
            print("  (LLM failed, rules used):", ex.last_error)
    elif a.cmd == "demo":
        from .demo import run_demo
        run_demo(art, ranker, a.user, _extractor(a, art))
    elif a.cmd == "eval":
        from .evaluate import run_all, format_report
        res = run_all(art, ranker, a.n_users)
        Path(cfg.path("results.json")).write_text(json.dumps(res, indent=1))
        Path(cfg.path("results.md")).write_text(format_report(res))
        print(format_report(res))
    elif a.cmd == "chat":
        from .chat import chat_loop
        from .memory import MemoryStore
        rec = ConvRec(art, _extractor(a, art), ranker, store=MemoryStore(cfg.path("memory"), cfg, art.sim_fn))
        user = a.user or "me"
        sess = rec.start_session(user, liked_titles=a.liked.split(",") if a.liked else None)
        print(f"convrec chat as '{user}' (session {sess.memory.n_sessions}, extractor={rec.extractor.name}). "
              "Empty line or 'quit' to leave.")
        if sess.memory.L:
            print("I remember:", ", ".join(f"{k.split('::')[1]}" for k, e in sess.memory.L.items() if e["w"] > 0.3))
        try:
            chat_loop(rec, sess)
        finally:
            rec.end_session(sess)
        print("memory saved to", cfg.path("memory"))


if __name__ == "__main__":
    main()
