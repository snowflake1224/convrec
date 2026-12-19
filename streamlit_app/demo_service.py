"""Load poetry-subset artifacts and drive a scripted / free-form demo session.

No download, rebuild or retrain. All ranking goes through ConvRec.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from convrec.config import Config
from convrec.extractor import RuleExtractor
from convrec.memory import MemoryStore
from convrec.ranker import FEATURES, Ranker
from convrec.recommender import Artifacts, ConvRec, Response, Session

from . import diagnostics as D
from . import snapshots as S

# Fixed poetry-subset reader with a verified classics ↔ beat pivot (RuleExtractor understands these lines).
PIVOT_USER_ID = "97431b446628d3aa062264d4b4b2b84e"
DEMO_USER_ID = "streamlit-demo"

# Locked Loom scenario — verified against RuleExtractor + DualMemory on this catalog.
SCENARIO = (
    {
        "session": 1,
        "label": "Session 1 — classics preference",
        "utterance": "I'd like something about classics.",
        "expects_contradiction": False,
    },
    {
        "session": 2,
        "label": "Session 2 — contradiction",
        "utterance": "I'm not in the mood for classics today, I want something beat this time.",
        "expects_contradiction": True,
    },
    {
        "session": 3,
        "label": "Session 3 — long-term influence",
        "utterance": "Recommend me something good.",
        "expects_contradiction": False,
    },
)

REQUIRED_FILES = (
    "config.json",
    "catalog.pkl",
    "emb.npy",
    "tag_vocab.json",
    "hist.parquet",
    "hold.parquet",
    "als_item_factors.npy",
    "index/hnsw.bin",
    "index/tfidf.joblib",
    "index/tfidf_mat.npz",
    "ranker/ranker.txt",
    "ranker/ranker_meta.json",
)


class ArtifactError(FileNotFoundError):
    """Raised when ARTIFACTS_DIR is missing required loadable files."""


def default_artifacts_dir() -> Path:
    env = os.environ.get("CONVREC_ARTIFACTS_DIR") or os.environ.get("ARTIFACTS_DIR")
    if env:
        return Path(env).expanduser().resolve()
    here = Path(__file__).resolve().parent.parent
    return (here / "artifacts" / "poetry").resolve()


def validate_artifacts_dir(path) -> Path:
    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        raise ArtifactError(
            f"Artifacts directory not found: {root}\n"
            "Set CONVREC_ARTIFACTS_DIR (or ARTIFACTS_DIR) to a poetry-subset build that already contains "
            "embeddings, HNSW/TF-IDF, ALS and the LightGBM ranker. This app never downloads or retrains."
        )
    missing = [rel for rel in REQUIRED_FILES if not (root / rel).exists()]
    if missing:
        raise ArtifactError(
            f"Artifacts directory {root} is incomplete. Missing:\n  - "
            + "\n  - ".join(missing)
            + "\nProduce them once with `python -m convrec build` + `train`, then point CONVREC_ARTIFACTS_DIR at the work dir."
        )
    return root


def load_config(artifacts_dir) -> Config:
    root = validate_artifacts_dir(artifacts_dir)
    cfg = Config.load(root / "config.json")
    cfg.work_dir = str(root)
    return cfg


@dataclass
class DemoState:
    """Mutable demo state kept in Streamlit session_state (or tests)."""
    artifacts_dir: str = ""
    scenario_step: int = -1          # last completed SCENARIO index
    turns: list = field(default_factory=list)
    chat_log: list = field(default_factory=list)
    last_turn_id: int = 0
    applied_turn_ids: set = field(default_factory=set)
    session1_recs: list = field(default_factory=list)
    session1_memory: dict = field(default_factory=dict)
    contradiction_turn_id: Optional[int] = None
    ready: bool = False
    error: str = ""


class DemoService:
    """Owns Artifacts / ConvRec / Session. One instance per process (cache_resource)."""

    def __init__(self, artifacts_dir=None, demo_user: str = DEMO_USER_ID, pivot_user: str = PIVOT_USER_ID,
                 adaptive_questions: bool = False, k: int = 5):
        self.root = validate_artifacts_dir(artifacts_dir or default_artifacts_dir())
        self.cfg = load_config(self.root)
        self.art = Artifacts.load(self.cfg)
        self.ranker = Ranker.load(self.cfg.path("ranker"))
        self.extractor = RuleExtractor(self.art.lex)
        self.store = MemoryStore(self.cfg.path("memory"), self.cfg, self.art.sim_fn)
        self.rec = ConvRec(self.art, self.extractor, self.ranker, store=self.store,
                           adaptive_questions=adaptive_questions)
        self.demo_user = demo_user
        self.pivot_user = pivot_user
        self.k = k
        if pivot_user not in self.art.user_hist:
            raise ArtifactError(
                f"Pivot user {pivot_user} is not in hist.parquet. "
                "Re-export artifacts from the poetry subset used for the verified Loom scenario."
            )
        self.sess: Optional[Session] = None

    def _history(self):
        return self.art.user_hist[self.pivot_user]

    def memory_path(self) -> Path:
        return self.store._p(self.demo_user)

    def catalog_stats(self) -> dict:
        return {
            "works": self.art.n,
            "users": len(self.art.user_hist),
            "tau_eff": round(float(self.cfg.tau_eff), 3),
            "genres": list(self.cfg.genres),
            "artifacts_dir": str(self.root),
            "ranker_best_iteration": (self.ranker.meta or {}).get("best_iteration"),
            "feature_names": list(FEATURES),
            "demo_user": self.demo_user,
            "pivot_user": self.pivot_user,
        }

    # ------------------------------------------------------------------ session lifecycle
    def start_session(self) -> Session:
        if self.sess is not None:
            self.rec.end_session(self.sess)
            self.sess = None
        self.sess = self.rec.start_session(
            self.demo_user,
            history=self._history(),
        )
        return self.sess

    def ensure_session(self) -> Session:
        if self.sess is None:
            self.start_session()
        return self.sess

    def end_session(self):
        if self.sess is not None:
            self.rec.end_session(self.sess)
            self.sess = None

    def new_session(self) -> Session:
        """Persist current session, then open the next (applies γ decay on M^L)."""
        return self.start_session()

    def reset_demo(self) -> Session:
        """Clear only the demo user's memory file and open a fresh Session 1."""
        self.sess = None
        p = self.memory_path()
        if p.exists():
            p.unlink()
        return self.start_session()

    def save(self):
        """Persist M^L / profile without closing the in-memory Session (Streamlit-safe)."""
        if self.sess is not None:
            self.rec.end_session(self.sess)

    # ------------------------------------------------------------------ turns
    def _enrich_recs(self, recs: list[dict]) -> list[dict]:
        return [D.book_card(self.art, r) for r in recs]

    def respond(self, utterance: str, session_label: str = "", turn_id: Optional[int] = None,
                applied: Optional[set] = None) -> S.TurnSnapshot:
        """One user turn. Duplicate `turn_id` values in `applied` are ignored (Streamlit rerun safety)."""
        if turn_id is not None and applied is not None and turn_id in applied:
            return S.TurnSnapshot(session_label=session_label or "skipped", utterance=utterance,
                                  note="skipped_duplicate_turn")
        sess = self.ensure_session()
        mem_before = S.snapshot_memory(sess.memory)
        prefs, events = self.rec.observe(sess, utterance)
        idx, scores, c, F, ctx = self.rec.rank(sess, k=self.k)
        question = self.rec._maybe_question(sess, events, c, F)
        recs = [
            dict(work_id=self.art.cat.work_id.iat[i], title=self.art.cat.title.iat[i],
                 author=self.art.cat.author.iat[i], score=float(s),
                 why=self.rec._why(i, ctx["eff"]), idx=int(i))
            for i, s in zip(idx, scores)
        ]
        recs = self._enrich_recs(recs)
        resp = Response(recs, prefs, events, question, sess.memory.explain(),
                        ctx.get("text", ""), sess.note, sess.intent)
        mem_after = S.snapshot_memory(sess.memory)
        snap = S.TurnSnapshot(
            session_label=session_label or f"session {sess.memory.n_sessions}",
            utterance=utterance,
            prefs=[p.to_dict() for p in prefs],
            events=[e.to_dict() for e in events],
            memory_before=mem_before,
            memory_after=mem_after,
            recs=S.snapshot_recs(recs),
            question=D.question_text(question),
            note=resp.note or "",
            query_text=resp.query_text or "",
            candidate_count=int(len(c)),
            contradiction=D.has_contradiction(events),
        )
        self.save()
        if turn_id is not None and applied is not None:
            applied.add(turn_id)
        return snap

    def run_scenario_step(self, step_index: int, previous_session: Optional[int] = None,
                          turn_id: Optional[int] = None, applied: Optional[set] = None) -> S.TurnSnapshot:
        if not (0 <= step_index < len(SCENARIO)):
            raise IndexError(f"scenario step {step_index} out of range")
        step = SCENARIO[step_index]
        if self.sess is None:
            self.start_session()
        elif previous_session is not None and step["session"] != previous_session:
            self.new_session()
        elif step_index > 0 and SCENARIO[step_index - 1]["session"] != step["session"]:
            self.new_session()
        return self.respond(step["utterance"], session_label=step["label"],
                            turn_id=turn_id, applied=applied)
