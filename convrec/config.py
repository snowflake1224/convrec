from __future__ import annotations
from dataclasses import dataclass, field, asdict
from pathlib import Path
import json


@dataclass
class Config:
    """All tunables. Defaults mirror the manuscript's stated values where they exist."""
    raw_dir: str = "data/raw"            # Goodreads files go here
    work_dir: str = "data/work"          # everything convrec builds is written here
    genres: tuple = ("poetry",)          # byGenre subsets to load (books + interactions)
    min_work_interactions: int = 20      # catalog pruning: works with fewer interactions are dropped
    min_user_interactions: int = 10
    embed_model: str = "BAAI/bge-small-en-v1.5"
    embed_max_len: int = 128
    # hybrid retrieval
    alpha_sem: float = 0.6
    hnsw_m: int = 32
    hnsw_ef_construction: int = 200
    hnsw_ef: int = 128
    tfidf_max_features: int = 100_000
    # memory
    gamma: float = 0.95                  # long-term decay, applied once per session boundary
    window: int = 12                     # session buffer length in turns
    tau: float = 0.35                    # contradiction / novelty similarity threshold (manuscript value)
    tau_percentile: float | None = 5.0   # if set, tau is re-derived as this percentile of random tag-pair cosines
    tau_calibrated: float | None = None  # filled in by `build`; BGE cosines between short tags are ~0.45-0.65
    related_sim: float = 0.80            # values this similar are "the same thing" for polarity conflicts
    session_override: float = 0.25       # factor applied to long-term positives an in-session pivot contradicts
    cue_tau_margin: float = 0.10         # extra pivot slack when the extractor reports an explicit contradiction cue
    promote_sessions: int = 2            # distinct sessions of the same contradiction before L is revised
    # question policy
    theta: float = 0.70
    max_questions: int = 3
    # comparative requests (Rocchio shift)
    rocchio_beta: float = 2.0            # weight of the attribute direction relative to the unit anchor
    rocchio_profile_weight: float = 1.0  # how strongly the shifted vector also steers the profile (sem_profile) feature
    numeric_margin: float = 0.15         # 'shorter/longer/newer/older' must differ from the anchor by this fraction
    # ranking
    n_candidates: int = 300
    ltr_rounds: int = 400
    ltr_early_stop: int = 40
    holdout_frac: float = 0.2
    positive_rating: int = 4
    seed: int = 42

    @property
    def tau_eff(self) -> float:
        return self.tau_calibrated if (self.tau_percentile is not None and self.tau_calibrated is not None) else self.tau

    def path(self, *parts) -> Path:
        p = Path(self.work_dir).joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def save(self, path=None):
        Path(path or self.path("config.json")).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        d["genres"] = tuple(d.get("genres", ()))
        return cls(**d)
