from __future__ import annotations

import json
from pathlib import Path

import numpy as np

FEATURES = [
    "hybrid", "sem_text", "lex_text",        # query-text retrieval (manuscript: 0.6 dense + 0.4 TF-IDF)
    "sem_profile", "cf_sim",                 # profile embedding cosine, ALS item-item cosine to liked items
    "pos_match", "neg_match",                # effective memory (L+S with contradiction routing)
    "ltm_match", "stm_match",                # long-term only / session only
    "author_hist", "series_hist",            # how much the user already read this author / series
    "rating", "log_rc", "log_pages", "year_norm", "log_pop",
]


def heuristic_score(F: np.ndarray) -> np.ndarray:
    """Untrained linear blend over the same features; the 'memory without LTR' baseline."""
    c = {n: i for i, n in enumerate(FEATURES)}
    return (1.0 * F[:, c["hybrid"]] + 1.5 * F[:, c["sem_profile"]] + 1.0 * F[:, c["cf_sim"]]
            + 0.35 * F[:, c["pos_match"]] - 0.8 * F[:, c["neg_match"]] + 0.05 * F[:, c["rating"]]
            + 0.1 * F[:, c["log_pop"]])


class Ranker:
    def __init__(self, booster=None, meta=None):
        self.booster, self.meta = booster, meta or {}

    @classmethod
    def train(cls, X, y, groups, Xv, yv, gv, cfg):
        import lightgbm as lgb
        params = dict(objective="lambdarank", metric="ndcg", ndcg_eval_at=[10], label_gain=[0, 1, 3],
                      learning_rate=0.05, num_leaves=31, min_data_in_leaf=50, feature_fraction=0.8,
                      bagging_fraction=0.8, bagging_freq=1, lambda_l2=0.2, max_position=20, verbose=-1,
                      seed=cfg.seed, num_threads=4)
        dtr = lgb.Dataset(X, label=y, group=groups, feature_name=FEATURES)
        dva = lgb.Dataset(Xv, label=yv, group=gv, feature_name=FEATURES, reference=dtr)
        b = lgb.train(params, dtr, num_boost_round=cfg.ltr_rounds, valid_sets=[dva], valid_names=["val"],
                      callbacks=[lgb.early_stopping(cfg.ltr_early_stop, verbose=False)])
        imp = dict(zip(FEATURES, [float(v) for v in b.feature_importance("gain")]))
        return cls(b, dict(best_iteration=int(b.best_iteration), importance=imp,
                           val_ndcg10=float(b.best_score["val"]["ndcg@10"])))

    def predict(self, F):
        return self.booster.predict(F)

    def save(self, d: Path):
        d.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(d / "ranker.txt"))
        (d / "ranker_meta.json").write_text(json.dumps(self.meta, indent=1))

    @classmethod
    def load(cls, d: Path):
        import lightgbm as lgb
        p = d / "ranker.txt"
        if not p.exists():
            return None
        return cls(lgb.Booster(model_file=str(p)), json.loads((d / "ranker_meta.json").read_text()))
