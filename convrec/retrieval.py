from __future__ import annotations

import joblib
import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer


def _minmax(v: np.ndarray) -> np.ndarray:
    if len(v) == 0:
        return v
    lo, hi = float(v.min()), float(v.max())
    return (v - lo) / max(hi - lo, 1e-8)


class HybridRetriever:
    """Dense (hnswlib, inner product on normalised vectors) + lexical (TF-IDF) retrieval.
    hybrid = alpha * minmax(sem) + (1-alpha) * minmax(tfidf), as in the manuscript (alpha=0.6)."""

    def __init__(self, emb: np.ndarray, search_texts: list[str], cfg, index=None, tfidf=None, tfidf_mat=None):
        import hnswlib
        self.cfg, self.emb, self.n = cfg, emb.astype(np.float32), len(emb)
        if index is None:
            index = hnswlib.Index(space="ip", dim=emb.shape[1])
            index.init_index(max_elements=self.n, ef_construction=cfg.hnsw_ef_construction, M=cfg.hnsw_m)
            index.add_items(self.emb, np.arange(self.n))
        index.set_ef(cfg.hnsw_ef)
        self.index = index
        if tfidf is None:
            tfidf = TfidfVectorizer(strip_accents="unicode", sublinear_tf=True, min_df=2, max_df=0.9,
                                    max_features=cfg.tfidf_max_features, token_pattern=r"(?u)\b\w[\w-]+\b")
            tfidf_mat = tfidf.fit_transform(search_texts)
        self.tfidf, self.tfidf_mat = tfidf, tfidf_mat.tocsr()

    # --- persistence -------------------------------------------------
    def save(self, d):
        d.mkdir(parents=True, exist_ok=True)
        self.index.save_index(str(d / "hnsw.bin"))
        joblib.dump(self.tfidf, d / "tfidf.joblib")
        sp.save_npz(d / "tfidf_mat.npz", self.tfidf_mat)

    @classmethod
    def load(cls, d, emb, cfg):
        import hnswlib
        idx = hnswlib.Index(space="ip", dim=emb.shape[1])
        idx.load_index(str(d / "hnsw.bin"), max_elements=len(emb))
        return cls(emb, None, cfg, index=idx, tfidf=joblib.load(d / "tfidf.joblib"),
                   tfidf_mat=sp.load_npz(d / "tfidf_mat.npz"))

    # --- search ------------------------------------------------------
    def dense(self, qvec: np.ndarray, k: int):
        k = min(k, self.n)
        lab, dist = self.index.knn_query(qvec.astype(np.float32).reshape(1, -1), k=k)
        return lab[0], 1.0 - dist[0]

    def lexical(self, text: str, k: int):
        q = self.tfidf.transform([text])
        s = (q @ self.tfidf_mat.T).toarray().ravel()
        if not s.any():
            return np.array([], dtype=int), np.array([], dtype=np.float32)
        k = min(k, int((s > 0).sum()))
        top = np.argpartition(-s, k - 1)[:k]
        top = top[np.argsort(-s[top])]
        return top, s[top]

    def hybrid(self, text: str, qvec: np.ndarray, k: int = 200):
        """Return dict idx -> (hybrid, sem, lex) with scores min-max normalised within the result sets."""
        li, ls = self.dense(qvec, k)
        ti, ts = self.lexical(text, k) if text.strip() else (np.array([], int), np.array([]))
        sd = dict(zip(li.tolist(), _minmax(ls).tolist()))
        ld = dict(zip(ti.tolist(), _minmax(ts).tolist())) if len(ti) else {}
        a = self.cfg.alpha_sem
        return {i: (a * sd.get(i, 0.0) + (1 - a) * ld.get(i, 0.0), sd.get(i, 0.0), ld.get(i, 0.0))
                for i in set(sd) | set(ld)}
