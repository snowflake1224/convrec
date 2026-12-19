from __future__ import annotations

import numpy as np
import scipy.sparse as sp


class ALSModel:
    """Implicit-feedback ALS over works. NOTE: `implicit.fit` expects a (users x items) matrix; the
    original notebook passed (items x users), which swapped the factor matrices."""

    def __init__(self, item_factors: np.ndarray, user_factors: np.ndarray | None = None):
        self.item_factors = item_factors.astype(np.float32)
        n = np.linalg.norm(self.item_factors, axis=1, keepdims=True)
        self.item_unit = self.item_factors / np.clip(n, 1e-8, None)
        self.user_factors = user_factors

    @classmethod
    def fit(cls, user_idx, item_idx, rating, n_users, n_items, factors=64, iters=20, reg=0.05, seed=42):
        from implicit.als import AlternatingLeastSquares
        conf = 1.0 + 10.0 * np.clip(rating, 0, 5) / 5.0
        ui = sp.csr_matrix((conf.astype(np.float32), (user_idx, item_idx)), shape=(n_users, n_items))
        m = AlternatingLeastSquares(factors=factors, regularization=reg, iterations=iters, use_gpu=False,
                                    random_state=seed)
        m.fit(ui, show_progress=False)
        assert np.asarray(m.item_factors).shape[0] == n_items, "ALS item factors have wrong orientation"
        return cls(np.asarray(m.item_factors), np.asarray(m.user_factors))

    def profile_vec(self, item_ids, weights=None):
        item_ids = np.asarray(item_ids, dtype=int)
        if len(item_ids) == 0:
            return None
        w = np.ones(len(item_ids)) if weights is None else np.asarray(weights, dtype=float)
        v = (self.item_unit[item_ids] * w[:, None]).sum(0)
        n = np.linalg.norm(v)
        return None if n < 1e-8 else (v / n).astype(np.float32)

    def scores(self, pvec):
        return np.zeros(len(self.item_unit), dtype=np.float32) if pvec is None else self.item_unit @ pvec
