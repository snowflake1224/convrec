import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from convrec import data as D
from convrec.cf import ALSModel
from convrec.config import Config
from convrec.encoder import Encoder
from convrec.recommender import Artifacts

TAGS = ["fantasy", "romance", "mystery", "history", "philosophy", "humor"]


def make_tiny(tmp_path):
    """40 synthetic works (10 authors x 4), 60 users; no network, no model download (hashing encoder)."""
    rng = np.random.RandomState(0)
    rows = []
    for a in range(10):
        main = TAGS[a % len(TAGS)]
        for b in range(4):
            wid = str(a * 4 + b)
            rows.append(dict(
                work_id=wid, book_id=wid, title=f"{main.title()} Tale {a}-{b}", description=f"A story about {main} and life {a}.",
                average_rating=3.5 + rng.rand(), ratings_count=100 + 10 * a, num_pages=200.0, publication_year=1990.0 + a,
                author_id=f"a{a}", series_id=f"s{a}" if b < 2 else "", tags=[main, TAGS[(a + 1) % len(TAGS)]],
                author=f"Author Number{a}", series=f"Saga {a} Series" if b < 2 else "", genre="fiction"))
    cat = pd.DataFrame(rows)
    cat = D.add_search_text(cat, TAGS)
    inter = []
    for u in range(60):
        favs = [(u % 10 * 4 + j) for j in range(4)] + [((u + 1) % 10) * 4 + j for j in range(2)] + list(rng.choice(40, 4, replace=False))
        for t, w in enumerate(dict.fromkeys(favs)):
            inter.append(dict(user_id=f"u{u}", work_id=str(w), rating=int(rng.choice([4, 5])), is_read=True,
                              ts=pd.Timestamp("2020-01-01", tz="UTC") + pd.Timedelta(days=t)))
    inter = pd.DataFrame(inter)
    cfg = Config(work_dir=str(tmp_path / "work"), min_work_interactions=1, min_user_interactions=3, tau_percentile=None, tau=0.35)
    hist, hold = D.split_history_holdout(inter, 0.2)
    art = Artifacts(cfg)
    art.encoder = Encoder("hashing")
    emb = art.encoder.encode(cat["doc_text"].tolist())
    art._init_from(cat, emb, TAGS, hist, hold, None, None)
    u_codes, u_idx = np.unique(hist.user_id.values, return_inverse=True)
    art.als = ALSModel.fit(u_idx, hist.work_id.map(art.wid2i).values, hist.rating.values, len(u_codes), art.n, factors=8, iters=5)
    return art


@pytest.fixture()
def art(tmp_path):
    return make_tiny(tmp_path)


@pytest.fixture()
def cfg(tmp_path):
    return Config(work_dir=str(tmp_path / "w"), tau_percentile=None, tau=0.35)
