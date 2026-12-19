from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import data as D
from .cf import ALSModel
from .comparative import Comparative, attribute_vector, numeric_spec, rocchio_query
from .config import Config
from .encoder import Encoder
from .extractor import Intent, Lexicon, Preference, PreferenceExtractor, RuleExtractor, build_extractor, _toks
from .memory import DualMemory, MemoryStore, W_CAP
from .policy import Question, best_attribute_question
from .ranker import FEATURES, Ranker, heuristic_score
from .retrieval import HybridRetriever, _minmax


def _series_key(s: str) -> str:
    return re.sub(r"\s+series$", "", (s or "").strip(), flags=re.I).lower()


def item_keys_of(row) -> list[str]:
    ks = [f"tag::{t}" for t in row.tags]
    if row.genre:
        ks.append(f"genre::{row.genre}")
    if row.author:
        ks.append(f"author::{row.author.lower()}")
    if row.series:
        ks.append(f"series::{_series_key(row.series)}")
    return ks


class Artifacts:
    """Everything built from raw data: catalog, embeddings, indexes, ALS, history/holdout split, lexicon."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.encoder: Optional[Encoder] = None
        self._vemb: dict[str, np.ndarray] = {}

    # ----------------------------------------------------------------- build / load
    @classmethod
    def build(cls, cfg: Config, verbose=True) -> "Artifacts":
        t0 = time.time()
        cat, b2w = D.build_catalog(cfg, verbose)
        inter = D.load_interactions(cfg, b2w, verbose)
        cat, inter = D.prune(cat, inter, cfg)
        vocab = D.build_tag_vocab(cat)
        cat = D.add_search_text(cat, vocab)
        if verbose:
            print(f"[build] pruned: {len(cat):,} works, {len(inter):,} interactions, {inter.user_id.nunique():,} users, "
                  f"{len(vocab)} tags")
        hist, hold = D.split_history_holdout(inter, cfg.holdout_frac)
        a = cls(cfg)
        a.encoder = Encoder(cfg.embed_model, cfg.embed_max_len)
        t1 = time.time()
        emb = a.encoder.encode(cat["doc_text"].tolist(), batch_size=64)
        if verbose:
            print(f"[build] encoded {len(cat):,} works with {a.encoder.kind} in {time.time()-t1:.0f}s")
        cat.to_pickle(cfg.path("catalog.pkl"))
        hist.to_parquet(cfg.path("hist.parquet"))
        hold.to_parquet(cfg.path("hold.parquet"))
        np.save(cfg.path("emb.npy"), emb)
        json.dump(vocab, open(cfg.path("tag_vocab.json"), "w"))
        a._init_from(cat, emb, vocab, hist, hold, retriever=None, als=None)
        a.retriever.save(cfg.path("index"))
        # ALS on the *history* part only so held-out items never leak into item factors.
        t1 = time.time()
        u_codes, u_idx = np.unique(hist.user_id.values, return_inverse=True)
        i_idx = hist.work_id.map(a.wid2i).values
        a.als = ALSModel.fit(u_idx, i_idx, hist.rating.values, len(u_codes), len(cat), iters=20, seed=cfg.seed)
        np.save(cfg.path("als_item_factors.npy"), a.als.item_factors)
        if verbose:
            print(f"[build] ALS fit in {time.time()-t1:.0f}s; total build {time.time()-t0:.0f}s")
        a.calibrate_tau()
        cfg.save()
        return a

    @classmethod
    def load(cls, cfg: Config) -> "Artifacts":
        cat = pd.read_pickle(cfg.path("catalog.pkl"))
        emb = np.load(cfg.path("emb.npy"))
        vocab = json.load(open(cfg.path("tag_vocab.json")))
        hist = pd.read_parquet(cfg.path("hist.parquet"))
        hold = pd.read_parquet(cfg.path("hold.parquet"))
        a = cls(cfg)
        a.encoder = None
        a._init_from(cat, emb, vocab, hist, hold,
                     retriever=HybridRetriever.load(cfg.path("index"), emb, cfg),
                     als=ALSModel(np.load(cfg.path("als_item_factors.npy"))))
        return a

    def _init_from(self, cat, emb, vocab, hist, hold, retriever, als):
        cfg = self.cfg
        self.cat, self.emb, self.vocab, self.hist, self.hold = cat, emb, vocab, hist, hold
        self.n = len(cat)
        self.wid2i = {w: i for i, w in enumerate(cat.work_id)}
        self.retriever = retriever or HybridRetriever(emb, cat["search_text"].tolist(), cfg)
        self.als = als
        self.lex = Lexicon.from_catalog(cat, vocab)
        keys = [item_keys_of(r) for r in cat.itertuples(index=False)]
        self.item_keys = keys
        self.key2col: dict[str, int] = {}
        rows, cols = [], []
        for i, ks in enumerate(keys):
            for k in ks:
                rows.append(i)
                cols.append(self.key2col.setdefault(k, len(self.key2col)))
        self.col_key = [None] * len(self.key2col)
        for k, c in self.key2col.items():
            self.col_key[c] = k
        self.K = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(self.n, len(self.key2col)))
        self.author_code = pd.factorize(cat["author_id"])[0]
        self.series_code = np.where(cat["series_id"].values == "", -1, pd.factorize(cat["series_id"])[0])
        pop = np.bincount(hist.work_id.map(self.wid2i).values, minlength=self.n).astype(np.float32)
        self.pop = pop
        self.log_pop = np.log1p(pop)
        yr = cat["publication_year"].fillna(1990).values
        self.numeric = np.stack([
            cat["average_rating"].fillna(3.5).values, np.log1p(cat["ratings_count"].values),
            np.log1p(cat["num_pages"].fillna(150).values), np.clip((yr - 1990) / 35.0, -3, 3), self.log_pop,
        ], axis=1).astype(np.float32)
        self.user_hist = {}
        hi = hist.work_id.map(self.wid2i).values
        for u, idx in hist.groupby("user_id").indices.items():
            self.user_hist[u] = (hi[idx], hist.rating.values[idx])
        hold_i = hold.work_id.map(self.wid2i).values
        self.user_hold = {}
        for u, idx in hold.groupby("user_id").indices.items():
            self.user_hold[u] = (hold_i[idx], hold.rating.values[idx])

    # ----------------------------------------------------------------- helpers
    def calibrate_tau(self, n_pairs=400):
        """Cosines between short tag strings under BGE-small sit around 0.45-0.65, so an absolute tau=0.35 never
        fires. We record the empirical distribution and use a low percentile as the operating threshold."""
        rng = np.random.RandomState(self.cfg.seed)
        tags = self.lex.names["tag"]
        sims = []
        for _ in range(n_pairs):
            a, b = rng.choice(tags, 2, replace=False)
            sims.append(self.sim_fn("tag", a, b))
        self.cfg.tau_calibrated = float(np.percentile(sims, self.cfg.tau_percentile or 5.0))
        self.tag_pair_cos = dict(mean=float(np.mean(sims)), p5=float(np.percentile(sims, 5)), p50=float(np.median(sims)),
                                 p95=float(np.percentile(sims, 95)))
        return self.cfg.tau_calibrated

    def get_encoder(self) -> Encoder:
        if self.encoder is None:
            self.encoder = Encoder(self.cfg.embed_model, self.cfg.embed_max_len)
        return self.encoder

    def value_emb(self, attr: str, value: str) -> np.ndarray:
        k = f"{attr}::{value}"
        if k not in self._vemb:
            txt = f"books by {value}" if attr == "author" else value
            self._vemb[k] = self.get_encoder().encode(txt, query=False)[0]
        return self._vemb[k]

    def sim_fn(self, attr, a, b) -> float:
        return float(self.value_emb(attr, a) @ self.value_emb(attr, b))

    def seed_weights(self, items: np.ndarray, ratings: np.ndarray, top_pos=12, top_neg=4) -> dict:
        """Long-term memory seed from a reading history. For every attribute value we compare how often it occurs among
        liked books (rating >= 4) with how often it occurs among disliked ones (rating 1-2) and keep the net."""
        pos = items[ratings >= self.cfg.positive_rating]
        neg = items[(ratings > 0) & (ratings <= 2)]
        if len(pos) == 0:
            return {}
        cp = np.asarray(self.K[pos].sum(0)).ravel()
        cn = np.asarray(self.K[neg].sum(0)).ravel() if len(neg) else np.zeros_like(cp)
        score = cp / len(pos) - (cn / len(neg) if len(neg) else 0.0)
        mx = max(float(np.abs(score).max()), 1e-9)
        out: dict[tuple, float] = {}
        for sign, top, cnt in ((1, top_pos, cp), (-1, top_neg, cn)):
            order = np.argsort(-sign * score)
            picked = 0
            for c in order:
                if picked >= top or sign * score[c] <= 0.02 or cnt[c] < 2:
                    break
                attr, value = self.col_key[c].split("::", 1)
                if attr == "genre":
                    continue
                out[(attr, value)] = sign * min(W_CAP, 3.0 * abs(score[c]) / mx)
                picked += 1
        return out

    def find_book(self, title: str) -> Optional[int]:
        """Catalog index of a book by (approximate) title, or None."""
        from difflib import get_close_matches
        t = title.strip().lower()
        hit = self.lex.phrases.get(tuple(_toks(t)))
        if hit is None or hit[0] != "book":
            m = get_close_matches(t, self.lex.names["book"], n=1, cutoff=0.8)
            hit = self.lex.phrases.get(tuple(_toks(m[0]))) if m else None
        return self.wid2i.get(hit[2]) if hit and hit[0] == "book" else None

    def author_items(self, name: str) -> np.ndarray:
        from difflib import get_close_matches
        n = name.strip().lower()
        pool = self.lex.names["author"]
        m = n if n in pool else (get_close_matches(n, pool, n=1, cutoff=0.8) or [None])[0]
        if m is None:
            return np.zeros(0, int)
        c = self.key2col.get(f"author::{m}")
        return np.flatnonzero(self.K[:, c].toarray().ravel() > 0) if c is not None else np.zeros(0, int)

    def attr_vec(self, attribute: str) -> np.ndarray:
        k = f"__attr__::{attribute}"
        if k not in self._vemb:
            center = self.emb.mean(0)
            self._vemb[k] = attribute_vector(self.get_encoder(), attribute, center)
        return self._vemb[k]

    def keys_of(self, i: int) -> list[str]:
        return self.item_keys[i]


@dataclass
class Session:
    user_id: str
    memory: DualMemory
    hist_items: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    hist_ratings: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    extra_liked: list = field(default_factory=list)
    excluded: set = field(default_factory=set)
    shown: list = field(default_factory=list)
    asked: set = field(default_factory=set)
    pending_question: Optional[Question] = None
    n_questions: int = 0
    last_text: str = ""
    turns: int = 0
    last_recs: list = field(default_factory=list)     # catalog indices shown in the latest response, best first
    intent: Optional[Intent] = None
    shift: Optional[dict] = None                       # active comparative shift for the current turn
    note: str = ""


@dataclass
class Response:
    recs: list
    prefs: list
    events: list
    question: Optional[Question]
    explanation: list
    query_text: str = ""
    note: str = ""
    intent: Optional[Intent] = None


class ConvRec:
    def __init__(self, art: Artifacts, extractor: Optional[PreferenceExtractor] = None, ranker: Optional[Ranker] = None,
                 store: Optional[MemoryStore] = None, use_history: bool = True, adaptive_questions: bool = True,
                 memory_kwargs: Optional[dict] = None):
        self.art, self.cfg = art, art.cfg
        self.extractor = extractor or RuleExtractor(art.lex)
        self.ranker = ranker
        self.store = store
        self.use_history = use_history
        self.adaptive = adaptive_questions
        self.mem_kw = memory_kwargs or {}

    # ------------------------------------------------------------------ sessions
    def start_session(self, user_id: str, liked_titles: Optional[list[str]] = None, session_id: Optional[str] = None,
                      history: Optional[tuple] = None) -> Session:
        art = self.art
        mem = (self.store.load(user_id, **self.mem_kw) if self.store else
               DualMemory(user_id, self.cfg, art.sim_fn, **self.mem_kw))
        is_new_memory = mem.n_sessions == 0 and not mem.L
        mem.start_session(session_id)
        items, ratings = np.zeros(0, int), np.zeros(0, int)
        if history is not None:
            items, ratings = history
        elif self.use_history and user_id in art.user_hist:
            items, ratings = art.user_hist[user_id]
        elif liked_titles:
            t2i = {t.lower(): i for i, t in enumerate(art.cat["title"])}
            items = np.array([t2i[t.lower()] for t in liked_titles if t.lower() in t2i], dtype=int)
            ratings = np.full(len(items), 5)
        elif mem.profile.get("liked"):
            items = np.array([art.wid2i[w] for w in mem.profile["liked"] if w in art.wid2i], dtype=int)
            ratings = np.full(len(items), 5)
        if is_new_memory and len(items) and mem.use_ltm:
            mem.seed(art.seed_weights(items, ratings))
        sess = Session(user_id, mem, items, ratings, excluded=set(items.tolist()))
        sess.last_recs = [art.wid2i[w] for w in mem.profile.get("last_shown", []) if w in art.wid2i]
        return sess

    def end_session(self, sess: Session):
        """Persist memory. Besides M^L this stores the books the user told us they like (for users without a
        history in the dataset) and the top of the last response, so "funnier than the last one" still resolves in
        the next process."""
        art = self.art
        prof = sess.memory.profile
        if sess.user_id not in art.user_hist:
            liked = list(sess.hist_items[sess.hist_ratings >= self.cfg.positive_rating]) + list(sess.extra_liked)
            prof["liked"] = list(dict.fromkeys(art.cat.work_id.iat[i] for i in liked))[-50:]
        if sess.last_recs:
            prof["last_shown"] = [art.cat.work_id.iat[i] for i in sess.last_recs[:5]]
        if self.store:
            self.store.save(sess.memory)

    # ------------------------------------------------------------------ core
    def _profile_vec(self, sess: Session, eff: dict, hist_scale: float) -> Optional[np.ndarray]:
        art = self.art
        v = np.zeros(art.emb.shape[1], dtype=np.float32)
        used = False
        liked = sess.hist_items[sess.hist_ratings >= self.cfg.positive_rating] if len(sess.hist_items) else []
        if len(liked) and sess.memory.use_ltm:
            v += hist_scale * art.emb[liked].mean(0)
            used = True
        for i in sess.extra_liked:
            v += 1.0 * art.emb[i]
            used = True
        if sess.shift is not None:
            v += self.cfg.rocchio_profile_weight * sess.shift["q"]
            used = True
        pos = sorted(((k, w) for k, w in eff.items() if w > 0.1), key=lambda x: -x[1])[:10]
        for k, w in pos:
            attr, value = k.split("::", 1)
            if attr in ("tag", "author", "genre", "series"):
                v += 0.5 * (min(w, W_CAP) / W_CAP) * art.value_emb(attr, value)
                used = True
        for kw in sess.memory.keywords()[:4]:
            v += 0.3 * art.value_emb("tag", kw)
            used = True
        n = np.linalg.norm(v)
        return (v / n).astype(np.float32) if used and n > 1e-8 else None

    def _context(self, sess: Session) -> dict:
        art, mem = self.art, sess.memory
        eff = mem.effective()
        contradicted = any(e.kind in ("reversal", "pivot") for e in mem.events) and not mem.flat
        hist_scale = self.cfg.session_override if contradicted else 1.0
        pvec = self._profile_vec(sess, eff, hist_scale)
        pos_terms = [k.split("::", 1)[1] for k, w in sorted(eff.items(), key=lambda x: -x[1]) if w > 0.3][:8]
        text = " ".join(pos_terms + mem.keywords())
        return dict(eff=eff, pvec=pvec, text=text, hist_scale=hist_scale)

    def _wvec(self, weights: dict, positive=True) -> np.ndarray:
        v = np.zeros(self.art.K.shape[1], dtype=np.float32)
        for k, w in weights.items():
            c = self.art.key2col.get(k)
            if c is not None and ((w > 0) if positive else (w < 0)):
                v[c] = abs(w)
        return v

    def features(self, sess: Session, pool: int = 100):
        """Candidate pool + feature matrix for the current memory state."""
        art, cfg = self.art, self.cfg
        ctx = self._context(sess)
        eff = ctx["eff"]
        mem = sess.memory
        Lw = {k: e["w"] for k, e in mem.L.items()} if mem.use_ltm else {}
        Sw = mem.session_prefs() if not mem.flat else {}
        K = art.K
        pos_m = K @ self._wvec(eff, True)
        neg_m = K @ self._wvec(eff, False)
        ltm_m = K @ self._wvec(Lw, True)
        stm_m = K @ self._wvec(Sw, True)

        liked = sess.hist_items[sess.hist_ratings >= cfg.positive_rating] if len(sess.hist_items) else np.zeros(0, int)
        cf_ids = list(liked) if mem.use_ltm else []
        cf_w = [ctx["hist_scale"]] * len(cf_ids) + [1.0] * len(sess.extra_liked)
        cf_ids = cf_ids + list(sess.extra_liked)
        cf_p = art.als.profile_vec(cf_ids, cf_w) if cf_ids else None
        cf_s = art.als.scores(cf_p)

        pv = ctx["pvec"]
        sem_p = art.emb @ pv if pv is not None else np.zeros(art.n, np.float32)

        text = ctx["text"]
        qvec = art.get_encoder().encode(text, query=True)[0] if text.strip() else None
        shift = sess.shift
        if shift is not None:
            qvec = shift["q"]
            if shift.get("attribute") and shift["kind"] == "rocchio" and shift["direction"] > 0:
                text = (text + " " + shift["attribute"]).strip()

        excl = np.zeros(art.n, bool)
        if sess.excluded:
            excl[list(sess.excluded)] = True
        for k, w in eff.items():
            if w <= -0.5 and k.split("::")[0] in ("author", "series"):
                c = art.key2col.get(k)
                if c is not None:
                    excl |= (K[:, c].toarray().ravel() > 0)

        numeric_ok = self._numeric_mask(shift) if shift is not None else None
        if numeric_ok is not None and (~excl & numeric_ok).sum() >= 10:
            excl |= ~numeric_ok

        cands: set[int] = set()
        if qvec is not None:
            res = art.retriever.hybrid(text, qvec, k=400 if numeric_ok is not None else 150)
            cands |= set(i for i, _ in sorted(res.items(), key=lambda x: -x[1][0])[:150])
        for score in (sem_p if pv is not None else None, cf_s if cf_p is not None else None,
                      pos_m * (1 + art.log_pop) if pos_m.any() else None):
            if score is not None:
                sc = np.where(excl, -np.inf, score)
                cands |= set(np.argpartition(-sc, min(pool, art.n - 1))[:pool].tolist())
        if not cands:
            sc = np.where(excl, -np.inf, art.pop)
            cands = set(np.argsort(-sc)[:pool].tolist())
        c = np.array(sorted(i for i in cands if not excl[i]), dtype=int)
        if len(c) == 0:
            return c, np.zeros((0, len(FEATURES)), np.float32), ctx

        if qvec is not None:
            sem_t = art.emb[c] @ qvec
            q = art.retriever.tfidf.transform([text])
            lex_t = np.asarray((art.retriever.tfidf_mat[c] @ q.T).todense()).ravel()
            hyb = cfg.alpha_sem * _minmax(sem_t) + (1 - cfg.alpha_sem) * _minmax(lex_t)
        else:
            sem_t = lex_t = hyb = np.zeros(len(c), np.float32)

        a_cnt = np.zeros(art.n, np.float32)
        s_cnt = np.zeros(art.n, np.float32)
        if len(sess.hist_items) and mem.use_ltm:
            ac = np.bincount(art.author_code[sess.hist_items], minlength=art.author_code.max() + 1)
            a_cnt = ac[art.author_code].astype(np.float32)
            sc_ = art.series_code[sess.hist_items]
            sc_ = sc_[sc_ >= 0]
            if len(sc_):
                scount = np.bincount(sc_, minlength=art.series_code.max() + 1)
                s_cnt = np.where(art.series_code >= 0, scount[np.clip(art.series_code, 0, None)], 0).astype(np.float32)
        num = art.numeric[c]
        F = np.column_stack([
            hyb, sem_t, lex_t, sem_p[c], cf_s[c], pos_m[c], neg_m[c], ltm_m[c], stm_m[c],
            np.log1p(a_cnt[c]), np.log1p(s_cnt[c]), num[:, 0], num[:, 1], num[:, 2], num[:, 3], num[:, 4],
        ]).astype(np.float32)
        return c, F, ctx

    def score(self, F: np.ndarray) -> np.ndarray:
        return self.ranker.predict(F) if self.ranker is not None else heuristic_score(F)

    def rank(self, sess: Session, k: int = 10, mark_shown=True):
        c, F, ctx = self.features(sess)
        if len(c) == 0:
            return [], np.zeros(0), c, F, ctx
        s = self.score(F)
        order = np.argsort(-s)[:k]
        if mark_shown:
            sess.shown.extend(c[order].tolist())
            sess.excluded.update(c[order].tolist())
            sess.last_recs = c[order].tolist()
        return c[order], s[order], c, F, ctx

    # ------------------------------------------------------------------ conversation
    def _resolve_answer(self, sess: Session, utterance: str) -> Optional[list[Preference]]:
        q = sess.pending_question
        if q is None:
            return None
        sess.pending_question = None
        u = utterance.lower().strip()
        yes = re.match(r"^(yes|yeah|yep|yup|sure|please|definitely|ok|okay|absolutely)\b", u)
        no = re.match(r"^(no|nope|nah|not really|not interested)\b", u)
        if q.kind == "scope":
            if re.search(r"\b(lasting|permanent|permanently|always|change|changed|from now on|for good)\b", u):
                sess.memory.promote(f"{q.attr}::{q.value}")
            return []
        if yes:
            return [Preference(q.attr, q.value, 1, 0.8, "unspecified", "answer")]
        if no:
            return [Preference(q.attr, q.value, -1, 0.8, "unspecified", "answer")]
        return None

    def observe(self, sess: Session, utterance: str):
        """Extract preferences from one user turn and update memory (no ranking)."""
        art = self.art
        sess.turns += 1
        sess.shift, sess.note, sess.intent = None, "", None
        prefs = self._resolve_answer(sess, utterance)
        cue = False
        if prefs is None:
            intent = self.extractor.parse(utterance)
            sess.intent, prefs, cue = intent, list(intent.prefs), intent.contradiction_cue
            if intent.comparative is not None:
                extra = self._apply_comparative(sess, intent.comparative)
                prefs += extra
        for p in prefs:
            if p.attr == "book" and p.ref in art.wid2i:
                i = art.wid2i[p.ref]
                sess.excluded.add(i)
                if p.polarity > 0 and p.conf >= 0.3:
                    sess.extra_liked.append(i)
        events = sess.memory.update([p for p in prefs if p.attr != "book"], cue=cue)
        return prefs, events

    # ------------------------------------------------------------------ comparative requests
    def resolve_anchor(self, sess: Session, comp: Comparative):
        """-> (unit vector, catalog index or None, human label) or None if no anchor can be found."""
        art = self.art
        liked = (sess.hist_items[sess.hist_ratings >= self.cfg.positive_rating]
                 if len(sess.hist_items) else np.zeros(0, int))
        last_liked = (sess.extra_liked[-1] if sess.extra_liked else (int(liked[-1]) if len(liked) else None))
        idx = None
        if comp.anchor_kind == "named_author":
            items = art.author_items(comp.anchor_title)
            if len(items):
                v = art.emb[items].mean(0)
                return v / max(np.linalg.norm(v), 1e-8), None, f"books by {comp.anchor_title}"
        elif comp.anchor_kind == "named" and comp.anchor_title:
            idx = art.find_book(comp.anchor_title)
            if idx is None:                       # the LLM may have called an author a book
                items = art.author_items(comp.anchor_title)
                if len(items):
                    v = art.emb[items].mean(0)
                    return v / max(np.linalg.norm(v), 1e-8), None, f"books by {comp.anchor_title}"
        elif comp.anchor_kind == "last_liked":
            idx = last_liked
        if idx is None and comp.anchor_kind in ("last_shown", "named", "named_author") and sess.last_recs:
            idx = sess.last_recs[0]
        if idx is None:
            idx = last_liked
        if idx is None:
            return None
        return art.emb[idx], int(idx), art.cat.title.iat[idx]

    def _numeric_mask(self, shift: dict) -> Optional[np.ndarray]:
        num = shift.get("numeric")
        if not num or shift.get("anchor_idx") is None:
            return None
        cat, i = self.art.cat, shift["anchor_idx"]
        kind, sign = num
        if kind == "pages":
            vals, ref = cat["num_pages"].to_numpy(float), cat["num_pages"].iat[i]
            if not ref or np.isnan(ref):
                return None
            ok = (vals <= ref * (1 - self.cfg.numeric_margin)) if sign < 0 else (vals >= ref * (1 + self.cfg.numeric_margin))
        else:
            vals, ref = cat["publication_year"].to_numpy(float), cat["publication_year"].iat[i]
            if np.isnan(ref):
                return None
            ok = (vals >= ref + 5) if sign > 0 else (vals <= ref - 5)
        return ok & ~np.isnan(vals) & (vals > 0)

    def _apply_comparative(self, sess: Session, comp: Comparative) -> list[Preference]:
        """Set `sess.shift` for this turn. Returns extra preferences to record (fallback when no anchor exists)."""
        anchor = self.resolve_anchor(sess, comp)
        if anchor is None:
            sess.note = (f"I don't know which book you're comparing '{comp.attribute}' to yet; "
                         "treating it as a general request.")
            return [Preference("keyword", comp.attribute, 1, 0.5, "now", comp.source)] if comp.direction > 0 else []
        vec, idx, label = anchor
        num = numeric_spec(comp.attribute, comp.direction)
        if num is not None and idx is not None:
            q, kind = vec / max(np.linalg.norm(vec), 1e-8), "numeric"
        else:
            q = rocchio_query(vec, self.art.attr_vec(comp.attribute), comp.direction, self.cfg.rocchio_beta)
            kind, num = "rocchio", None
        sess.shift = dict(kind=kind, q=q, attribute=comp.attribute, direction=comp.direction, numeric=num,
                          anchor_idx=idx, anchor_label=label, source=comp.source)
        if idx is not None:
            sess.excluded.add(idx)
        how = (f"{'less' if comp.direction < 0 else 'more'} {comp.attribute}"
               if num is None else f"{num[0]} {'lower' if num[1] < 0 else 'higher'}")
        sess.note = f"Comparative: '{label}' ({comp.anchor_kind}) -> {how} [{comp.source}]"
        return []

    def respond(self, sess: Session, utterance: str, k: int = 10) -> Response:
        art = self.art
        prefs, events = self.observe(sess, utterance)
        idx, scores, c, F, ctx = self.rank(sess, k)
        question = self._maybe_question(sess, events, c, F)
        recs = [dict(work_id=art.cat.work_id.iat[i], title=art.cat.title.iat[i], author=art.cat.author.iat[i],
                     score=float(s), why=self._why(i, ctx["eff"]), idx=int(i)) for i, s in zip(idx, scores)]
        return Response(recs, prefs, events, question, sess.memory.explain(), ctx["text"], sess.note, sess.intent)

    def _why(self, i, eff):
        hits = [(k, eff[k]) for k in self.art.item_keys[i] if eff.get(k, 0) > 0.3]
        hits.sort(key=lambda x: -x[1])
        return [k.split("::", 1)[1] for k, _ in hits[:3]]

    def _maybe_question(self, sess, events, c, F) -> Optional[Question]:
        if sess.n_questions >= self.cfg.max_questions or not self.adaptive or sess.shift is not None:
            return None
        for e in events:
            if e.kind in ("reversal", "pivot") and e.new.scope == "unspecified":
                key = f"{e.new.attr}::{e.new.value}"
                if ("scope", key) in sess.asked:
                    continue
                sess.asked.add(("scope", key))
                sess.n_questions += 1
                what = (f"you told me earlier you like {e.old_key.split('::')[-1]}" if e.kind == "reversal"
                        else f"this is quite different from your usual taste")
                q = Question("scope", e.new.attr, e.new.value,
                             f"Noted - {what}. Is '{e.new.value}' just for this session, or a lasting change?", 1.0)
                sess.pending_question = q
                return q
        if len(c) < 10:
            return None
        s = self.score(F)
        order = np.argsort(-s)
        known = {k for k, w in sess.memory.effective().items() if abs(w) >= 0.5}
        q = best_attribute_question(s[order], [self.art.item_keys[c[i]] for i in order], known,
                                    {a for a in sess.asked if isinstance(a, str)})
        if q is not None and q.eig > self.cfg.theta:
            sess.asked.add(f"{q.attr}::{q.value}")
            sess.n_questions += 1
            sess.pending_question = q
            return q
        return None
