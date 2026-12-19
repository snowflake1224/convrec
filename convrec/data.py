"""Goodreads loading: catalog (one row per work) and interactions mapped to works."""
from __future__ import annotations

import gzip
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config

_NOISY = re.compile(
    r"^(to-?read.*|currently-?reading|read|reads?-.*|owned.*|wish.*|want.*|borrowed|default|library.*|"
    r"arc.*|ebooks?.*|kindle.*|audible.*|audio.*|reviewed.*|fav.*|books?-.*|i-own.*|unfinished.*|"
    r"did-not-finish|dnf|series|book-series|novels?|fiction|nonfiction|non-fiction|books?|"
    r"\d{4}.*|\d+-stars?.*|favorites?|owned|my-.*|home-library|have|on-hold|e-?books?|paperback|"
    r"hardcover|physical|bookshelf|shelf.*|goodreads.*|bought.*|gift.*|school.*|college.*|"
    r"classics?-to-read|tbr|abandoned|stopped-reading|never-finished|not-finished|"
    r"poetry|poems?|poet|poets|poetry-.*|.*-poetry|lit)$"
)
_BAD_TAG = re.compile(r"(^|-)(read|own|owned|shelf|library|stars?|favou?rites?|tbr|kindle|ebook)(-|$)")


def _open(path: Path):
    return gzip.open(path, "rt", encoding="utf-8", errors="replace") if str(path).endswith(".gz") \
        else open(path, "r", encoding="utf-8", errors="replace")


def _find(raw: Path, *names) -> Path | None:
    for n in names:
        for cand in (raw / n, raw / (n + ".gz"), raw / "byGenre" / n, raw / "byGenre" / (n + ".gz")):
            if cand.exists():
                return cand
    return None


def _first_id(val, key):
    if isinstance(val, list) and val:
        v = val[0]
        return str(v.get(key, "")) if isinstance(v, dict) else str(v)
    return ""


_JUNK_TAG = re.compile(r"calibre|hoopla|scribd|biblioteca|natl|bkcircle|rory gilmore|for school|^buy$|^best$|"
                       r"^adult|^a |^the |^my |^to |^_|challenge|^lit$|^audiobook|^wishlist|^e book|^english$|"
                       r"^collections?$|^general$|^misc|^other$|^new$|^old$|^good$|^awesome$|^amazing$")
_ALIASES = {"classic": "classics", "classic literature": "classics", "childrens": "children",
            "children s": "children", "children s books": "children", "childrens books": "children",
            "children s lit": "children", "children s literature": "children", "kids": "children",
            "anthologies": "anthology", "american lit": "american literature", "african american lit": "african american literature",
            "biography memoir": "biography", "memoirs": "memoir", "sci fi": "science fiction", "scifi": "science fiction",
            "romantic": "romance", "love poetry": "love", "love poems": "love", "funny": "humor", "humour": "humor",
            "spiritual": "spirituality", "religious": "religion", "beats": "beat", "beat generation": "beat"}


def canon_tag(name: str) -> str:
    name = re.sub(r"\s+", " ", name.replace("-", " ").replace("_", " ").strip().lower())
    return _ALIASES.get(name, name)


def _shelf_tags(shelves, top=8):
    out = []
    for s in (shelves or [])[:60]:
        name = str(s.get("name", "")).strip().lower()
        if not name or _NOISY.match(name) or _BAD_TAG.search(name):
            continue
        try:
            cnt = int(s.get("count", 1))
        except (TypeError, ValueError):
            cnt = 1
        tag = canon_tag(name)
        if _JUNK_TAG.search(tag) or len(tag) < 3 or not tag[0].isalpha():
            continue
        out.append((tag, cnt))
    out.sort(key=lambda x: -x[1])
    seen, res = set(), []
    for n, _ in out:
        if n not in seen:
            seen.add(n)
            res.append(n)
    return res[:top]


def build_catalog(cfg: Config, verbose=True) -> tuple[pd.DataFrame, dict]:
    """Return (catalog, book_to_work). Catalog has one row per work_id with text + metadata."""
    raw = Path(cfg.raw_dir)
    rows, book_to_work = [], {}
    n_files = 0
    for g in cfg.genres:
        p = _find(raw, f"goodreads_books_{g}.json")
        if p is None:
            print(f"[data] skip: goodreads_books_{g}.json(.gz) not found in {raw}")
            continue
        n_files += 1
        with _open(p) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                wid, bid = str(r.get("work_id", "")), str(r.get("book_id", ""))
                if not wid or not bid or not r.get("title"):
                    continue
                book_to_work[bid] = wid

                def num(k):
                    try:
                        return float(r.get(k)) if r.get(k) not in (None, "") else np.nan
                    except ValueError:
                        return np.nan
                rows.append(dict(
                    work_id=wid, book_id=bid, title=str(r["title"]).strip(),
                    description=str(r.get("description") or "").strip(),
                    average_rating=num("average_rating"), ratings_count=num("ratings_count"),
                    num_pages=num("num_pages"), publication_year=num("publication_year"),
                    author_id=_first_id(r.get("authors"), "author_id"),
                    series_id=str(r["series"][0]) if r.get("series") else "",
                    tags=_shelf_tags(r.get("popular_shelves")),
                ))
    if not n_files:
        raise FileNotFoundError(f"No goodreads_books_<genre> files found in {raw} for genres={cfg.genres}")
    df = pd.DataFrame(rows)
    df["ratings_count"] = df["ratings_count"].fillna(0)
    df = df.sort_values("ratings_count", ascending=False).drop_duplicates("work_id").reset_index(drop=True)

    authors = {}
    p = _find(raw, "goodreads_book_authors.json")
    if p:
        with _open(p) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    authors[str(r["author_id"])] = str(r.get("name", "")).strip()
                except (json.JSONDecodeError, KeyError):
                    continue
    df["author"] = df["author_id"].map(authors).fillna("")

    series = {}
    p = _find(raw, "goodreads_book_series.json")
    if p:
        want = set(df["series_id"]) - {""}
        with _open(p) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if str(r.get("series_id")) in want:
                    series[str(r["series_id"])] = str(r.get("title", "")).strip()
    df["series"] = df["series_id"].map(series).fillna("")

    genre = {}
    p = _find(raw, "goodreads_book_genres_initial.json")
    if p:
        want = set(df["book_id"])
        with _open(p) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                bid = str(r.get("book_id"))
                if bid in want and isinstance(r.get("genres"), dict) and r["genres"]:
                    genre[bid] = max(r["genres"].items(), key=lambda kv: int(kv[1]))[0].split(",")[0].strip().lower()
    df["genre"] = df["book_id"].map(genre).fillna("")
    if verbose:
        print(f"[data] catalog: {len(df):,} works, {df['author'].ne('').mean():.0%} with author, "
              f"{df['genre'].ne('').mean():.0%} with genre, {(df['tags'].str.len() > 0).mean():.0%} with tags")
    return df, book_to_work


def load_interactions(cfg: Config, book_to_work: dict, verbose=True) -> pd.DataFrame:
    raw = Path(cfg.raw_dir)
    frames = []
    for g in cfg.genres:
        p = _find(raw, f"goodreads_interactions_{g}.json")
        if p is None:
            print(f"[data] skip: goodreads_interactions_{g}.json(.gz) not found")
            continue
        users, books, ratings, reads, ts = [], [], [], [], []
        with _open(p) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                w = book_to_work.get(str(r.get("book_id")))
                if w is None:
                    continue
                users.append(r.get("user_id", ""))
                books.append(w)
                ratings.append(int(r.get("rating", 0) or 0))
                reads.append(bool(r.get("is_read", False)))
                ts.append(r.get("date_added", ""))
        frames.append(pd.DataFrame(dict(user_id=users, work_id=books, rating=ratings, is_read=reads, date_added=ts)))
    if not frames:
        raise FileNotFoundError("no interaction files found")
    df = pd.concat(frames, ignore_index=True)
    df["ts"] = pd.to_datetime(df["date_added"], format="%a %b %d %H:%M:%S %z %Y", utc=True, errors="coerce")
    df = df.drop(columns=["date_added"])
    df = df.sort_values("rating", ascending=False).drop_duplicates(["user_id", "work_id"]).reset_index(drop=True)
    df = df[(df.rating > 0) | df.is_read]
    if verbose:
        print(f"[data] interactions: {len(df):,} rows, {df.user_id.nunique():,} users, "
              f"{df.ts.isna().mean():.1%} missing timestamps")
    return df


def prune(cat: pd.DataFrame, inter: pd.DataFrame, cfg: Config):
    """Keep works with enough interactions and users with enough history (iterate once)."""
    wc = inter.groupby("work_id").size()
    keep_w = set(wc[wc >= cfg.min_work_interactions].index) & set(cat.work_id)
    inter = inter[inter.work_id.isin(keep_w)]
    uc = inter.groupby("user_id").size()
    keep_u = set(uc[uc >= cfg.min_user_interactions].index)
    inter = inter[inter.user_id.isin(keep_u)].copy()
    cat = cat[cat.work_id.isin(set(inter.work_id))].reset_index(drop=True)
    inter = inter[inter.work_id.isin(set(cat.work_id))].reset_index(drop=True)
    return cat, inter


_FUNCTION_WORDS = set("""a an the i me my we you your it is am are be do to of in on at for with and or but if so
maybe love like hate want need looking look find read reading please good great best nice favorite favourite more
some any something anything about book books novel novels one thing things stuff yes no not never always now
today tonight lately recommend recommended recommendations suggest""".split())


def build_tag_vocab(cat: pd.DataFrame, min_works=15, max_frac=0.5) -> list[str]:
    """Tags frequent enough to be usable, minus ones made only of conversational function words
    ('looking for', 'maybe', 'love') which would collide with ordinary requests."""
    c = Counter(t for tags in cat["tags"] for t in set(tags))
    n = len(cat)
    return sorted(t for t, k in c.items() if min_works <= k <= max_frac * n and len(t) > 2
                  and not all(tok in _FUNCTION_WORDS for tok in t.split()))


def add_search_text(cat: pd.DataFrame, tag_vocab: list[str]) -> pd.DataFrame:
    vocab = set(tag_vocab)
    cat = cat.copy()
    cat["tags"] = cat["tags"].apply(lambda ts: [t for t in ts if t in vocab][:6])
    cat["doc_text"] = (cat["title"] + ". " + np.where(cat["author"] != "", "By " + cat["author"] + ". ", "")
                       + cat["tags"].apply(lambda t: ", ".join(t)) + ". " + cat["description"].str.slice(0, 400))
    cat["search_text"] = cat["title"] + " " + cat["author"] + " " + cat["series"] + " " \
        + cat["tags"].apply(lambda t: " ".join(t)) + " " + cat["genre"] + " " + cat["description"].str.slice(0, 600)
    return cat


def split_history_holdout(inter: pd.DataFrame, frac: float):
    """Per-user temporal split: first (1-frac) of each user's interactions are history, the rest held out."""
    inter = inter.sort_values(["user_id", "ts", "work_id"], na_position="first").reset_index(drop=True)
    pos = inter.groupby("user_id").cumcount()
    n = inter.groupby("user_id")["work_id"].transform("size")
    is_hold = pos >= np.floor(n * (1 - frac)).astype(int)
    return inter[~is_hold].reset_index(drop=True), inter[is_hold].reset_index(drop=True)
