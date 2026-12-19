"""Getting the Goodreads data (and optionally cached artifacts from Google Drive) for the build pipeline.

`resolve_data_source` implements the three modes the Colab notebook supports and says which one it used:

  drive-artifacts  <drive>/data/convrec_work/ already holds a finished convrec build (written by `persist_to_drive`).
  drive-raw        <drive>/data/raw/ holds the Goodreads *.json.gz files (the folder the original RecSys notebook
                   downloads into); they are used in place, nothing is downloaded.
  download         fetch the poetry subset from the UCSD Goodreads page (~320 MB) into a local folder.

The original notebook's own processed outputs in <drive>/data/new_method/ are listed but NOT used: they carry no author
names, no tags and no interaction timestamps, which this pipeline needs (see README).
"""
from __future__ import annotations

import os
import shutil
import time
import urllib.request
from pathlib import Path

BASE_URL = "https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/"
COMMON = ["goodreads_book_authors.json.gz", "goodreads_book_series.json.gz", "goodreads_book_genres_initial.json.gz"]
DRIVE_ROOT = "/content/drive/MyDrive/new_project_recsys"
ARTIFACTS = ["config.json", "catalog.pkl", "emb.npy", "tag_vocab.json", "hist.parquet", "hold.parquet",
             "als_item_factors.npy", "index"]


def files_for(genres) -> list[str]:
    """Relative URL paths, exactly the files `data.build_catalog` / `data.load_interactions` read."""
    out = list(COMMON)
    for g in genres:
        out += [f"byGenre/goodreads_books_{g}.json.gz", f"byGenre/goodreads_interactions_{g}.json.gz"]
    return out


def _local(raw: Path, rel: str) -> Path:
    return raw / Path(rel).name


def have_raw(raw_dir, genres=("poetry",)) -> bool:
    raw = Path(raw_dir)
    return raw.is_dir() and all(_local(raw, r).exists() or (raw / r).exists() for r in files_for(genres))


def download_goodreads(raw_dir, genres=("poetry",), verbose=True, retries=3, base_url=BASE_URL) -> list[Path]:
    """Download missing files (resumable at file granularity: partial files are written as *.part). Returns paths."""
    raw = Path(raw_dir)
    raw.mkdir(parents=True, exist_ok=True)
    got = []
    for rel in files_for(genres):
        dst = _local(raw, rel)
        if dst.exists() and dst.stat().st_size > 0:
            if verbose:
                print(f"[fetch] have {dst.name} ({dst.stat().st_size/1e6:.0f} MB)")
            got.append(dst)
            continue
        part = dst.with_suffix(dst.suffix + ".part")
        for attempt in range(1, retries + 1):
            try:
                t0 = time.time()
                with urllib.request.urlopen(base_url + rel, timeout=60) as r, open(part, "wb") as f:
                    shutil.copyfileobj(r, f, 1 << 20)
                part.replace(dst)
                if verbose:
                    print(f"[fetch] {dst.name}: {dst.stat().st_size/1e6:.0f} MB in {time.time()-t0:.0f}s")
                got.append(dst)
                break
            except Exception as e:  # noqa: BLE001
                if attempt == retries:
                    raise RuntimeError(f"could not download {base_url + rel}: {type(e).__name__}: {e}") from None
                time.sleep(2 * attempt)
    return got


def have_artifacts(work_dir) -> bool:
    w = Path(work_dir)
    return all((w / a).exists() for a in ARTIFACTS)


def have_ranker(work_dir) -> bool:
    return (Path(work_dir) / "ranker").exists() and any((Path(work_dir) / "ranker").iterdir())


def persist_to_drive(work_dir, drive_work, verbose=True):
    """Copy a finished build (everything except per-user chat memory) to Drive so a later session can skip it."""
    src, dst = Path(work_dir), Path(drive_work)
    dst.mkdir(parents=True, exist_ok=True)
    for p in src.iterdir():
        if p.name == "memory":
            continue
        if p.is_dir():
            shutil.copytree(p, dst / p.name, dirs_exist_ok=True)
        else:
            shutil.copy2(p, dst / p.name)
    if verbose:
        print(f"[fetch] saved build to {dst}")


def restore_from_drive(drive_work, work_dir, verbose=True):
    src, dst = Path(drive_work), Path(work_dir)
    dst.mkdir(parents=True, exist_ok=True)
    for p in src.iterdir():
        if p.is_dir():
            shutil.copytree(p, dst / p.name, dirs_exist_ok=True)
        else:
            shutil.copy2(p, dst / p.name)
    if verbose:
        print(f"[fetch] restored build from {src} to {dst}")


def resolve_data_source(genres=("poetry",), local_raw="data/raw", local_work="data/work", drive_root=None, verbose=True) -> dict:
    """Decide where data comes from. Returns dict(mode, raw_dir, work_dir, drive_work, notes)."""
    drive = Path(drive_root or os.environ.get("CONVREC_DRIVE_ROOT") or DRIVE_ROOT)
    data = drive / "data"
    info = dict(mode="download", raw_dir=str(local_raw), work_dir=str(local_work), drive_work=str(data / "convrec_work"),
                drive_available=data.exists(), notes=[])
    if data.exists():
        nm = data / "new_method"
        if nm.exists():
            names = sorted(p.name for p in nm.iterdir())
            info["notes"].append(f"found {nm} with {len(names)} files ({', '.join(names[:6])}{', ...' if len(names) > 6 else ''}); "
                                 "not reused: no author names / tags / timestamps in those files")
        if have_artifacts(data / "convrec_work"):
            info["mode"] = "drive-artifacts"
        elif have_raw(data / "raw", genres):
            info["mode"], info["raw_dir"] = "drive-raw", str(data / "raw")
    if info["mode"] == "download" and have_raw(local_raw, genres):
        info["notes"].append(f"raw files already present in {local_raw}; nothing to download")
    if verbose:
        print(f"[data source] mode = {info['mode']}")
        print(f"              raw_dir = {info['raw_dir']}   work_dir = {info['work_dir']}")
        print(f"              Drive folder {drive} {'found' if info['drive_available'] else 'NOT found (not mounted or different path)'}")
        for n in info["notes"]:
            print("              note:", n)
    return info
