"""Thin helpers that format what ConvRec already exposes. Never invent scores or events."""
from __future__ import annotations

from typing import Any, Optional


def book_card(art, rec: dict) -> dict:
    """Enrich a Response.recs entry with catalog tags when available."""
    out = dict(rec)
    idx = rec.get("idx")
    if idx is not None and 0 <= int(idx) < art.n:
        tags = art.cat.tags.iat[int(idx)]
        if isinstance(tags, (list, tuple)):
            out["tags"] = list(tags)
        else:
            out["tags"] = []
    else:
        out.setdefault("tags", [])
    return out


def format_pref(p) -> str:
    d = p.to_dict() if hasattr(p, "to_dict") else p
    pol = "+" if d.get("polarity", 1) > 0 else "−"
    return f"{pol}{d.get('attr')}:{d.get('value')} (scope={d.get('scope')}, conf={d.get('conf', 0):.2f})"


def format_event(e) -> str:
    d = e.to_dict() if hasattr(e, "to_dict") else e
    new = d.get("new") or {}
    return (f"[{d.get('kind')}] {new.get('attr')}={new.get('value')} "
            f"vs {d.get('old_key') or '—'} (w={d.get('old_weight', 0):+.2f}) → {d.get('action')}")


def memory_rows(mem_snap: dict, which: str = "L", limit: int = 20) -> list[dict]:
    """Table rows for M^L or effective prefs from a snapshot."""
    if which == "L":
        items = [(k, e.get("w", 0.0), e.get("attr"), e.get("value"))
                 for k, e in (mem_snap.get("L") or {}).items()]
        items.sort(key=lambda x: -abs(x[1]))
        return [{"key": k, "attr": a, "value": v, "weight": round(float(w), 3)}
                for k, w, a, v in items[:limit]]
    if which == "effective":
        items = sorted((mem_snap.get("effective") or {}).items(), key=lambda kv: -abs(kv[1]))
        rows = []
        for k, w in items[:limit]:
            attr, _, value = k.partition("::")
            rows.append({"key": k, "attr": attr, "value": value, "weight": round(float(w), 3)})
        return rows
    if which == "S":
        rows = []
        for s in mem_snap.get("S") or []:
            p = s.get("pref") or {}
            rows.append({
                "turn": s.get("turn"),
                "attr": p.get("attr"),
                "value": p.get("value"),
                "polarity": p.get("polarity"),
                "conf": p.get("conf"),
                "scope": p.get("scope"),
            })
        return rows
    return []


def build_trace(turn_snap: dict) -> list[dict[str, Any]]:
    """Ordered technical trace for one turn. Steps with no data are omitted, not fabricated."""
    steps = []
    prefs = turn_snap.get("prefs") or []
    if prefs:
        steps.append({
            "step": "extraction",
            "detail": [format_pref(p) if not isinstance(p, str) else p for p in prefs],
        })
    events = turn_snap.get("events") or []
    contrad = [e for e in events if (e.get("kind") if isinstance(e, dict) else getattr(e, "kind", ""))
               in ("reversal", "pivot", "promoted")]
    if contrad:
        steps.append({
            "step": "contradiction",
            "detail": [format_event(e) if not isinstance(e, str) else e for e in contrad],
        })
    if events:
        steps.append({
            "step": "memory_update",
            "detail": [format_event(e) if not isinstance(e, str) else e for e in events],
        })
    qt = turn_snap.get("query_text") or ""
    n_cands = turn_snap.get("candidate_count")
    retrieval: dict[str, Any] = {"step": "retrieval"}
    detail = []
    if qt:
        detail.append(f"query_text: {qt}")
    if n_cands is not None:
        detail.append(f"candidate_pool: {n_cands}")
    if detail:
        retrieval["detail"] = detail
        steps.append(retrieval)
    recs = turn_snap.get("recs") or []
    if recs:
        ranking = []
        for i, r in enumerate(recs, 1):
            score = r.get("score")
            score_s = f"{score:.3f}" if isinstance(score, (int, float)) else "—"
            why = ", ".join(r.get("why") or [])
            ranking.append(f"{i}. {r.get('title')} — {r.get('author')}  score={score_s}  why=[{why}]")
        steps.append({"step": "ranking", "detail": ranking})
    note = turn_snap.get("note") or ""
    if note:
        steps.append({"step": "note", "detail": [note]})
    return steps


def has_contradiction(events) -> bool:
    for e in events or []:
        kind = e.get("kind") if isinstance(e, dict) else getattr(e, "kind", None)
        if kind in ("reversal", "pivot"):
            return True
    return False


def question_text(q) -> Optional[str]:
    if q is None:
        return None
    return getattr(q, "text", None) or (q.get("text") if isinstance(q, dict) else str(q))
