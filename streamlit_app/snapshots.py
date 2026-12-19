"""Serializable snapshots of memory and recommendations for before/after comparison.

Only stores values that already exist on DualMemory / Response — never invented metrics.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import Any, Optional


def _pref_dict(p) -> dict:
    if hasattr(p, "to_dict"):
        return p.to_dict()
    if isinstance(p, dict):
        return dict(p)
    return dict(attr=getattr(p, "attr", ""), value=getattr(p, "value", ""),
                polarity=getattr(p, "polarity", 0), conf=getattr(p, "conf", 0),
                scope=getattr(p, "scope", ""), source=getattr(p, "source", ""))


def _event_dict(e) -> dict:
    if hasattr(e, "to_dict"):
        return e.to_dict()
    if isinstance(e, dict):
        return dict(e)
    return dict(kind=getattr(e, "kind", ""), action=getattr(e, "action", ""),
                old_key=getattr(e, "old_key", ""), old_weight=getattr(e, "old_weight", 0),
                turn=getattr(e, "turn", 0), new=_pref_dict(getattr(e, "new", {})))


def snapshot_memory(mem) -> dict[str, Any]:
    """Point-in-time copy of M^L, M^S, pending, effective prefs and session counters."""
    return {
        "n_sessions": mem.n_sessions,
        "session_id": mem.session_id,
        "turn": mem.turn,
        "L": deepcopy(mem.L),
        "S": deepcopy(mem.S),
        "pending": deepcopy(mem.pending),
        "effective": {k: float(v) for k, v in mem.effective().items()},
        "explanation": list(mem.explain()),
        "profile": deepcopy(getattr(mem, "profile", {})),
    }


def snapshot_recs(recs: list[dict]) -> list[dict]:
    """Keep only fields that Response.respond already attached (plus tags if the caller added them)."""
    out = []
    for r in recs:
        item = {
            "work_id": r.get("work_id"),
            "title": r.get("title"),
            "author": r.get("author"),
            "score": float(r["score"]) if "score" in r and r["score"] is not None else None,
            "why": list(r.get("why") or []),
            "idx": r.get("idx"),
        }
        if "tags" in r:
            item["tags"] = list(r["tags"] or [])
        out.append(item)
    return out


@dataclass
class TurnSnapshot:
    """One conversational turn: utterance, extraction, memory before/after, recommendations, short trace."""
    session_label: str
    utterance: str
    prefs: list = field(default_factory=list)
    events: list = field(default_factory=list)
    memory_before: dict = field(default_factory=dict)
    memory_after: dict = field(default_factory=dict)
    recs: list = field(default_factory=list)
    question: Optional[str] = None
    note: str = ""
    query_text: str = ""
    candidate_count: Optional[int] = None
    contradiction: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def compare_memory(before: dict, after: dict) -> dict[str, Any]:
    """Diff of long-term and effective weights. Values are real weights, not invented scores."""
    bL, aL = before.get("L", {}), after.get("L", {})
    bE, aE = before.get("effective", {}), after.get("effective", {})
    keys = sorted(set(bL) | set(aL) | set(bE) | set(aE))
    rows = []
    for k in keys:
        bw = bL.get(k, {}).get("w") if isinstance(bL.get(k), dict) else bL.get(k)
        aw = aL.get(k, {}).get("w") if isinstance(aL.get(k), dict) else aL.get(k)
        be, ae = bE.get(k), aE.get(k)
        if bw == aw and be == ae:
            continue
        rows.append({
            "key": k,
            "L_before": None if bw is None else round(float(bw), 3),
            "L_after": None if aw is None else round(float(aw), 3),
            "eff_before": None if be is None else round(float(be), 3),
            "eff_after": None if ae is None else round(float(ae), 3),
        })
    return {
        "changed": rows,
        "S_before": before.get("S", []),
        "S_after": after.get("S", []),
        "explanation_after": after.get("explanation", []),
    }


def compare_recs(before: list[dict], after: list[dict]) -> dict[str, Any]:
    """Side-by-side titles from two real ranking calls."""
    n = max(len(before), len(after))
    rows = []
    for i in range(n):
        b = before[i] if i < len(before) else None
        a = after[i] if i < len(after) else None
        rows.append({
            "rank": i + 1,
            "before_title": None if b is None else b.get("title"),
            "before_author": None if b is None else b.get("author"),
            "before_score": None if b is None else b.get("score"),
            "before_why": None if b is None else b.get("why"),
            "after_title": None if a is None else a.get("title"),
            "after_author": None if a is None else a.get("author"),
            "after_score": None if a is None else a.get("score"),
            "after_why": None if a is None else a.get("why"),
        })
    b_ids = {r.get("work_id") for r in before if r.get("work_id") is not None}
    a_ids = {r.get("work_id") for r in after if r.get("work_id") is not None}
    return {
        "rows": rows,
        "only_before": [r for r in before if r.get("work_id") not in a_ids],
        "only_after": [r for r in after if r.get("work_id") not in b_ids],
    }
