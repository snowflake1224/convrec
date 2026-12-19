"""Dual memory with contradiction routing.

M^L  long-term preferences: (attr,value) -> signed weight, decayed by gamma at every session boundary.
M^S  session buffer: the preferences stated in the last W turns of the current session.

A newly stated preference is *contradictory* when it opposes something strong in M^L:
  * reversal - same value (or an alias, sim >= related_sim), opposite polarity ("not in the mood for X" while L likes X)
  * pivot    - a new positive tag/genre whose similarity to every positive long-term value is < tau
Contradictory preferences are routed to M^S only (they override M^L for this session) instead of being averaged
into M^L. They are promoted into M^L only when the user says the change is lasting, or repeats it in
`promote_sessions` distinct sessions. `flat=True` disables all of this (everything is written into M^L), which is
the ablation baseline.
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from .config import Config
from .extractor import Preference

W_CAP = 3.0
MIN_STRENGTH = 0.5


def _k(attr, value):
    return f"{attr}::{value}"


@dataclass
class Event:
    kind: str            # reversal | pivot | promoted | consistent
    new: Preference
    old_key: str = ""
    old_weight: float = 0.0
    action: str = ""     # routed_to_session | promoted | added_to_long_term
    turn: int = 0

    def to_dict(self):
        return dict(kind=self.kind, new=self.new.to_dict(), old_key=self.old_key, old_weight=round(self.old_weight, 3),
                    action=self.action, turn=self.turn)


class DualMemory:
    def __init__(self, user_id: str, cfg: Config, sim_fn: Optional[Callable[[str, str, str], float]] = None,
                 flat: bool = False, use_ltm: bool = True, contradiction: bool = True):
        self.user_id, self.cfg, self.sim_fn = user_id, cfg, sim_fn
        self.flat, self.use_ltm, self.contradiction = flat, use_ltm, contradiction
        self.L: dict[str, dict] = {}
        self.pending: dict[str, dict] = {}
        self.S: list[dict] = []
        self.session_id: Optional[str] = None
        self.n_sessions = 0
        self.turn = 0
        self.events: list[Event] = []
        self.profile: dict = {"liked": [], "last_shown": []}   # work_ids that outlive the process (chat anchors)

    # ------------------------------------------------------------------ sessions
    def start_session(self, session_id: Optional[str] = None):
        if self.n_sessions > 0 or self.L:
            for k in list(self.L):
                self.L[k]["w"] *= self.cfg.gamma
                if abs(self.L[k]["w"]) < 0.05:
                    del self.L[k]
        self.n_sessions += 1
        self.session_id = session_id or f"s{self.n_sessions}"
        self.S, self.turn, self.events = [], 0, []
        self.profile.setdefault("last_shown", [])

    # ------------------------------------------------------------------ helpers
    def seed(self, weights: dict[tuple, float]):
        """Initialise long-term memory from interaction history: {(attr,value): signed weight}."""
        for (attr, value), w in weights.items():
            self.L[_k(attr, value)] = dict(attr=attr, value=value, w=float(max(-W_CAP, min(W_CAP, w))),
                                           revised=False, seeded=True)

    def _sim(self, attr, a, b) -> float:
        if a == b:
            return 1.0
        return float(self.sim_fn(attr, a, b)) if self.sim_fn else 0.0

    def _add_L(self, p: Preference, replace=False):
        key = _k(p.attr, p.value)
        delta = p.polarity * p.conf
        e = self.L.get(key)
        if e is None:
            self.L[key] = dict(attr=p.attr, value=p.value, w=max(-W_CAP, min(W_CAP, delta)), revised=False)
        elif replace:
            e["w"], e["revised"] = max(-W_CAP, min(W_CAP, delta * 1.5)), True
        else:
            e["w"] = max(-W_CAP, min(W_CAP, e["w"] + delta))

    def _find_conflict(self, p: Preference, cue: bool = False):
        if p.attr == "keyword":
            return None
        e = self.L.get(_k(p.attr, p.value))
        if e is not None and abs(e["w"]) >= MIN_STRENGTH and (e["w"] > 0) != (p.polarity > 0):
            return "reversal", _k(p.attr, p.value), e["w"]
        for k, e in self.L.items():
            if e["attr"] == p.attr and k != _k(p.attr, p.value) and abs(e["w"]) >= MIN_STRENGTH \
                    and (e["w"] > 0) != (p.polarity > 0) and self._sim(p.attr, p.value, e["value"]) >= self.cfg.related_sim:
                return "reversal", k, e["w"]
        if p.polarity > 0 and p.attr in ("tag", "genre"):
            pos = [e for e in self.L.values() if e["attr"] == p.attr and e["w"] >= MIN_STRENGTH]
            if len(pos) >= 2 and _k(p.attr, p.value) not in self.L \
                    and max(self._sim(p.attr, p.value, e["value"]) for e in pos) < self.cfg.tau_eff + (self.cfg.cue_tau_margin if cue else 0.0):
                return "pivot", "", 0.0
        return None

    # ------------------------------------------------------------------ main update
    def update(self, prefs: list[Preference], cue: bool = False) -> list[Event]:
        """`cue`: the extractor saw an explicit signal that the user is departing from their usual taste; it widens the
        pivot test by `cfg.cue_tau_margin` so a related-but-different request counts as a pivot."""
        if self.session_id is None:
            self.start_session()
        self.turn += 1
        events: list[Event] = []
        kept = []
        for p in prefs:
            if p.conf < 0.3:
                continue
            kept.append(p)
            if self.flat:
                if p.attr != "keyword":
                    self._add_L(p)
                continue
            self.S.append(dict(turn=self.turn, pref=p.to_dict()))
            if p.attr == "keyword" or not self.contradiction:
                if p.attr != "keyword" and p.scope != "now":
                    self._add_L(p)
                continue
            c = self._find_conflict(p, cue)
            if c is None:
                if p.scope != "now":
                    self._add_L(p)
                events.append(Event("consistent", p, action="added_to_long_term" if p.scope != "now" else "session_only",
                                    turn=self.turn))
                continue
            kind, old_key, old_w = c
            pk = _k(p.attr, p.value)
            pend = self.pending.setdefault(pk, dict(pref=p.to_dict(), sessions=[], kind=kind))
            if self.session_id not in pend["sessions"]:
                pend["sessions"].append(self.session_id)
            promote = p.scope == "lasting" or (p.scope != "now" and len(pend["sessions"]) >= self.cfg.promote_sessions)
            if promote:
                self._add_L(p, replace=(kind == "reversal"))
                events.append(Event("promoted", p, old_key, old_w, "promoted", self.turn))
                self.pending.pop(pk, None)
            else:
                events.append(Event(kind, p, old_key, old_w, "routed_to_session", self.turn))
        self.S = [s for s in self.S if s["turn"] > self.turn - self.cfg.window]
        self.events.extend(events)
        return events

    # ------------------------------------------------------------------ read side
    def session_prefs(self) -> dict[str, float]:
        out: dict[str, float] = defaultdict(float)
        for s in self.S:
            p = s["pref"]
            if p["attr"] == "keyword":
                continue
            out[_k(p["attr"], p["value"])] += p["polarity"] * p["conf"]
        return {k: max(-W_CAP, min(W_CAP, v)) for k, v in out.items()}

    def keywords(self) -> list[str]:
        return [s["pref"]["value"] for s in self.S if s["pref"]["attr"] == "keyword" and s["pref"]["polarity"] > 0]

    def effective(self) -> dict[str, float]:
        """Weights used for retrieval/ranking in the current session."""
        L = {k: e["w"] for k, e in self.L.items()} if self.use_ltm else {}
        if self.flat:
            return dict(L)
        S = self.session_prefs()
        eff = dict(L)
        pivot_attrs = set()
        for k, v in S.items():
            if k in eff and (eff[k] > 0) != (v > 0):
                eff[k] = v                      # contradiction: the session statement wins for this session
            else:
                eff[k] = eff.get(k, 0.0) + v
            if v > 0:
                pivot_attrs.add(k.split("::")[0])
        if any(e.kind in ("reversal", "pivot") for e in self.events):
            mentioned = set(S)
            for attr in pivot_attrs:
                for k in list(eff):
                    if k.startswith(attr + "::") and k not in mentioned and eff[k] > 0:
                        eff[k] *= self.cfg.session_override
        return eff

    def promote(self, key: str):
        """Make a pending (session-only) contradiction a lasting change, e.g. after the user confirms."""
        pend = self.pending.pop(key, None)
        if pend:
            self._add_L(Preference.from_dict(pend["pref"]), replace=pend["kind"] == "reversal")

    def explain(self) -> list[str]:
        out = []
        for e in self.events:
            if e.kind in ("reversal", "pivot", "promoted"):
                out.append(f"[{e.kind}] {'like' if e.new.polarity > 0 else 'dislike'} {e.new.attr}={e.new.value} "
                           f"vs long-term {e.old_key or 'taste'} (w={e.old_weight:+.2f}) -> {e.action}")
        return out

    # ------------------------------------------------------------------ persistence
    def to_dict(self):
        return dict(user_id=self.user_id, L=self.L, pending=self.pending, S=self.S, session_id=self.session_id,
                    n_sessions=self.n_sessions, turn=self.turn, profile=self.profile)

    @classmethod
    def from_dict(cls, d, cfg, sim_fn=None, **kw):
        m = cls(d["user_id"], cfg, sim_fn, **kw)
        m.L, m.pending, m.S = d["L"], d.get("pending", {}), d.get("S", [])
        m.session_id, m.n_sessions, m.turn = d.get("session_id"), d.get("n_sessions", 0), d.get("turn", 0)
        m.profile = d.get("profile", {"liked": [], "last_shown": []})
        return m


class MemoryStore:
    """One JSON file per user. Plain files keep it inspectable and dependency-free."""

    def __init__(self, root, cfg: Config, sim_fn=None):
        self.root, self.cfg, self.sim_fn = Path(root), cfg, sim_fn
        self.root.mkdir(parents=True, exist_ok=True)

    def _p(self, user_id):
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(user_id))
        return self.root / f"{safe}.json"

    def load(self, user_id, **kw) -> DualMemory:
        p = self._p(user_id)
        if p.exists():
            return DualMemory.from_dict(json.loads(p.read_text()), self.cfg, self.sim_fn, **kw)
        return DualMemory(user_id, self.cfg, self.sim_fn, **kw)

    def save(self, mem: DualMemory):
        self._p(mem.user_id).write_text(json.dumps(mem.to_dict(), indent=1))
