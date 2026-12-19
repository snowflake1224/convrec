"""Tests for the Streamlit demo layer (artifact load, scenario, before/after, persistence, rerun safety)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from streamlit_app.demo_service import (
    SCENARIO,
    REQUIRED_FILES,
    ArtifactError,
    DemoService,
    DEMO_USER_ID,
    default_artifacts_dir,
    validate_artifacts_dir,
)
from streamlit_app import diagnostics as D
from streamlit_app import snapshots as S


@pytest.fixture(scope="module")
def artifacts_dir():
    root = default_artifacts_dir()
    if not root.is_dir() or not (root / "catalog.pkl").exists():
        pytest.skip(f"poetry artifacts not present at {root}")
    return root


@pytest.fixture
def svc(artifacts_dir, tmp_path, monkeypatch):
    """Isolated DemoService whose MemoryStore writes under tmp_path."""
    s = DemoService(artifacts_dir=artifacts_dir, adaptive_questions=False, k=5)
    # redirect memory root so tests never touch the shared demo file
    from convrec.memory import MemoryStore
    s.store = MemoryStore(tmp_path / "memory", s.cfg, s.art.sim_fn)
    s.rec.store = s.store
    s.demo_user = DEMO_USER_ID
    s.reset_demo()
    return s


def test_validate_artifacts_ok(artifacts_dir):
    p = validate_artifacts_dir(artifacts_dir)
    assert p == artifacts_dir.resolve()
    for rel in REQUIRED_FILES:
        assert (p / rel).exists()


def test_validate_artifacts_missing(tmp_path):
    with pytest.raises(ArtifactError) as ei:
        validate_artifacts_dir(tmp_path)
    assert "incomplete" in str(ei.value).lower() or "missing" in str(ei.value).lower()


def test_validate_artifacts_absent(tmp_path):
    with pytest.raises(ArtifactError):
        validate_artifacts_dir(tmp_path / "nope")


def test_scenario_utterances_parse(svc):
    ex = svc.extractor
    s1 = ex.parse(SCENARIO[0]["utterance"])
    assert any(p.attr == "tag" and p.value == "classics" and p.polarity > 0 for p in s1.prefs)
    s2 = ex.parse(SCENARIO[1]["utterance"])
    assert any(p.attr == "tag" and p.value == "classics" and p.polarity < 0 for p in s2.prefs)
    assert any(p.attr == "tag" and p.value == "beat" and p.polarity > 0 for p in s2.prefs)
    assert s2.contradiction_cue is True
    s3 = ex.parse(SCENARIO[2]["utterance"])
    # "good" may be keyword-only; must not crash and must not flip classics
    assert not any(p.value == "classics" and p.polarity < 0 for p in s3.prefs)


def test_full_scenario_contradiction_and_before_after(svc):
    applied = set()
    snaps = []
    prev = None
    for i, step in enumerate(SCENARIO):
        snap = svc.run_scenario_step(i, previous_session=prev, turn_id=i + 1, applied=applied)
        snaps.append(snap)
        prev = step["session"]
        assert snap.note != "skipped_duplicate_turn"
        assert snap.recs, "expected real recommendations"
        assert all("title" in r and "score" in r for r in snap.recs)
        assert snap.candidate_count is not None and snap.candidate_count >= len(snap.recs)

    assert snaps[1].contradiction is True
    assert any(e["kind"] == "reversal" for e in snaps[1].events)
    # long-term classics still positive after contradiction (routed to session)
    L_after = snaps[1].memory_after["L"]
    assert L_after.get("tag::classics", {}).get("w", 0) > 0
    eff = snaps[1].memory_after["effective"]
    assert eff.get("tag::classics", 0) < 0  # session dislike wins for this session
    assert eff.get("tag::beat", 0) > 0

    # before/after rec comparison uses real titles
    cmp = S.compare_recs(snaps[0].recs, snaps[1].recs)
    assert cmp["rows"]
    assert cmp["rows"][0]["before_title"]
    assert cmp["rows"][0]["after_title"]
    # session-2 list should emphasize beat more than session-1
    s1_beat = sum(1 for r in snaps[0].recs if "beat" in (r.get("why") or []))
    s2_beat = sum(1 for r in snaps[1].recs if "beat" in (r.get("why") or []))
    assert s2_beat >= s1_beat
    assert s2_beat >= 3

    # session 3: classics returns to effective long-term influence (S cleared)
    L3 = snaps[2].memory_after["L"]
    assert L3.get("tag::classics", {}).get("w", 0) > 0
    s3_why = [r.get("why") or [] for r in snaps[2].recs]
    assert any("classics" in w for w in s3_why)

    # memory diff is non-empty at contradiction
    diff = S.compare_memory(snaps[1].memory_before, snaps[1].memory_after)
    assert diff["changed"] or diff["S_after"]


def test_persistence_across_service_instances(artifacts_dir, tmp_path):
    from convrec.memory import MemoryStore

    def make():
        s = DemoService(artifacts_dir=artifacts_dir, adaptive_questions=False, k=5)
        s.store = MemoryStore(tmp_path / "memory", s.cfg, s.art.sim_fn)
        s.rec.store = s.store
        return s

    a = make()
    a.reset_demo()
    a.run_scenario_step(0, turn_id=1, applied=set())
    a.end_session()
    path = a.memory_path()
    assert path.exists()
    data = json.loads(path.read_text())
    assert data["user_id"] == DEMO_USER_ID
    assert data["n_sessions"] >= 1
    assert "tag::classics" in data["L"]

    b = make()
    b.start_session()  # loads + new session → n_sessions advances, L decays but remains
    assert b.sess.memory.L.get("tag::classics", {}).get("w", 0) > 0
    assert b.sess.memory.n_sessions >= 2


def test_reset_clears_only_demo_user(artifacts_dir, tmp_path):
    from convrec.memory import MemoryStore, DualMemory

    s = DemoService(artifacts_dir=artifacts_dir, adaptive_questions=False, k=5)
    s.store = MemoryStore(tmp_path / "memory", s.cfg, s.art.sim_fn)
    s.rec.store = s.store
    # plant another user's file
    other = DualMemory("other-user", s.cfg, s.art.sim_fn)
    other.L["tag::romance"] = dict(attr="tag", value="romance", w=2.0, revised=False)
    other.n_sessions = 3
    s.store.save(other)

    s.reset_demo()
    s.run_scenario_step(0, turn_id=1, applied=set())
    s.reset_demo()
    assert not s.memory_path().exists() or s.store.load(DEMO_USER_ID).n_sessions == 1
    assert (tmp_path / "memory" / "other-user.json").exists()
    assert s.store.load("other-user").L["tag::romance"]["w"] == 2.0


def test_streamlit_rerun_does_not_double_apply(svc):
    applied = set()
    s1 = svc.run_scenario_step(0, turn_id=42, applied=applied)
    assert s1.note != "skipped_duplicate_turn"
    n_events = len(svc.sess.memory.events)
    L_w = svc.sess.memory.L.get("tag::classics", {}).get("w")
    s_dup = svc.run_scenario_step(0, turn_id=42, applied=applied)
    assert s_dup.note == "skipped_duplicate_turn"
    assert len(svc.sess.memory.events) == n_events
    assert svc.sess.memory.L.get("tag::classics", {}).get("w") == L_w


def test_trace_only_real_fields(svc):
    snap = svc.run_scenario_step(0, turn_id=1, applied=set())
    steps = D.build_trace(snap.to_dict())
    names = [s["step"] for s in steps]
    assert "extraction" in names
    assert "ranking" in names
    # scores in ranking lines come from snap.recs
    ranking = next(s for s in steps if s["step"] == "ranking")
    assert any("score=" in line for line in ranking["detail"])
    # no fabricated retrieval scores
    for s in steps:
        blob = " ".join(s.get("detail") or [])
        assert "fake" not in blob.lower()


def test_no_like_dislike_api_required():
    """ConvRec has no thumbs-up feedback API; the demo must not pretend it does."""
    import streamlit_app.demo_service as ds
    assert not hasattr(DemoService, "like")
    assert not hasattr(DemoService, "dislike")
    src = Path(ds.__file__).read_text()
    assert "thumbs" not in src.lower()
