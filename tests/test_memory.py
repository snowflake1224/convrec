from convrec.config import Config
from convrec.extractor import Preference
from convrec.memory import DualMemory, MemoryStore


def P(value, pol=1, conf=0.8, scope="unspecified", attr="tag"):
    return Preference(attr, value, pol, conf, scope)


def mem(cfg, **kw):
    m = DualMemory("u", cfg, lambda attr, a, b: 0.9 if {a, b} == {"fantasy", "epic fantasy"} else 0.5, **kw)
    m.start_session("s1")
    m.seed({("tag", "fantasy"): 3.0, ("tag", "mystery"): 2.0})
    return m


def test_decay_applies_once_per_session(cfg):
    m = mem(cfg)
    m.start_session("s2")
    assert abs(m.L["tag::fantasy"]["w"] - 3.0 * cfg.gamma) < 1e-9
    m.start_session("s3")
    assert abs(m.L["tag::fantasy"]["w"] - 3.0 * cfg.gamma ** 2) < 1e-9


def test_reversal_goes_to_session_not_long_term(cfg):
    m = mem(cfg)
    ev = m.update([P("fantasy", -1, 0.9, "now"), P("humor", 1, 0.8, "now")])
    assert any(e.kind == "reversal" and e.new.value == "fantasy" for e in ev)
    assert m.L["tag::fantasy"]["w"] == 3.0                      # long-term taste untouched
    eff = m.effective()
    assert eff["tag::fantasy"] < 0 and eff["tag::humor"] > 0     # session statement wins now
    assert eff["tag::mystery"] < 2.0                              # other positives damped during a pivot


def test_flat_memory_overwrites_long_term(cfg):
    m = mem(cfg, flat=True)
    m.update([P("fantasy", -1, 0.9, "now")])
    assert m.L["tag::fantasy"]["w"] < 3.0 and not m.S


def test_alias_value_conflicts_via_similarity(cfg):
    m = mem(cfg)
    ev = m.update([P("epic fantasy", -1, 0.9)])
    assert ev[0].kind == "reversal" and ev[0].old_key == "tag::fantasy"


def test_pivot_to_dissimilar_new_interest(cfg):
    m = mem(cfg)
    cfg.tau = 0.6
    ev = m.update([P("humor", 1, 0.8)])
    assert ev[0].kind == "pivot" and "tag::humor" not in m.L


def test_lasting_statement_promotes_immediately(cfg):
    m = mem(cfg)
    ev = m.update([P("fantasy", -1, 0.9, "lasting")])
    assert ev[0].kind == "promoted" and m.L["tag::fantasy"]["w"] < 0


def test_repeated_contradiction_in_two_sessions_promotes(cfg):
    m = mem(cfg)
    m.update([P("fantasy", -1, 0.9)])
    assert m.L["tag::fantasy"]["w"] > 2.5
    m.start_session("s2")
    ev = m.update([P("fantasy", -1, 0.9)])
    assert ev[0].kind == "promoted" and m.L["tag::fantasy"]["w"] < 0


def test_now_scope_never_promotes(cfg):
    m = mem(cfg)
    for s in ("s2", "s3", "s4"):
        m.start_session(s)
        m.update([P("fantasy", -1, 0.9, "now")])
    assert m.L["tag::fantasy"]["w"] > 0


def test_consistent_preference_reinforces_long_term(cfg):
    m = mem(cfg)
    m.update([P("mystery", 1, 0.8)])
    assert m.L["tag::mystery"]["w"] > 2.0


def test_session_window(cfg):
    cfg.window = 3
    m = mem(cfg)
    for i in range(6):
        m.update([P(f"t{i}", 1, 0.8, "now")])
    assert len({s["turn"] for s in m.S}) == 3


def test_persistence_roundtrip(cfg, tmp_path):
    store = MemoryStore(tmp_path / "m", cfg)
    m = mem(cfg)
    m.update([P("fantasy", -1, 0.9)])
    store.save(m)
    m2 = store.load("u")
    assert m2.L == m.L and m2.pending.keys() == m.pending.keys()
    m2.start_session("s2")
    assert m2.n_sessions == 2
