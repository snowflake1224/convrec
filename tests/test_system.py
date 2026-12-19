import numpy as np

from convrec import data as D
from convrec.cf import ALSModel
from convrec.extractor import RuleExtractor
from convrec.memory import MemoryStore
from convrec.policy import best_attribute_question, binary_entropy
from convrec.recommender import ConvRec


def test_als_orientation_regression():
    """The original notebook fed (items x users) to implicit and silently swapped the factor matrices."""
    u = np.array([0, 0, 1, 1, 2, 2, 3])
    i = np.array([0, 1, 1, 2, 2, 3, 3])
    m = ALSModel.fit(u, i, np.full(7, 5), n_users=4, n_items=6, factors=4, iters=3)
    assert m.item_factors.shape[0] == 6 and m.user_factors.shape[0] == 4


def test_temporal_split_has_no_leakage():
    import pandas as pd
    df = pd.DataFrame(dict(user_id=["a"] * 10, work_id=list("abcdefghij"), rating=5, is_read=True,
                           ts=pd.date_range("2020", periods=10, tz="UTC")[::-1]))
    hist, hold = D.split_history_holdout(df, 0.2)
    assert hist.ts.max() <= hold.ts.min() and len(hold) == 2


def test_canon_tag_and_shelf_filter():
    assert D.canon_tag("Classic-Literature") == "classics"
    tags = D._shelf_tags([{"name": "to-read", "count": 99}, {"name": "fantasy", "count": 5}, {"name": "2014-reads", "count": 3}])
    assert tags == ["fantasy"]


def test_policy_entropy_and_question_selection():
    assert binary_entropy(0.5) == 1.0 and binary_entropy(0.0) == 0.0
    keys = [["tag::a", "tag::x"]] * 10 + [["tag::b", "tag::x"]] * 10
    q = best_attribute_question(np.linspace(1, 0.9, 20), keys, known={"tag::x"}, asked=set(), temperature=10.0)
    assert q is not None and q.value in ("a", "b") and q.eig > 0.9
    assert best_attribute_question(np.linspace(1, 0.9, 20), keys, known={"tag::x", "tag::a", "tag::b"}, asked=set()) is None


def test_recommendations_exclude_history_and_respect_negatives(art):
    u = next(iter(art.user_hist))
    rec = ConvRec(art, RuleExtractor(art.lex), adaptive_questions=False)
    s = rec.start_session(u)
    r = rec.respond(s, "I love mystery, but no Author Number5", k=10)
    hist = set(art.user_hist[u][0].tolist())
    assert r.recs and not any(x["idx"] in hist for x in r.recs)
    assert not any(x["author"] == "Author Number5" for x in r.recs)


def test_second_request_does_not_repeat_shown_books(art):
    u = next(iter(art.user_hist))
    rec = ConvRec(art, RuleExtractor(art.lex), adaptive_questions=False)
    s = rec.start_session(u)
    a = {x["idx"] for x in rec.respond(s, "something about fantasy", k=5).recs}
    b = {x["idx"] for x in rec.respond(s, "more please", k=5).recs}
    assert not (a & b)


def test_contradiction_end_to_end_two_sessions(art, tmp_path):
    u = next(iter(art.user_hist))
    rec = ConvRec(art, RuleExtractor(art.lex), store=MemoryStore(tmp_path / "m", art.cfg, art.sim_fn), adaptive_questions=True)
    s1 = rec.start_session(u)
    liked = max((k for k, e in s1.memory.L.items() if k.startswith("tag::")), key=lambda k: s1.memory.L[k]["w"])
    A = liked.split("::")[1]
    w0 = s1.memory.L[liked]["w"]
    rec.end_session(s1)
    s2 = rec.start_session(u)
    r = rec.respond(s2, f"I'm not in the mood for {A} today, I want something humor this time.")
    assert any(e.kind == "reversal" for e in r.events)
    assert s2.memory.effective()[liked] < 0
    assert abs(s2.memory.L[liked]["w"] - w0 * art.cfg.gamma) < 1e-6      # long-term only decayed, not overwritten
    rec.end_session(s2)
    s3 = rec.start_session(u)
    assert s3.memory.effective()[liked] > 0                                # taste is back in the next session


def test_question_yes_no_resolution(art):
    u = next(iter(art.user_hist))
    art.cfg.theta = 0.0
    rec = ConvRec(art, RuleExtractor(art.lex), adaptive_questions=True)
    s = rec.start_session(u)
    r = rec.respond(s, "Recommend me something")
    assert r.question is not None and r.question.kind == "attribute"
    q = r.question
    rec.respond(s, "yes please")
    assert s.memory.effective().get(f"{q.attr}::{q.value}", 0) > 0
