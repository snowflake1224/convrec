import json

import numpy as np
import pytest

from convrec.comparative import parse_comparative, rocchio_query, numeric_spec
from convrec.extractor import LLMExtractor, RuleExtractor
from convrec.memory import DualMemory, MemoryStore
from convrec.extractor import Preference
from convrec.recommender import ConvRec


@pytest.mark.parametrize("text,attr,direction,kind", [
    ("funnier than the last one", "funny", 1, "last_shown"),
    ("Darker than that, please", "dark", 1, "last_shown"),
    ("something lighter", "light", 1, "last_shown"),
    ("a bit more hopeful", "hopeful", 1, "last_shown"),
    ("less sad than that", "sad", -1, "last_shown"),
    ("not as dark as that", "dark", -1, "last_shown"),
    ("More romantic than the last one I read", "romantic", 1, "last_liked"),
    ("make it creepier", "creepy", 1, "last_shown"),
])
def test_rule_comparatives(text, attr, direction, kind):
    c = parse_comparative(text)
    assert c and (c.attribute, c.direction, c.anchor_kind) == (attr, direction, kind)


@pytest.mark.parametrize("text", ["I'd like something more about love", "I want more fantasy", "Recommend me some poetry",
                                  "I love dark poetry", "better than that", "Not in the mood for romance today"])
def test_rule_comparative_false_positives(text):
    assert parse_comparative(text) is None


def test_rule_named_anchor_and_author(art):
    title = art.cat.title.iat[5]
    c = parse_comparative(f"I want something like {title} but shorter", art.lex)
    assert c.anchor_kind == "named" and c.anchor_title == title.lower() and c.attribute == "short"
    c = parse_comparative("more romantic than Author Number3", art.lex)
    assert c.anchor_kind == "named_author" and c.anchor_title == "author number3"


def test_numeric_spec():
    assert numeric_spec("short", 1) == ("pages", -1) and numeric_spec("short", -1) == ("pages", 1)
    assert numeric_spec("new", 1) == ("year", 1) and numeric_spec("funny", 1) is None


def test_rocchio_moves_toward_and_away():
    rng = np.random.RandomState(0)
    a, t = rng.randn(16), rng.randn(16)
    a, t = a / np.linalg.norm(a), t / np.linalg.norm(t)
    toward, away = rocchio_query(a, t, +1, 1.0), rocchio_query(a, t, -1, 1.0)
    assert toward @ t > a @ t > away @ t
    assert abs(np.linalg.norm(toward) - 1) < 1e-5
    assert np.allclose(rocchio_query(a, t, +1, 0.0), a, atol=1e-6)


def test_rule_parse_drops_attribute_keywords_but_keeps_real_prefs(art):
    it = RuleExtractor(art.lex).parse("Not fantasy today, funnier than the last one")
    assert it.comparative and it.comparative.attribute == "funny"
    assert not any(p.attr == "keyword" for p in it.prefs)
    assert any(p.value == "fantasy" and p.polarity == -1 for p in it.prefs)


def test_llm_comparative_grounding_and_fallbacks(art):
    t = art.cat.title.iat[7]
    reply = {"preferences": [], "scope": "unspecified", "contradiction_cue": False,
             "comparative": {"anchor": {"type": "named", "title": t.upper()}, "attribute": "Short", "direction": "less"}}
    it = LLMExtractor(lambda p: json.dumps(reply), art.lex).parse("whatever")
    assert it.comparative.anchor_kind == "named" and it.comparative.anchor_title == t.lower()
    assert it.comparative.direction == -1 and it.comparative.attribute == "short" and it.source == "llm"
    # a named anchor the catalog has never heard of is kept (the resolver decides) and an author-as-book is regrounded
    reply["comparative"]["anchor"] = {"type": "named", "title": "Author Number4"}
    assert LLMExtractor(lambda p: json.dumps(reply), art.lex).parse("x").comparative.anchor_kind == "named_author"
    # legacy array replies still work; the comparative then comes from the rule parser
    arr = json.dumps([{"attr": "tag", "value": "fantasy", "polarity": "like"}])
    it = LLMExtractor(lambda p: arr, art.lex).parse("darker than that")
    assert it.comparative.attribute == "dark" and it.prefs[0].value == "fantasy"
    # valid-but-empty object -> rule keywords, not counted as an error
    ex = LLMExtractor(lambda p: json.dumps({"preferences": [], "comparative": None}), art.lex)
    ex.parse("something mysterious"); assert ex.last_error is None and ex.n_fallbacks == 0


def _rec(art, **kw):
    return ConvRec(art, RuleExtractor(art.lex), None, adaptive_questions=False, **kw)


def test_anchor_resolution_last_shown_liked_named(art):
    rec = _rec(art)
    u = next(iter(art.user_hist))
    s = rec.start_session(u)
    first = rec.respond(s, "something about fantasy", k=3)
    top = first.recs[0]["idx"]
    s.excluded -= {top}                      # observe() re-excludes the anchor itself
    rec.observe(s, "funnier than the last one")
    assert s.shift and s.shift["anchor_idx"] == top and top in s.excluded and s.shift["kind"] == "rocchio"
    liked = s.hist_items[s.hist_ratings >= 4][-1]
    rec.observe(s, "more romantic than the last one I read")
    assert s.shift["anchor_idx"] == int(liked)
    title = art.cat.title.iat[9]
    rec.observe(s, f"like {title} but darker")
    assert s.shift["anchor_idx"] == 9 and "named" in s.note
    rec.observe(s, "more romantic than Author Number2")
    assert s.shift["anchor_idx"] is None and "books by" in s.shift["anchor_label"]


def test_comparative_without_any_anchor_degrades_to_keyword(art):
    rec = _rec(art)
    s = rec.start_session("brand-new-user")
    prefs, _ = rec.observe(s, "funnier than the last one")
    assert s.shift is None and "don't know which book" in s.note
    assert any(p.attr == "keyword" and p.value == "funny" for p in prefs)
    assert rec.respond(s, "darker than that", k=3).recs          # still answers


def test_comparative_changes_ranking_and_feeds_features(art):
    rec = _rec(art)
    u = next(iter(art.user_hist))
    s0 = rec.start_session(u)
    s0.last_recs = [3]
    base = rec.rank(s0, 10, mark_shown=False)[0]
    s1 = rec.start_session(u)
    s1.last_recs = [3]
    rec.observe(s1, "funnier than the last one")
    r = rec.respond(s1, "funnier than that", k=10)
    assert r.note.startswith("Comparative") and r.intent.comparative.attribute == "funny"
    assert [x["idx"] for x in r.recs] != list(map(int, base))
    c, F, _ = rec.features(s1)
    assert F.shape[0] == len(c) > 0 and np.isfinite(F).all()


def test_numeric_comparative_filters_by_pages(art):
    art.cat["num_pages"] = np.arange(len(art.cat), dtype=float) * 10 + 100     # book i has 100+10i pages
    rec = _rec(art)
    u = next(iter(art.user_hist))
    s = rec.start_session(u)
    anchor = 30
    s.last_recs = [anchor]
    r = rec.respond(s, "shorter than the last one", k=10)
    assert s.shift["kind"] == "numeric" and r.recs
    assert all(art.cat.num_pages.iat[x["idx"]] <= art.cat.num_pages.iat[anchor] * 0.85 + 1e-6 for x in r.recs)
    s2 = rec.start_session(u)
    anchor = 10
    s2.last_recs = [anchor]
    r2 = rec.respond(s2, "longer than the last one", k=5)
    assert all(art.cat.num_pages.iat[x["idx"]] >= art.cat.num_pages.iat[anchor] * 1.15 - 1e-6 for x in r2.recs)


def test_cue_widens_the_pivot_test(cfg):
    sim = lambda attr, a, b: 0.40            # below tau + margin (0.45) but above tau (0.35)
    def fresh():
        m = DualMemory("u", cfg, sim)
        m.start_session("s1")
        m.seed({("tag", "fantasy"): 3.0, ("tag", "mystery"): 2.0})
        return m
    p = Preference("tag", "humor", 1, 0.8, "unspecified")
    assert not any(e.kind == "pivot" for e in fresh().update([p]))
    assert any(e.kind == "pivot" for e in fresh().update([p], cue=True))


def test_two_session_persistence_across_fresh_objects(art, tmp_path):
    """The chat command builds new objects per process; this is the same flow without the subprocess."""
    root = tmp_path / "memory"
    titles = [art.cat.title.iat[i] for i in (0, 1, 2)]
    rec1 = ConvRec(art, RuleExtractor(art.lex), None, store=MemoryStore(root, art.cfg, art.sim_fn), adaptive_questions=False)
    s1 = rec1.start_session("me", liked_titles=titles)
    top = rec1.respond(s1, "I love mystery", k=3).recs[0]["idx"]
    rec1.end_session(s1)
    del rec1, s1

    rec2 = ConvRec(art, RuleExtractor(art.lex), None, store=MemoryStore(root, art.cfg, art.sim_fn), adaptive_questions=False)
    s2 = rec2.start_session("me")                                     # no liked_titles this time
    assert s2.memory.n_sessions == 2 and s2.memory.L                  # memory reloaded and decayed once
    assert len(s2.hist_items) == 3 and s2.last_recs[0] == top         # liked books and last shown survived
    rec2.observe(s2, "funnier than the last one")
    assert s2.shift and s2.shift["anchor_idx"] == top
