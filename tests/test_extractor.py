import json

from convrec.extractor import LLMExtractor, RuleExtractor, build_extractor


def vals(prefs):
    return {(p.attr, p.value): p.polarity for p in prefs if p.attr != "keyword"}


def test_rule_polarity_lists_and_scope(art):
    ex = RuleExtractor(art.lex)
    g = vals(ex.extract("I love fantasy and mystery, but not romance"))
    assert g[("tag", "fantasy")] == 1 and g[("tag", "mystery")] == 1 and g[("tag", "romance")] == -1
    g = vals(ex.extract("I don't like history or philosophy"))
    assert g[("tag", "history")] == -1 and g[("tag", "philosophy")] == -1


def test_rule_not_in_the_mood_then_want(art):
    ps = RuleExtractor(art.lex).extract("Not in the mood for fantasy today, I want something humor this time")
    g = vals(ps)
    assert g[("tag", "fantasy")] == -1 and g[("tag", "humor")] == 1
    assert all(p.scope == "now" for p in ps if p.attr == "tag")


def test_rule_instead_of_and_author(art):
    g = vals(RuleExtractor(art.lex).extract("Give me romance instead of Author Number3"))
    assert g[("tag", "romance")] == 1 and g[("author", "author number3")] == -1


def test_rule_lasting_scope(art):
    ps = RuleExtractor(art.lex).extract("I no longer enjoy romance")
    assert ps[0].polarity == -1 and ps[0].scope == "lasting"


def good_llm(prompt):
    assert "Known tags" in prompt and "JSON" in prompt
    return "Sure!\n```json\n" + json.dumps([
        {"attr": "tag", "value": "Fantasy", "polarity": "dislike", "confidence": 0.9, "scope": "now"},
        {"attr": "author", "value": "author numbr3", "polarity": "like", "confidence": 0.8},   # typo -> fuzzy grounded
        {"attr": "tag", "value": "gothic", "polarity": "like", "confidence": 0.7},             # unknown tag -> keyword
        {"attr": "bogus", "value": "x"}]) + "\n```"


def test_llm_extractor_grounds_and_validates(art):
    ex = LLMExtractor(good_llm, art.lex)
    ps = ex.extract("whatever")
    g = {(p.attr, p.value): p for p in ps}
    assert g[("tag", "fantasy")].polarity == -1 and g[("tag", "fantasy")].scope == "now"
    assert ("author", "author number3") in g
    assert ("keyword", "gothic") in g
    assert all(p.attr != "bogus" for p in ps) and ex.last_error is None


def test_llm_extractor_falls_back_on_garbage_and_errors(art):
    ex = LLMExtractor(lambda p: "I cannot do that", art.lex)
    ps = ex.extract("I love fantasy")
    assert vals(ps)[("tag", "fantasy")] == 1 and ex.n_fallbacks == 1 and "ValueError" in ex.last_error

    def boom(p):
        raise TimeoutError("network down")
    ex = LLMExtractor(boom, art.lex)
    assert vals(ex.extract("no romance please"))[("tag", "romance")] == -1
    assert "TimeoutError" in ex.last_error


def test_build_extractor_auto_without_key(art, monkeypatch):
    for k in ("CONVREC_LLM_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    assert build_extractor("auto", art.lex).name == "rule"
    assert build_extractor("auto", art.lex, complete=good_llm).name == "llm"
