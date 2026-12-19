"""LLM transports tested against a local fake HTTP server (no network, no real key) and a fake Colab module."""
import json
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from convrec import llm
from convrec.extractor import LLMExtractor, build_extractor
from convrec.memory import MemoryStore

SECRET = "sk-test-SECRET-1234567890"
STRUCTURED = {"preferences": [{"attr": "tag", "value": "Fantasy", "polarity": "dislike", "confidence": 0.9, "scope": "now"},
                              {"attr": "tag", "value": "humor", "polarity": "like", "confidence": 0.8}],
              "scope": "now", "contradiction_cue": True,
              "comparative": {"anchor": {"type": "last_shown", "title": None}, "attribute": "funny", "direction": "more"}}


class Fake(BaseHTTPRequestHandler):
    seen = []

    def log_message(self, *a):  # keep pytest output clean
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Fake.seen.append((self.path, dict(self.headers), body))
        if self.headers.get("x-api-key") == "bad" or self.headers.get("Authorization") == "Bearer bad":
            self.send_response(401)
            self.end_headers()
            self.wfile.write(b'{"error":"invalid key bad"}')
            return
        text = json.dumps(STRUCTURED)
        out = ({"content": [{"type": "text", "text": "Here you go:\n" + text}]} if self.path.endswith("/v1/messages")
               else {"choices": [{"message": {"content": text}}]})
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(out).encode())


@pytest.fixture()
def server():
    Fake.seen = []
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_openai_compatible_request_shape_and_structured_intent(art, server, monkeypatch):
    monkeypatch.setenv("CONVREC_LLM_API_KEY", SECRET)
    monkeypatch.setenv("CONVREC_LLM_BASE_URL", server + "/v1")
    monkeypatch.setenv("CONVREC_LLM_MODEL", "my-model")
    monkeypatch.delenv("CONVREC_LLM_PROVIDER", raising=False)
    ex = build_extractor("llm", art.lex)
    it = ex.parse("not fantasy today, something funnier than the last one")
    path, headers, body = Fake.seen[0]
    headers = {k.lower(): v for k, v in headers.items()}
    assert path == "/v1/chat/completions" and headers["authorization"] == f"Bearer {SECRET}"
    assert body["model"] == "my-model" and "Known tags" in body["messages"][0]["content"]
    assert ex.last_error is None and it.source == "llm" and it.contradiction_cue and it.scope == "now"
    g = {(p.attr, p.value): p for p in it.prefs}
    assert g[("tag", "fantasy")].polarity == -1 and g[("tag", "fantasy")].scope == "now"
    assert it.comparative.attribute == "funny" and it.comparative.direction == 1 and it.comparative.anchor_kind == "last_shown"


def test_anthropic_request_shape(art, server, monkeypatch):
    monkeypatch.setenv("CONVREC_LLM_API_KEY", SECRET)
    monkeypatch.setenv("CONVREC_LLM_BASE_URL", server)
    monkeypatch.setenv("CONVREC_LLM_PROVIDER", "anthropic")
    ex = build_extractor("llm", art.lex)
    it = ex.parse("funnier please")
    path, headers, body = Fake.seen[0]
    headers = {k.lower(): v for k, v in headers.items()}
    assert path == "/v1/messages" and headers["x-api-key"] == SECRET and headers["anthropic-version"] == "2023-06-01"
    assert "authorization" not in headers and body["max_tokens"] > 0 and body["messages"][0]["role"] == "user"
    assert ex.last_error is None and it.comparative.attribute == "funny"


def test_provider_detection(monkeypatch):
    for k in llm.ENV_NAMES:
        monkeypatch.delenv(k, raising=False)
    assert llm.detect_provider() == "openai"
    assert llm.detect_provider(model="claude-3-5-haiku-latest") == "anthropic"
    assert llm.detect_provider(base_url="https://api.anthropic.com") == "anthropic"
    monkeypatch.setenv("CONVREC_LLM_API_KEY", "sk-ant-abc123456")
    assert llm.detect_provider() == "anthropic"
    monkeypatch.setenv("CONVREC_LLM_PROVIDER", "openai")
    assert llm.detect_provider() == "openai"


def test_http_error_falls_back_and_never_leaks_the_key(art, server, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("CONVREC_LLM_API_KEY", "bad")
    monkeypatch.setenv("CONVREC_LLM_BASE_URL", server + "/v1")
    ex = LLMExtractor(llm.make_complete(), art.lex)
    it = ex.parse("I love fantasy")
    assert it.source == "rule" and ex.n_fallbacks == 1 and "401" in ex.last_error
    # a secret that does appear in an error body is redacted before it is stored
    assert llm.redact("boom sk-test-SECRET-1234567890 boom", SECRET) == "boom [REDACTED] boom"
    monkeypatch.setenv("CONVREC_LLM_API_KEY", SECRET)
    boom = LLMExtractor(lambda p: (_ for _ in ()).throw(RuntimeError(f"upstream said {SECRET}")), art.lex)
    boom.parse("hi")
    assert SECRET not in boom.last_error and "[REDACTED]" in boom.last_error


def test_secret_never_written_or_printed(art, server, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("CONVREC_LLM_API_KEY", SECRET)
    monkeypatch.setenv("CONVREC_LLM_BASE_URL", server + "/v1")
    from convrec.recommender import ConvRec
    store = MemoryStore(tmp_path / "mem", art.cfg, art.sim_fn)
    rec = ConvRec(art, build_extractor("llm", art.lex), None, store=store, adaptive_questions=False)
    s = rec.start_session("someone")
    rec.respond(s, "not fantasy today, something funnier than the last one", k=3)
    rec.end_session(s)
    art.cfg.work_dir = str(tmp_path / "cfgdir")
    art.cfg.save()
    out = capsys.readouterr()
    assert SECRET not in out.out + out.err
    for p in tmp_path.rglob("*"):
        if p.is_file():
            assert SECRET.encode() not in p.read_bytes(), p


def test_colab_secrets_load_without_printing(monkeypatch, capsys):
    for k in llm.ENV_NAMES:
        monkeypatch.delenv(k, raising=False)
    google, colab, userdata = types.ModuleType("google"), types.ModuleType("google.colab"), types.ModuleType("google.colab.userdata")
    store = {"CONVREC_LLM_API_KEY": SECRET, "CONVREC_LLM_MODEL": "claude-3-5-haiku-latest"}

    def get(name):
        if name not in store:
            raise KeyError(name)
        return store[name]
    userdata.get, colab.userdata, google.colab = get, userdata, colab
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    monkeypatch.setitem(sys.modules, "google.colab.userdata", userdata)
    found = llm.load_colab_secrets()
    assert found["CONVREC_LLM_API_KEY"] and found["CONVREC_LLM_MODEL"] and not found["CONVREC_LLM_BASE_URL"]
    assert llm.have_key() and llm.detect_provider() == "anthropic"
    assert SECRET not in capsys.readouterr().out
    assert SECRET not in json.dumps(found)


def test_load_colab_secrets_is_a_noop_outside_colab(monkeypatch):
    monkeypatch.setitem(sys.modules, "google.colab", None)   # makes `from google.colab import userdata` raise ImportError
    assert llm.load_colab_secrets() == {}
