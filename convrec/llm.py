"""LLM transports for `LLMExtractor`: OpenAI-compatible chat-completions and Anthropic messages, plain `urllib`
(no SDK), configured through CONVREC_LLM_* environment variables.

    CONVREC_LLM_PROVIDER   openai | anthropic | auto (default auto)
    CONVREC_LLM_API_KEY    secret; never logged, never written to disk by this package
    CONVREC_LLM_BASE_URL   optional; default https://api.openai.com/v1 or https://api.anthropic.com
    CONVREC_LLM_MODEL      optional; defaults below

In Google Colab keep the key in Colab Secrets (key icon in the sidebar) and call `load_colab_secrets()`; it copies the
secret into `os.environ` for this process only and prints nothing.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Callable, Optional

ENV_NAMES = ("CONVREC_LLM_PROVIDER", "CONVREC_LLM_API_KEY", "CONVREC_LLM_BASE_URL", "CONVREC_LLM_MODEL")
DEFAULT_MODELS = {"openai": "gpt-4o-mini", "anthropic": "claude-3-5-haiku-latest"}
ANTHROPIC_VERSION = "2023-06-01"


def get_api_key() -> str:
    return os.environ.get("CONVREC_LLM_API_KEY") or ""


def have_key() -> bool:
    return bool(get_api_key())


def redact(text: str, *secrets: str) -> str:
    """Remove any secret value from a string before it is stored in `last_error` or printed."""
    out = str(text)
    for s in secrets or (get_api_key(),):
        if s and len(s) >= 6:
            out = out.replace(s, "[REDACTED]")
    return out


def load_colab_secrets(names=ENV_NAMES, required=("CONVREC_LLM_API_KEY",), quiet=True) -> dict:
    """Copy Colab Secrets into os.environ. Returns {name: bool_found}; values are never returned or printed.
    Outside Colab (no google.colab) it does nothing and returns {}."""
    try:
        from google.colab import userdata  # type: ignore
    except Exception:  # noqa: BLE001
        return {}
    found = {}
    for n in names:
        try:
            v = userdata.get(n)
        except Exception:  # noqa: BLE001 - SecretNotFoundError / NotebookAccessError
            v = None
        if v:
            os.environ[n] = v
        found[n] = bool(v)
    if not quiet:
        print("Colab secrets found:", {k: v for k, v in found.items()})
    return found


def detect_provider(provider: Optional[str] = None, base_url: Optional[str] = None, model: Optional[str] = None,
                    api_key: Optional[str] = None) -> str:
    p = (provider or os.environ.get("CONVREC_LLM_PROVIDER") or "auto").lower()
    if p in ("openai", "anthropic"):
        return p
    base = (base_url or os.environ.get("CONVREC_LLM_BASE_URL") or "").lower()
    mdl = (model or os.environ.get("CONVREC_LLM_MODEL") or "").lower()
    key = api_key or get_api_key()
    if "anthropic" in base or mdl.startswith("claude") or key.startswith("sk-ant-"):
        return "anthropic"
    return "openai"


def _post(url: str, headers: dict, body: dict, timeout: float, secrets=()) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        snippet = ""
        try:
            snippet = e.read().decode("utf-8", "replace")[:200]
        except Exception:  # noqa: BLE001
            pass
        raise RuntimeError(redact(f"HTTP {e.code} from {url}: {snippet}", *secrets)) from None
    except urllib.error.URLError as e:
        raise RuntimeError(redact(f"cannot reach {url}: {e.reason}", *secrets)) from None


def openai_compatible_complete(base_url: Optional[str] = None, api_key: Optional[str] = None,
                               model: Optional[str] = None, timeout: float = 30.0) -> Callable[[str], str]:
    """complete(prompt)->str for any OpenAI-compatible /chat/completions endpoint."""
    base_url = (base_url or os.environ.get("CONVREC_LLM_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
    key = api_key or get_api_key() or os.environ.get("OPENAI_API_KEY") or ""
    model = model or os.environ.get("CONVREC_LLM_MODEL") or DEFAULT_MODELS["openai"]

    def complete(prompt: str) -> str:
        out = _post(base_url + "/chat/completions", {"Authorization": f"Bearer {key}"},
                    {"model": model, "temperature": 0, "messages": [{"role": "user", "content": prompt}]},
                    timeout, (key,))
        return out["choices"][0]["message"]["content"]
    return complete


def anthropic_complete(base_url: Optional[str] = None, api_key: Optional[str] = None,
                       model: Optional[str] = None, timeout: float = 30.0, max_tokens: int = 700) -> Callable[[str], str]:
    """complete(prompt)->str for the Anthropic Messages API (POST {base}/v1/messages)."""
    base = (base_url or os.environ.get("CONVREC_LLM_BASE_URL") or "https://api.anthropic.com").rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    key = api_key or get_api_key() or os.environ.get("ANTHROPIC_API_KEY") or ""
    model = model or os.environ.get("CONVREC_LLM_MODEL") or DEFAULT_MODELS["anthropic"]

    def complete(prompt: str) -> str:
        out = _post(base + "/v1/messages", {"x-api-key": key, "anthropic-version": ANTHROPIC_VERSION},
                    {"model": model, "max_tokens": max_tokens, "temperature": 0,
                     "messages": [{"role": "user", "content": prompt}]}, timeout, (key,))
        return "".join(b.get("text", "") for b in out["content"] if b.get("type") == "text")
    return complete


def make_complete(provider: Optional[str] = None, **kw) -> Callable[[str], str]:
    """Build a `complete` callable from CONVREC_LLM_* (or explicit arguments)."""
    p = detect_provider(provider, kw.get("base_url"), kw.get("model"), kw.get("api_key"))
    return (anthropic_complete if p == "anthropic" else openai_compatible_complete)(**kw)
