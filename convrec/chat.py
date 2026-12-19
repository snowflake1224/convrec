"""Interactive / scripted chat loop shared by `convrec chat` and the Colab notebook."""
from __future__ import annotations

from typing import Callable, Iterable, Optional


def show_response(r, n=5, out: Callable[[str], None] = print):
    for line in r.explanation:
        out(f"  (memory) {line}")
    if r.note:
        out(f"  (comparative) {r.note}")
    for i, x in enumerate(r.recs[:n], 1):
        out(f"  {i}. {x['title'][:70]} - {x['author']}  [{', '.join(x['why'])}]")
    if r.question:
        out("bot> " + r.question.text)


def chat_loop(rec, sess, read: Optional[Callable[[str], str]] = None, script: Optional[Iterable[str]] = None, k: int = 5,
              out: Callable[[str], None] = print):
    """Run turns until an empty line, 'quit' or EOF. `script` replays fixed utterances (non-interactive demo);
    otherwise `read` (default `input`) is used."""
    it = iter(script) if script is not None else None
    read = read or input
    turns = 0
    while True:
        try:
            text = next(it, None) if it is not None else read("you> ")
        except EOFError:
            break
        if text is None:
            break
        text = text.strip()
        if it is not None and text:
            out(f"you> {text}")
        if not text or text.lower() in ("quit", "exit"):
            break
        show_response(rec.respond(sess, text, k=k), k, out)
        turns += 1
    return turns
