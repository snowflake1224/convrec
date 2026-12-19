"""Generate convrec_colab.ipynb (run: python scripts/make_notebook.py [out_path])."""
import sys
from pathlib import Path

import nbformat as nbf

MD, CODE = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(MD("""# convrec: conversational book recommender (Colab demo)

One notebook, top to bottom: install, get the code, get the Goodreads poetry subset, build and train, a scripted
two-session contradiction demo (rule extractor, and the LLM extractor if you add a key), comparative requests
("funnier than the last one"), a small simulated-user evaluation, and an interactive chat.

**Runtime:** CPU is enough (a GPU only speeds up the one-off embedding step). First run: expect roughly 25 to 30 minutes
on a 4-core CPU including the ~250 MB download (that is what the local test run took; Colab's speed is not measured). After a run the build is saved to Drive (if mounted) and later runs reuse it.

**LLM key (optional):** in Colab open the key icon (Secrets), add `CONVREC_LLM_API_KEY` (optionally also
`CONVREC_LLM_PROVIDER` = `openai` or `anthropic`, `CONVREC_LLM_MODEL`, `CONVREC_LLM_BASE_URL`) and switch on Notebook access.
The key is read with `google.colab.userdata`, kept only in this process's environment, and never printed or written to a file.
Without a key everything runs with the rule extractor.

**What was and was not verified before you got this file** is listed in `README.md` and `LIMITATIONS.md`. In short:
the notebook was executed end to end on a Linux VM with the rule extractor and a stub LLM. A live LLM call and the actual
Colab runtime were not tested, and results are from simulated users."""))

cells.append(MD("## 1. Install dependencies\n`hnswlib` compiles from source, so the build tools are installed first (Colab only; locally this is skipped)."))
cells.append(CODE('''import os, subprocess, sys

try:
    import google.colab  # noqa: F401
    IN_COLAB = True
except ImportError:
    IN_COLAB = False
print("Running in Colab:", IN_COLAB)

def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-2000:])
    return r.returncode

if IN_COLAB:
    sh("apt-get -qq update && apt-get -qq install -y build-essential python3-dev")
if os.environ.get("CONVREC_NB_SKIP_PIP") != "1":
    rc = sh(f'"{sys.executable}" -m pip install -q hnswlib implicit lightgbm sentence-transformers pyarrow '
            'scikit-learn scipy pandas numpy joblib')
    print("pip install exit code:", rc)
try:
    import hnswlib, lightgbm, implicit, sentence_transformers  # noqa: F401
    print("dependencies import OK")
except ImportError as e:
    print("MISSING:", e, "\\nIf hnswlib failed to build you need a C++ compiler and python3-dev "
          "(Colab: the apt line above; Debian/Ubuntu: sudo apt install build-essential python3-dev).")'''))

cells.append(MD("""## 2. Get the code
Looks for `convrec.zip` next to the notebook, in `/content`, in Drive (`MyDrive/convrec.zip` or
`MyDrive/new_project_recsys/convrec.zip`), and otherwise (Colab) asks you to upload it with the file picker. If the `convrec`
package is already importable (for example you installed it), that is used instead."""))
cells.append(CODE('''import importlib, sys, zipfile
from pathlib import Path

ZIP_NAMES = ["convrec.zip"]
SEARCH = [Path.cwd(), Path("/content"), Path("/content/drive/MyDrive"), Path("/content/drive/MyDrive/new_project_recsys")]
EXTRACT_TO = Path("/content/convrec_src") if IN_COLAB else Path("convrec_src")

try:
    import convrec
    CODE_SOURCE = f"already importable ({convrec.__file__})"
except ImportError:
    zip_path = next((d / n for d in SEARCH for n in ZIP_NAMES if (d / n).exists()), None)
    if zip_path is None and IN_COLAB:
        from google.colab import files
        print("Upload convrec.zip ...")
        up = files.upload()
        zip_path = Path(next(iter(up)))
    if zip_path is None:
        raise FileNotFoundError("convrec.zip not found. Put it next to this notebook, in /content, or in Drive.")
    EXTRACT_TO.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(EXTRACT_TO)
    sys.path.insert(0, str(EXTRACT_TO.resolve()))
    importlib.invalidate_caches()
    import convrec
    CODE_SOURCE = f"unzipped {zip_path} -> {EXTRACT_TO.resolve()}"
print("code source:", CODE_SOURCE)
print("convrec", convrec.__version__, "from", Path(convrec.__file__).parent)'''))

cells.append(MD("## 3. Google Drive and the optional LLM key"))
cells.append(CODE('''from convrec import llm

if IN_COLAB:
    from google.colab import drive
    try:
        drive.mount("/content/drive")
    except Exception as e:  # noqa: BLE001
        print("Drive not mounted (continuing without it):", type(e).__name__)
llm.load_colab_secrets()           # copies Colab Secrets into this process's environment; prints nothing, returns {} outside Colab
HAVE_KEY = llm.have_key()
print("LLM key available:", HAVE_KEY, "| provider:", llm.detect_provider() if HAVE_KEY else "-")
if not HAVE_KEY:
    print("No CONVREC_LLM_API_KEY: the LLM cells below will use a clearly labelled stub or be skipped; the rule extractor is used.")'''))

cells.append(MD("""## 4. Data source
Three modes, and the output says which one was used:

* `drive-artifacts`: `MyDrive/new_project_recsys/data/convrec_work/` already holds a finished convrec build (saved by a previous run of this notebook).
* `drive-raw`: `MyDrive/new_project_recsys/data/raw/` holds the Goodreads `.json.gz` files; they are used in place.
* `download`: fetch the poetry subset from the UCSD Goodreads page (the same files the build pipeline reads).

The processed files of the original RecSys notebook (`.../data/new_method`) are listed if present but not reused: they have no author names, tags or timestamps."""))
cells.append(CODE('''from convrec import fetch

GENRES = ("poetry",)
ROOT = Path("/content") if IN_COLAB else Path("nb_run")
src = fetch.resolve_data_source(GENRES, local_raw=str(ROOT / "data" / "raw"), local_work=str(ROOT / "work"))
if src["mode"] == "download":
    fetch.download_goodreads(src["raw_dir"], GENRES)
elif src["mode"] == "drive-artifacts":
    fetch.restore_from_drive(src["drive_work"], src["work_dir"])
print("\\n>>> DATA SOURCE USED:", src["mode"])'''))

cells.append(MD("## 5. Build the catalog, embeddings, hybrid index and ALS\nALS is fit on users x items (the original notebook passed items x users, which swapped the factor matrices); the next cell checks the shapes."))
cells.append(CODE('''from convrec import Config, Artifacts

WORK = Path(src["work_dir"])
if fetch.have_artifacts(WORK):
    cfg = Config.load(WORK / "config.json"); cfg.work_dir = str(WORK)
    art = Artifacts.load(cfg)
    print("reusing the build found in", WORK)
else:
    cfg = Config(raw_dir=src["raw_dir"], work_dir=str(WORK), genres=GENRES)
    art = Artifacts.build(cfg)
print(f"{art.n:,} works | {art.hist.user_id.nunique():,} users | tau_eff={cfg.tau_eff:.3f}")

n_f = art.als.item_factors.shape
assert n_f[0] == art.n, "ALS item factors must be (works x factors)"
print("ALS item factors (works x factors):", n_f, "- orientation OK")'''))

cells.append(MD("## 6. Train the LambdaRank reranker\nThe reranker is trained on simulated sessions built from real histories (ordinary requests, contradiction pivots and comparative requests). `N_TRAIN` users: more is better but slower."))
cells.append(CODE('''from convrec.ranker import Ranker
from convrec.train import train_ranker

N_TRAIN, N_VAL, FORCE_TRAIN = 3000, 500, False
if fetch.have_ranker(WORK) and not FORCE_TRAIN:
    ranker = Ranker.load(cfg.path("ranker"))
    print("reusing trained reranker:", ranker.meta.get("best_iteration"), "iterations")
else:
    ranker = train_ranker(art, n_train=N_TRAIN, n_val=N_VAL)

SAVE_TO_DRIVE = True
if IN_COLAB and SAVE_TO_DRIVE and Path("/content/drive/MyDrive").exists() and src["mode"] != "drive-artifacts":
    fetch.persist_to_drive(WORK, src["drive_work"])'''))

cells.append(MD("""## 7. Scripted two-session contradiction demo (rule extractor)
A real user from the data has a dominant liked tag A and a later-liked tag B. Session 1 is an ordinary request. In session 2
they say they are not in the mood for A today and want B; the system routes this to the session only and keeps A in long-term memory.
Sessions 4 and 5 repeat the pivot in a second distinct session, which promotes it into long-term memory."""))
cells.append(CODE('''from convrec.demo import run_demo
from convrec.extractor import RuleExtractor

DEMO_USER = None   # None = pick the first suitable test user
run_demo(art, ranker, DEMO_USER, RuleExtractor(art.lex))'''))

cells.append(MD("""## 8. LLM extractor
**8a. Live LLM** (runs only if a key is in Colab Secrets). **8b. Stub** (always runs): a canned model reply, to show the structured
intent (want/avoid values, scope, contradiction cue, comparative anchor/attribute/direction) and how it is grounded against the
catalog. 8b does *not* test any real model."""))
cells.append(CODE('''from convrec.extractor import build_extractor

if HAVE_KEY:
    llm_ex = build_extractor("llm", art.lex)
    print("LIVE LLM extractor, provider:", llm.detect_provider())
    for u in ["Usually I love classics but for a change I want something funny, just for tonight.",
              "Funnier than the last one, please.", "Like Leaves of Grass but shorter"]:
        it = llm_ex.parse(u)
        print("\\n>", u, "\\n  source:", it.source, "| scope:", it.scope, "| cue:", it.contradiction_cue)
        print("  prefs:", [(p.attr, p.value, p.polarity, p.scope) for p in it.prefs])
        print("  comparative:", it.comparative)
    print("\\nfallbacks to rules:", llm_ex.n_fallbacks, "| last error:", llm_ex.last_error)
    run_demo(art, ranker, DEMO_USER, llm_ex)
else:
    print("8a skipped: no CONVREC_LLM_API_KEY in Colab Secrets.")'''))
cells.append(CODE('''import json
from convrec.extractor import LLMExtractor

CANNED = {   # utterance -> what a good model would return (STUB, not a real model)
    "Usually I love classics but for a change I want something funny, just for tonight.": {
        "preferences": [{"attr": "tag", "value": "Humor", "polarity": "like", "confidence": 0.85, "scope": "now"}],
        "scope": "now", "contradiction_cue": True, "comparative": None},
    "Funnier than the last one, please.": {
        "preferences": [], "scope": "unspecified", "contradiction_cue": False,
        "comparative": {"anchor": {"type": "last_shown", "title": None}, "attribute": "funny", "direction": "more"}},
    "Like the Odyssey but a lot shorter": {
        "preferences": [], "scope": "unspecified", "contradiction_cue": False,
        "comparative": {"anchor": {"type": "named", "title": "the odyssey"}, "attribute": "short", "direction": "more"}},
}
stub = LLMExtractor(lambda prompt: json.dumps(CANNED[prompt.rsplit("Message:", 1)[1].rsplit("\\nJSON:", 1)[0].strip()]), art.lex)
print("STUB LLM (canned replies, not a real model)")
for u in CANNED:
    it = stub.parse(u)
    print("\\n>", u, "\\n  scope:", it.scope, "| contradiction cue:", it.contradiction_cue)
    print("  prefs:", [(p.attr, p.value, p.polarity, p.scope) for p in it.prefs])
    print("  comparative:", it.comparative)'''))

cells.append(MD("""## 9. Comparative requests
"Funnier than the last one", "darker than that", "like X but shorter". The anchor is the last book shown, the last one you liked, or one you
name. The anchor embedding is moved toward (or away from) the attribute embedding (Rocchio) and the result feeds the reranker. Length and
publication year are numeric constraints relative to the anchor."""))
cells.append(CODE('''from convrec.chat import chat_loop
from convrec.recommender import ConvRec

liked = art.cat.sort_values("ratings_count", ascending=False).title.head(3).tolist()
rec = ConvRec(art, RuleExtractor(art.lex), ranker, adaptive_questions=False)
sess = rec.start_session("comparative-demo", liked_titles=liked)
print("User likes:", liked, "\\n")
_ = chat_loop(rec, sess, script=["I'd like something about humor", "funnier than the last one", "darker than that",
                             "shorter than the last one", "like " + liked[0] + " but more romantic"], k=4)'''))

cells.append(MD("## 10. Small simulated-user evaluation\nSimulated users, a few hundred test users: it takes a few minutes. The tables are the same ones `convrec eval` writes; see `results.md` for the larger run and the caveats."))
cells.append(CODE('''import numpy as np
from convrec import evaluate as E
from convrec import comparative_eval as C

N_EVAL = 120
users = E.eligible_users(art, 4000)
res = dict(meta=dict(n_users=N_EVAL, n_catalog=art.n, k=E.K))
res["standardA"] = E.summarize(E.eval_standard(art, ranker, users[:N_EVAL], "A"))
r, ev, n = E.eval_pivot(art, ranker, users[:N_EVAL], "A", use_ranker=True)
res["pivot"] = {"A_ltr": dict(n=n, res={k: {m: E.boot_ci(v) for m, v in d.items()} for k, d in r.items()},
                              events={k: (float(np.nanmean(v)), len(v)) for k, v in ev.items()})}
fp, nfp = E.eval_false_positive(art, users[:N_EVAL])
res["pivot"]["false_positive"] = dict(fp=fp, n=nfp)
res["comparative"] = E.run_comparative(art, ranker, users)
print(E.format_report(res))'''))

cells.append(MD("""## 11. Chat
Interactive in Colab: type a request, empty line or `quit` to leave. Try: `I like Rumi`, `not in the mood for love today`, `funnier than the last one`,
`shorter than that`, `like <a title> but darker`. Memory is saved to disk when you leave, so running this cell again continues the same user
(`CHAT_USER`). Outside Colab (for example when the notebook is executed non-interactively) the cell replays a fixed script instead and says so."""))
cells.append(CODE('''from convrec.memory import MemoryStore

CHAT_USER = "colab-user"
LIKED_TITLES = liked           # used only the first time this user chats
INTERACTIVE = IN_COLAB or os.environ.get("CONVREC_NB_INTERACTIVE") == "1"
extractor = build_extractor("auto", art.lex)       # LLM if a key is present, else rules
rec = ConvRec(art, extractor, ranker, store=MemoryStore(WORK / "memory", cfg, art.sim_fn))
sess = rec.start_session(CHAT_USER, liked_titles=LIKED_TITLES)
print(f"chat as {CHAT_USER!r}: session {sess.memory.n_sessions}, extractor = {extractor.name}")
if sess.memory.L:
    print("I remember:", ", ".join(k.split("::")[1] for k, e in sess.memory.L.items() if e["w"] > 0.3))
try:
    if INTERACTIVE:
        chat_loop(rec, sess)
    else:
        print("[non-interactive run: replaying a fixed script instead of reading input]")
        chat_loop(rec, sess, script=["I'd like something about humor", "funnier than the last one", "quit"])
finally:
    rec.end_session(sess)
print("memory saved to", WORK / "memory")'''))

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
               "language_info": {"name": "python"}, "colab": {"provenance": []}}
out = Path(sys.argv[1] if len(sys.argv) > 1 else "convrec_colab.ipynb")
nbf.write(nb, out)
print("wrote", out)
