# convrec - conversational book recommender with dual memory

A runnable package that implements, on real Goodreads data, the ideas in the CADM manuscript: a **pluggable LLM
preference extractor** (structured intent, catalog-grounded, rule fallback), **dual memory** (long-term `M^L` with
decay, session buffer `M^S`), **contradiction handling** (a statement that opposes long-term taste is routed to the
session instead of overwriting it, and only becomes lasting if the user says so or repeats it in later sessions),
**comparative requests** ("funnier than the last one", "like X but shorter"), **hybrid retrieval** (BGE-small HNSW +
TF-IDF, 0.6/0.4), **ALS** collaborative filtering and a **LightGBM LambdaRank** reranker, plus an information-gain
**clarifying-question policy**. It is a re-implementation, not the original notebook (see "Differences" below), and it
does **not** reproduce the manuscript's CADM numbers. All evaluation uses simulated users; see `results.md` and
`LIMITATIONS.md` before quoting a number.

## Colab

`convrec_colab.ipynb` (next to this file) is one self-contained notebook: installs dependencies (with the build tools
`hnswlib` needs), unzips `convrec.zip`, gets the Goodreads poetry subset (or reuses your Drive copy), builds and trains,
runs the two-session demo, comparative requests, a small evaluation and an interactive chat. Upload `convrec.zip` and
the notebook to Colab (or put `convrec.zip` in `MyDrive/`), open the notebook, Runtime > Run all. For the LLM cells add the
Colab Secret `CONVREC_LLM_API_KEY` (see below). Data modes: `drive-artifacts` (a previous build in
`MyDrive/new_project_recsys/data/convrec_work/`), `drive-raw` (Goodreads files in `MyDrive/new_project_recsys/data/raw/`),
`download` (UCSD Goodreads page); the notebook prints which one it used. The processed files of the original RecSys
notebook (`.../data/new_method/`) cannot be reused (no author names, tags or timestamps) and are only listed.

**What was verified:** the notebook was executed end to end with `jupyter nbconvert` on a Linux VM (CPU), with the rule extractor and a
stub LLM, in `download` mode and in `drive-artifacts` mode (against a local directory standing in for Drive). The executed copies and logs
are `convrec_colab.executed_download.ipynb`, `convrec_colab.executed_drive-artifacts.ipynb`, `nbconvert_download.log` and
`nbconvert_drive-artifacts.log`. **Not verified:** a real Colab runtime, a real Google Drive, `google.colab.userdata` (only a fake module
in the tests), and any live LLM call. See `LIMITATIONS.md`.

## Install and run (local)

```bash
pip install -e .[test]            # numpy pandas pyarrow scipy scikit-learn hnswlib lightgbm implicit sentence-transformers torch
# hnswlib compiles from source: needs a C++ compiler and Python headers (Debian/Ubuntu: apt install build-essential python3-dev)
python -c "from convrec.fetch import download_goodreads; download_goodreads('data/raw', ('poetry',))"   # ~250 MB, or copy your own files
python -m convrec build  --raw-dir data/raw --work-dir data/work --genres poetry     # ~5-6 min on 4 CPU cores for poetry (BGE encoding dominates)
python -m convrec train  --work-dir data/work                                        # ~5 min
python -m convrec demo   --work-dir data/work                                        # two+ session contradiction demo
python -m convrec chat   --work-dir data/work --user me --liked "The Prophet,Hamlet"  # interactive, memory persisted
python -m convrec eval   --work-dir data/work --n-users 300                          # simulated-user evaluation
python -m convrec extract --work-dir data/work "not in the mood for classics today, I want humor"
pytest                                                                               # package + Streamlit demo tests (needs artifacts/poetry for demo tests)
```

Other genres: `--genres poetry,children` (anything with `goodreads_books_<g>` + `goodreads_interactions_<g>` files; the build also reads
`goodreads_book_authors/series/genres_initial.json.gz`). Everything is built from your files; nothing from the author's
Colab/Drive is needed. No GPU is required for a single-genre subset (poetry: peak RAM ~5 GB). Encoding 1.5M works needs a GPU in practice.


## Streamlit demo (Loom)

A focused UI for a 2–3 minute engineering demo: chat, live M^L / M^S inspector, before/after contradiction
comparison on **real** rankings, and a short technical trace. It only **loads** precomputed poetry-subset artifacts —
no download, rebuild or retrain on launch. Like/dislike buttons are omitted (ConvRec has no thumbs-up feedback API;
preferences come from utterances).

### Artifacts (once)

Shipped under `artifacts/poetry/` (~45 MB): catalog, BGE embeddings, HNSW + TF-IDF, ALS item factors, LightGBM
ranker, hist/hold splits. Copied from a prior build on this worker; not Drive `new_method`.

```bash
# already present:
#   artifacts/poetry/{config.json,catalog.pkl,emb.npy,tag_vocab.json,hist.parquet,hold.parquet,
#                     als_item_factors.npy,index/,ranker/}
export CONVREC_ARTIFACTS_DIR="$(pwd)/artifacts/poetry"   # or ARTIFACTS_DIR
```

To rebuild elsewhere (offline, not on app launch):

```bash
python -m convrec build --raw-dir data/raw --work-dir data/work --genres poetry
python -m convrec train --work-dir data/work
export CONVREC_ARTIFACTS_DIR="$(pwd)/data/work"
```

### Install and launch

```bash
cd /path/to/docs/convrec
pip install -e ".[demo]"          # adds streamlit; or: pip install streamlit
export CONVREC_ARTIFACTS_DIR="$(pwd)/artifacts/poetry"
streamlit run app.py              # opens the local URL Streamlit prints
```

Missing or incomplete artifacts → clear error listing required files. The app never calls `build` / `train` / `download`.

### Locked Loom scenario (RuleExtractor-verified)

Demo user id: `streamlit-demo` (memory file isolated). Reading history is taken from poetry pivot user
`97431b446628d3aa062264d4b4b2b84e` (classics ↔ beat) so Session 1 seeds long-term classics.

| Step | Utterance |
|------|-----------|
| Session 1 | `I'd like something about classics.` |
| Session 2 | `I'm not in the mood for classics today, I want something beat this time.` |
| Session 3 | `Recommend me something good.` |

Sidebar: **Run full 3-session scenario**, or step through Sessions 1→2→3. **New Session** persists M^L and opens the next.
**Reset Demo** deletes only `memory/streamlit-demo.json`.

### Recording guide (Loom, ~2–3 min)

1. Launch the app; confirm the sidebar shows “Loaded · 6,294 works”.
2. Click **Reset Demo**, then **Run full 3-session scenario** (or step Session 1 → 2 → 3).
3. Point at **Session 1** book cards (classics in tags/why) and the **Live memory** M^L panel.
4. After Session 2, open **Before / after contradiction**: recommendations shift toward beat; memory diff shows
   classics still positive in M^L but negative in effective prefs; M^S holds the session statements.
5. Expand **Technical trace** (extraction → contradiction → memory_update → retrieval → ranking with real scores).
6. Session 3: classics reappears in recommendations (long-term influence after the temporary pivot).
7. Optional: refresh the browser — M^L for `streamlit-demo` reloads from disk (Persistence via MemoryStore).

Layout is modular (`app.py`, `streamlit_app/demo_service.py`, `diagnostics.py`, `snapshots.py`) so an advanced
inspector can land later without rewriting ConvRec.

## The LLM extractor

`LLMExtractor.parse(text)` returns an `Intent`: preferences (`attr, value, polarity, confidence, scope`), an utterance-level
`scope` (`now` / `lasting` / `unspecified`), a `contradiction_cue` flag, and an optional `comparative`
(`anchor` {`last_shown` | `last_liked` | `named` | `named_author`, title}, `attribute`, `direction` more/less). The model is asked for
one JSON object with exactly those keys (`convrec.extractor.PROMPT`); older single-array replies are still accepted.

* **Catalog grounding**: tags/genres are canonicalised and fuzzy-matched (>= 0.85) to the catalog vocabulary, otherwise demoted to a
  `keyword`; authors/series/books are fuzzy-matched (>= 0.8) to catalog names, otherwise demoted to a `keyword`; a named
  comparative anchor is grounded the same way (a book name the model labels an author, or vice versa, is re-grounded).
* **Rule fallback**: invalid JSON, an HTTP/network error, a timeout or an empty reply all fall back to `RuleExtractor` for that turn
  (`.last_error`, `.n_fallbacks`). A conversation never crashes because the LLM did. A valid reply that finds nothing falls through
  to the rules' keyword extraction without being counted as an error.
* **Providers** (plain `urllib`, no SDK) selected by environment variables:

| variable | meaning |
|---|---|
| `CONVREC_LLM_API_KEY` | the secret; never logged, never written to disk by this package (tests check this) |
| `CONVREC_LLM_PROVIDER` | `openai` (any OpenAI-compatible `/chat/completions`) or `anthropic` (`/v1/messages`); default `auto` (anthropic if the model starts with `claude`, the base URL contains `anthropic`, or the key starts with `sk-ant-`) |
| `CONVREC_LLM_BASE_URL` | optional; default `https://api.openai.com/v1` / `https://api.anthropic.com` (local OpenAI-compatible servers work) |
| `CONVREC_LLM_MODEL` | optional; default `gpt-4o-mini` / `claude-3-5-haiku-latest` |

```bash
export CONVREC_LLM_API_KEY=...        # + optionally CONVREC_LLM_PROVIDER / _MODEL / _BASE_URL
python -m convrec chat --work-dir data/work --user me          # --extractor auto (default): LLM if a key is set, else rules
python -m convrec extract --extractor llm --work-dir data/work "usually I love classics but today something funnier"
```

```python
from convrec import Config, Artifacts, ConvRec, LLMExtractor, make_complete
art = Artifacts.load(Config.load("data/work/config.json"))
rec = ConvRec(art, LLMExtractor(make_complete(), art.lex))     # or LLMExtractor(any_callable_str_to_str, art.lex)
```

In **Colab** keep the key in Secrets (key icon, name `CONVREC_LLM_API_KEY`, Notebook access on) and call
`convrec.load_colab_secrets()`; it copies the secret into `os.environ` for the running process and prints nothing.

**Testing without a key:** `LLMExtractor` takes any `callable(prompt)->str`. The tests use a stub function and a local fake HTTP server that
checks the OpenAI and Anthropic request shapes (path, headers, body). **No live LLM call has been made**, so real-model accuracy,
the default model names and the live API behaviour are unverified.

## Comparative requests

"funnier than the last one", "darker than that", "less sad than that", "like X but shorter", "not as dark as that".

1. The extractor produces `Comparative(anchor, attribute, direction)` (LLM: structured; rules: `convrec.comparative.parse_comparative`, which
   handles `<attr> than <ref>`, `not as <adj> as <ref>`, `like <ref> but <attr>` and bare `something lighter`; bare "more X" without
   "than" is only treated as comparative if X is a known adjective, so "I want more fantasy" stays an ordinary preference).
2. Anchor: the book named in the utterance, else the top book of the last response, else "the last one I read/liked", else the user's most recent
   liked book. The last shown books and the user's liked books are saved with the memory, so "the last one" also works in a new session or process.
   If no anchor exists the attribute is kept as an ordinary keyword preference and the response says so.
3. Rocchio shift: `q = normalize(anchor + direction * beta * attr)` where `attr` is the encoder embedding of the attribute word with the corpus-mean
   direction removed (`rocchio_beta = 2.0`, chosen on validation users; `rocchio_profile_weight = 1.0`). `q` replaces the text query vector for
   retrieval and the `sem_text` feature and is added to the profile vector (`sem_profile`); the LambdaRank reranker then scores as usual. The reranker is
   trained with a share of comparative sessions so it learns to weight those features.
4. Length and year ("shorter/longer/newer/older") are poorly represented in a text embedding, so they are **numeric constraints** relative to the
   anchor (pages differ by >= 15%, year by >= 5) applied to the candidate pool, with similarity to the anchor ranking within it.

Comparatives apply to the turn they are said in (not stored as a lasting preference), and clarifying questions are skipped on those turns.

## Chat persistence

`convrec chat` loads the user's memory file (`<work-dir>/memory/<user>.json`) at start and saves it on exit (also on Ctrl-C or an error). It stores `M^L`, pending
contradictions, the books the user told us they like (for users without a history in the dataset) and the top of the last response. Verified with two
separate processes: `scripts/verify_chat_persistence.sh <work-dir>` (log: `chat_persistence_log.txt`). A user with no history needs `--liked "title,title"` the first time.

## Package map

| module | role |
|---|---|
| `data.py`, `fetch.py` | Goodreads loading, catalog, tag canonicalisation, temporal split; download / Drive data sources |
| `encoder.py`, `retrieval.py` | BGE-small embeddings (hashing fallback), HNSW + TF-IDF hybrid |
| `cf.py` | ALS (correct users x items orientation, asserted) |
| `extractor.py`, `llm.py` | `Preference`, `Intent`, `RuleExtractor`, `LLMExtractor`; OpenAI-compatible and Anthropic transports, Colab secrets |
| `comparative.py` | comparative parsing, Rocchio shift, numeric specs |
| `memory.py` | `DualMemory` (decay, window, reversal/pivot detection, promotion, contradiction cue), `MemoryStore` (JSON per user) |
| `policy.py` | expected-information-gain question selection |
| `ranker.py`, `train.py` | 16 features, LightGBM LambdaRank, training from simulated sessions on real histories |
| `recommender.py`, `chat.py` | `Artifacts`, `ConvRec`, `Session`; chat loop |
| `simulate.py`, `evaluate.py`, `comparative_eval.py`, `demo.py`, `cli.py` | simulated users, evaluation, demo, CLI |
| `app.py`, `streamlit_app/` | load-only Streamlit Loom demo (chat, memory inspector, before/after, trace) |
| `scripts/make_notebook.py` | regenerates `convrec_colab.ipynb` |

## How the memory works

* `M^L`: `(attr,value) -> signed weight` in [-3,3]. Seeded from the user's liked/disliked history (net frequency among liked minus disliked books),
  reinforced by consistent statements, multiplied by `gamma=0.95` at **every session boundary** (the manuscript does not say what the decay step is;
  per session is our choice).
* `M^S`: statements from the last `W=12` turns of the current session.
* **Reversal**: a new statement with opposite polarity to a strong `M^L` entry of the same value (or an alias, embedding cosine >= 0.80). **Pivot**: a
  new positive tag/genre whose similarity to every long-term positive is below `tau` (`+0.10` if the extractor reports a contradiction cue such as
  "usually ... but today", "for a change"). Both are written to `M^S` only. For the rest of the session `M^S` overrides `M^L` for that key and the other
  long-term positives of that attribute are damped x0.25 (`session_override`).
* Promotion into `M^L`: explicit lasting cue ("no longer", "from now on", ...), the user answering the scope question with "lasting", or the same
  contradiction in `promote_sessions=2` distinct sessions. "today / this time / in the mood" never promote.
* `tau`: BGE-small cosines between random tag strings are 0.45-0.65 (mean 0.54), so the manuscript's absolute `tau=0.35` would never fire. `build`
  therefore records the 5th percentile of random tag-pair cosines as the operating threshold (`Config.tau_percentile`; `None` uses the literal 0.35).

## Differences from the notebook / manuscript (deliberate)

* ALS orientation bug fixed (the notebook fed items x users, so `cf_sim` was noise); the CF stale-cache branch that never rebuilt is gone.
* Queries are *user-conditioned* (history + stated preferences) and relevance is "the user liked it later" (temporal hold-out), not "same
  author/series as the query book's own title".
* CF is trained on the history part only, so hold-out items never leak into item factors.
* The 13/16-feature set is replaced by the 16 features in `ranker.FEATURES`.
* Nothing here is tuned to match the manuscript table; `results.md` (next to this file) reports what the code actually measures.
