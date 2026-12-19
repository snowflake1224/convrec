---
cursor:
  subagentId: "bc-f0b95543-a64c-58f8-9641-262b52190b2e"
---
# convrec v0.2.0: limitations and honesty notes

## Not verified (could not be checked in this environment)

1. **No live LLM call has ever been made.** The OpenAI-compatible and Anthropic transports (`convrec/llm.py`) are tested against a local fake HTTP server that checks the request shape (URL, headers, body, response parsing). No provider was contacted, no API key was available, and the notebook's live-LLM cell has never run with a key. The default model names (`gpt-4o-mini`, `claude-3-5-haiku-latest`) are unchecked guesses. Override them with `CONVREC_LLM_MODEL`. The extractor's real accuracy on free text, and how well real LLM output survives grounding, are unknown. Every "LLM" number in `results.md` is a stub that returns the generator's ground truth, i.e. an oracle.
2. **The notebook has not run on a real Colab runtime.** It was executed end to end with `jupyter nbconvert` on a local Linux VM (CPU, Python 3.12), with the rule extractor and the stub. Colab-only code paths were exercised only by fakes: `google.colab.userdata` (a fake module in the tests), the apt step, `files.upload()`, `drive.mount`. Colab's Python version and preinstalled package versions may differ and could break the install cell.
3. **The Google Drive branches were not run against a real Drive.** Two local notebook runs are included. Run 1 (`convrec_colab.executed_download.ipynb`, log `nbconvert_download.log`) used the `download` mode: it fetched the poetry subset from the UCSD host, built, trained and ran every cell. It was executed from the notebook version before two cosmetic edits (a stray printed value suppressed, runtime text). Run 2 (`convrec_colab.executed_drive-artifacts.ipynb`, log `nbconvert_drive-artifacts.log`) used the final notebook against a *directory standing in for Drive* (`CONVREC_DRIVE_ROOT=/tmp/.../fakedrive`, holding a copy of run 1's build): it restored the build and reranker, skipped training, and ran the demo, eval and chat cells. The `drive-raw` mode was only checked at the resolver level (it picks the Drive `data/raw` directory when it exists), not by a full build from it.
4. **The user's existing Drive artifacts cannot be reused as they are.** The original notebook's `new_method` files lack timestamps, author names and shelf tags, which this system needs for temporal splits, author features and tag memory. The notebook lists what it finds there, then uses `drive-raw` (raw Goodreads files in Drive) or downloads the subset. This is a deviation from "load the user's Drive artifacts": it will not load them, and says so in the output.

## Evaluation limits

5. **Simulated users only.** No real conversations were used. Opening requests are templates built from held-out data. Question answers come from an oracle. Do not quote these numbers as user-facing performance.
6. **The manuscript is not reproduced.** Its numbers were not matched or targeted. The architecture follows the description, but the data subset, embeddings, tau and every hyperparameter are my own choices.
7. **Comparative results are the most circular numbers in the report.** The attribute concepts are groups of shelf tags and success is measured with the same tags. The anchor is the latest liked history book injected as the "last shown" book. The reranker was retrained on comparative sessions from the same templates (the v0.1 ranker washed the shift out). beta=2.0 was tuned on validation users from the same simulator, on a steep part of the curve. Numeric comparatives use hard masks, so their "share satisfying" of 1.000 is by construction. Nobody judged whether the "funnier" books are funnier.
8. **The rule comparative parser handles only a modest set of phrasings.** On template paraphrases (family B) it parses 0% (it flags 0 of 3,000 ordinary requests, so it fails safe). Comparatives apply for one turn. Real phrasing ("a bit more upbeat, but not silly") is for the LLM extractor, which is unmeasured.
9. **Rocchio attribute vectors are text embeddings of a word.** "Funnier" becomes the BGE embedding of the adjective minus the corpus mean. Whether that points toward funny poetry depends on the embedding model. Rare or ambiguous attributes will do little. Unknown adjectives are not guessed by the rule parser (a bare "more X" counts only for a known adjective).
10. **The rule extractor is tuned to the template phrases.** The 0.995 F1 on family A is partly circular. On paraphrases (family B) polarity accuracy is 0.814 and reversal detection is 2%.
11. **Persistence and session damping show no measured recall benefit** (see results.md, points 3 and 4). What is shown is that long-term weights are preserved.
12. **The question policy is not shown to help.** Point estimates with questions are lower than without, all inside the CIs, and the sign flipped between two rankers. Question wording is mechanical ("Do you want something related to 'poesia'?"), candidate attributes are noisy shelf tags (for example 'netgalley'), and the demo shows odd questions for that reason.
13. **tau departs from the manuscript.** The absolute 0.35 never fires with BGE-small. The default is the 5th percentile of tag-pair similarity (0.447), calibrated on this catalog. A new catalog needs `calibrate_tau` re-run (it runs at build time).
14. **The scope-answer path is thin.** "just for now" keeps a contradiction session-only (the default). "from now on" promotes it (tested). Free-form scope answers outside a small cue list are ignored by the rule extractor.
15. **Single subset and single seed (42).** Poetry only, one run. Variation across seeds or genres was not measured.

## Practical limits

16. **Chat persistence is per user id on local disk** (`<work-dir>/memory/<user>.json`, plain JSON, including liked titles and the last shown list). There is no locking, so two simultaneous processes for the same user can overwrite each other. Persistence was verified with two real processes (`chat_persistence_log.txt`), and the save runs in a `finally` block, but a hard kill (SIGKILL) skips it.
17. **Secrets.** The API key is read from the environment (or copied from Colab Secrets into the process environment). It is never hardcoded, printed or written to files, and errors are passed through a redactor. A test checks that the key does not appear in saved files or output. The redactor only knows the key it is given. Do not paste a key into a notebook cell.
18. **Environment.** Building the HNSW index needs a C++ compiler and Python headers (`python3.12-dev` on Debian/Ubuntu; the notebook installs the build tools on Colab). Set thread env vars to 1 when running several evals in parallel. The first build downloads about 250 MB of Goodreads poetry files. On a 4-core CPU the build took about 5.5 minutes (BGE encoding 277 s), training about 5, and the whole notebook roughly 25 to 30 minutes. Colab's speed was not measured.

## Streamlit demo

19. **The Streamlit UI was launched headlessly on this VM** (`streamlit run app.py`, HTTP 200) and the 3-session scenario was run through `DemoService` (same code path as the buttons). A Loom recording and a real interactive browser click-through were not produced here.
20. **First turn still loads the BGE encoder weights** from Hugging Face to embed the query text. That is inference, not a catalog rebuild or ranker retrain. Offline air-gapped use needs the model cached already.
21. **Demo memory** lives at `<ARTIFACTS_DIR>/memory/streamlit-demo.json`. Reset Demo deletes only that file.
