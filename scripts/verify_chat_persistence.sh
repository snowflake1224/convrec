#!/usr/bin/env bash
# Runs `convrec chat` in two SEPARATE processes against the same work dir and checks that memory survived.
# usage: scripts/verify_chat_persistence.sh <work_dir> [liked titles, comma separated]
set -euo pipefail
WORK="${1:?usage: $0 <work_dir> [liked titles]}"
LIKED="${2:-Where the Sidewalk Ends,A Light in the Attic,The Odyssey}"
USER_ID="persist-check"
MEM="$WORK/memory/${USER_ID}.json"
rm -f "$MEM"
run() { python -m convrec chat --work-dir "$WORK" --user "$USER_ID" --extractor rule "$@" 2>&1 | grep -v "Warn\|Loading\|dim\|^$"; }

echo "=== process 1 (new user; tells us the books they like) ==="
OUT1=$(printf 'I love humor\nnot in the mood for classics today, something funny\nquit\n' | run --liked "$LIKED")
echo "$OUT1"
test -f "$MEM" || { echo "FAIL: $MEM was not written"; exit 1; }
python - "$MEM" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print(f"-> memory file written: n_sessions={d['n_sessions']}, long-term entries={len(d['L'])}, liked books kept={len(d['profile']['liked'])}, last_shown kept={len(d['profile']['last_shown'])}")
assert d["n_sessions"] == 1 and d["L"] and d["profile"]["liked"] and d["profile"]["last_shown"]
PY

echo; echo "=== process 2 (separate process; no --liked, refers to 'the last one') ==="
OUT2=$(printf 'funnier than the last one\nquit\n' | run)
echo "$OUT2"
echo "$OUT2" | grep -q "session 2" || { echo "FAIL: second process did not see session 2"; exit 1; }
echo "$OUT2" | grep -q "I remember:" || { echo "FAIL: long-term memory not reloaded"; exit 1; }
echo "$OUT2" | grep -q "(comparative)" || { echo "FAIL: 'the last one' did not resolve from the persisted last_shown"; exit 1; }
python - "$MEM" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert d["n_sessions"] == 2, d["n_sessions"]
print(f"-> after process 2: n_sessions={d['n_sessions']}")
PY
echo; echo "PASS: memory persisted across two separate processes"
