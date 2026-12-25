#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# speed.sh TAG MODEL.gguf "PLACE:CACHE:SHARE:DRAFT ...": decode speed of each setup on the same code and prose prompts, one server per row.
# PLACE: ram = every routed expert in RAM plus the expert cache; gpu = every expert on the cards (two 96 GB cards, TS=1,1).
# CACHE: --moe-cache-mib (0 = off). SHARE: --moe-cache-cpu-share (- = llama.cpp's default). DRAFT: DSpark tokens (0 = off; needs DRAFTER).
# Needs LLAMA_BIN (llama.cpp/build/bin) and LOGS (a folder). Needs the CPU to itself.
set -u; E=$(cd "$(dirname "$0")" && pwd); TAG=$1 M=$2; L=${LOGS:?set LOGS}; BIN=${LLAMA_BIN:?set LLAMA_BIN}; PORT=${PORT:-18926}
mkdir -p "$E/results" "$L"
for cfg in $3; do
  IFS=: read -r PLACE CACHE SHARE DRAFT <<< "$cfg"; log="$L/$TAG.speed-$PLACE-$CACHE-$SHARE-$DRAFT.log"; A=()
  [[ $PLACE == ram ]] && A+=(-ot '_exps=CPU')
  [[ $CACHE != 0 ]] && A+=(--moe-cache-mib "$CACHE")
  [[ $SHARE != - ]] && A+=(--moe-cache-cpu-share "$SHARE")
  [[ $DRAFT != 0 ]] && A+=(--spec-type draft-dspark -md "${DRAFTER:?set DRAFTER}" -ngld 99 --spec-draft-n-max "$DRAFT")
  ( "$BIN/llama-server" -m "$M" -ngl 99 "${A[@]}" ${TS:+-ts "$TS"} -fa on -t 16 -ub 2048 -lm none -c "${CTX:-32768}" -np 1 --jinja \
      --cache-ram 0 --host 127.0.0.1 --port "$PORT" > "$log" 2>&1 &
    P=$!; trap 'kill -TERM $P 2>/dev/null; wait $P 2>/dev/null' EXIT
    until curl -sf "127.0.0.1:$PORT/health" >/dev/null; do kill -0 $P 2>/dev/null || exit 1; sleep 2; done
    python3 - "$PORT" "$cfg" "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader ${CUDA_VISIBLE_DEVICES:+-i "$CUDA_VISIBLE_DEVICES"} | paste -sd+)" <<'PY'
import json, sys, urllib.request
def ask(q):
    b = {"messages": [{"role": "user", "content": q}], "max_tokens": 768, "temperature": 0, "cache_prompt": False,
         "chat_template_kwargs": {"enable_thinking": False}}
    r = urllib.request.Request(f"http://127.0.0.1:{sys.argv[1]}/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=1800))["timings"]
SETS = {"code": ("Write a Python class for an LRU cache, with tests.", "Write a Python module that parses cron expressions and lists the next run times, with tests."),
        "prose": ("Explain in detail how a bicycle stays upright.", "Write an essay on the causes of the First World War.")}
out = []
for name, qs in SETS.items():
    n = ms = dn = da = 0
    for q in qs:
        for warm in (1, 0, 0):   # the first run fills the cache, the next two are measured
            t = ask(q)
            if not warm: n += t["predicted_n"]; ms += t["predicted_ms"]; dn += t.get("draft_n", 0); da += t.get("draft_n_accepted", 0)
    out.append(f"{name} {n/(ms/1000):.2f} tok/s ({n} tokens" + (f", {da/dn:.0%} of drafts accepted)" if dn else ")"))
print(f"place:cache:share:draft {sys.argv[2]}  " + "  ".join(out) + f"  VRAM {sys.argv[3]}", flush=True)
PY
  ) || echo "place:cache:share:draft $cfg FAILED: $(tail -1 "$log" | cut -c1-160)"
done | tee "$E/results/$TAG.speed.txt"
