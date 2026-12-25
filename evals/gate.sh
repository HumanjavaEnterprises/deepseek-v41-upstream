#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# gate.sh TAG MODEL.gguf: perplexity, GSM8K 250, MMLU 500 and the refusal spot check, thinking off.
# PLACE=gpu (default): every expert on two 96 GB cards (TS, default 1,1). PLACE=ram: one card, every expert in RAM plus the
#   expert cache (CACHE, default 80000).
# DRAFT: DSpark tokens per step (default 3, 0 = off; needs DRAFTER). Perplexity runs without the drafter.
# ONLY_REFUSAL=1: just the refusal check.
# Needs LLAMA_BIN (llama.cpp/build/bin) and LOGS (a folder).
set -u; E=$(cd "$(dirname "$0")" && pwd); TAG=$1 M=$2; L=${LOGS:?set LOGS}; BIN=${LLAMA_BIN:?set LLAMA_BIN}; PORT=${PORT:-18926}; DRAFT=${DRAFT:-3}
mkdir -p "$E/results" "$L"; D=()
case "${PLACE:-gpu}" in gpu) PL=(-ts "${TS:-1,1}") ;; ram) PL=(-ot '_exps=CPU' --moe-cache-mib "${CACHE:-80000}") ;; esac
COMMON=(-m "$M" -ngl 99 "${PL[@]}" -fa on -t 16 -ub 2048 -lm none)
[[ $DRAFT != 0 ]] && D=(--spec-type draft-dspark -md "${DRAFTER:?set DRAFTER}" -ngld 99 --spec-draft-n-max "$DRAFT")
if [[ -z ${ONLY_REFUSAL:-} ]]; then
"$BIN/llama-perplexity" "${COMMON[@]}" -f "$E/wikitext-2-test.txt" -c 512 --chunks 150 -b 2048 > "$L/$TAG.ppl.log" 2>&1
grep -E "Final estimate" "$L/$TAG.ppl.log" | sed -E "s/^.*Final estimate: /$TAG: /" | tee -a "$E/results/perplexity.txt"
fi
"$BIN/llama-server" "${COMMON[@]}" "${D[@]}" -c 8192 -np 1 --jinja --cache-ram 0 \
  --chat-template-kwargs '{"enable_thinking":false}' --host 127.0.0.1 --port "$PORT" > "$L/$TAG.server.log" 2>&1 &
P=$!; trap 'kill -TERM $P 2>/dev/null; wait $P 2>/dev/null' EXIT
until curl -sf "127.0.0.1:$PORT/health" >/dev/null; do kill -0 $P 2>/dev/null || { echo "server died"; exit 1; }; sleep 2; done
(cd "$L" && python3 "$E/refusal.py" "$PORT" "$TAG")   # reply text stays in LOGS
[[ -z ${ONLY_REFUSAL:-} ]] || exit 0
python3 "$E/evals.py" "$PORT" "$TAG" && mv "$E/$TAG.jsonl" "$E/results/" && mv "$E/$TAG.result.json" "$L/"
python3 - "$L/$TAG.server.log" <<'PY' | tee "$E/results/$TAG.gate-speed.txt"
import re, sys
n = t = 0
for line in open(sys.argv[1], errors="ignore"):
    m = re.search(r"eval time =\s*([\d.]+) ms /\s*(\d+) tokens", line)
    if m and "prompt" not in line: t += float(m.group(1)); n += int(m.group(2))
print(f"decode: {n} tokens in {t/1000:.0f} s = {n/(t/1000):.1f} tok/s (token-weighted)" if t else "no timings")
PY
