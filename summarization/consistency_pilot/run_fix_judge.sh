#!/bin/bash
# Qwen3.5-9B judge of the stop/drop variants (items_fix.jsonl from make_variants.py), same judge as qwen_judge_gen.
# Lab box, /mnt/data-new/fix_test. Markers FIX_DONE / FIX_FAILED, log run_fix.log. Resumable.
set -uo pipefail
W=/mnt/data-new/fix_test; PY=/mnt/data-new/envs/nli/bin/python; LLAMA=~/llama.cpp; QWEN=~/qwen/Qwen3.5-9B-Q4_K_M.gguf
cd $W; rm -f FIX_DONE FIX_FAILED
log() { echo "$(date '+%F %T') $*" | tee -a run_fix.log; }
SPID=""
fail() { log "FAILED: $*"; [ -n "$SPID" ] && kill $SPID; touch FIX_FAILED; exit 1; }
while nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; do log "GPU busy, waiting"; sleep 300; done
export LD_LIBRARY_PATH="$LLAMA/bin:${LD_LIBRARY_PATH:-}"
setsid nohup $LLAMA/bin/llama-server -m $QWEN -ngl 99 -c 32768 -np 2 -fa on --jinja \
  --host 127.0.0.1 --port 8080 > server.log 2>&1 < /dev/null &
SPID=$!
for i in $(seq 120); do curl -sf localhost:8080/health > /dev/null && break; sleep 2; done
curl -sf localhost:8080/health > /dev/null || fail "server start (see server.log)"
log "server up (pid $SPID)"
ok=0
for attempt in 1 2 3; do
  log "judge (attempt $attempt)"
  $PY judge_gen.py --items items_fix.jsonl --workers 2 >> judge.log 2>&1 && { ok=1; break; }
done
[ $ok = 1 ] || fail "judge (see judge.log)"
kill $SPID
log "ALL DONE"; touch FIX_DONE
