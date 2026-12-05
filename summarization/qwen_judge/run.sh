#!/bin/bash
# NLLB si->en of the Sinhala texts, then the Qwen3.5-9B judge on all 3,200 summaries (lab box ~/sum_judge).
# Resumable. Markers: TRANSLATE_DONE, ALL_DONE / FAILED (reason in run.log). llama-server is stopped by its PID.
set -uo pipefail
W=~/sum_judge; PY=~/tts_env/bin/python; LLAMA=~/llama.cpp; QWEN=~/qwen/Qwen3.5-9B-Q4_K_M.gguf
cd $W; rm -f FAILED ALL_DONE
log() { echo "$(date '+%F %T') $*" | tee -a run.log; }
SPID=""
fail() { log "FAILED: $*"; [ -n "$SPID" ] && kill $SPID; touch FAILED; exit 1; }

if [ ! -e TRANSLATE_DONE ]; then
  log "prep + NLLB si->en"
  $PY prep_translate.py samples preds si_texts.json >> run.log 2>&1 || fail "prep"
  $PY translate_si_en.py --inp si_texts.json --out translated_en.json > translate.log 2>&1 || fail "translation"
  touch TRANSLATE_DONE; log "translation done: $(tail -1 translate.log)"
fi

export LD_LIBRARY_PATH="$LLAMA/bin:${LD_LIBRARY_PATH:-}"
# 2 slots x 16k tokens (Qwen3.5's hybrid attention keeps the KV cache small)
setsid nohup $LLAMA/bin/llama-server -m $QWEN -ngl 99 -c 32768 -np 2 -fa on --jinja \
  --host 127.0.0.1 --port 8080 > server.log 2>&1 < /dev/null &
SPID=$!
for i in $(seq 120); do curl -sf localhost:8080/health > /dev/null && break; sleep 2; done
curl -sf localhost:8080/health > /dev/null || fail "server start (see server.log)"
log "server up (pid $SPID)"

ARGS="--pred-root preds --samples samples --trans translated_en.json --workers 2"
$PY judge_qwen.py $ARGS --dump-prompt prompts_example.json || fail "prompt dump"
ok=0
for attempt in 1 2 3; do
  log "judge (attempt $attempt)"
  $PY judge_qwen.py $ARGS >> judge.log 2>&1 && { ok=1; break; }
done
[ $ok = 1 ] || fail "judge (see judge.log)"
$PY judge_qwen.py --summary > summary.txt 2>&1 || fail "summary"
kill $SPID
log "ALL DONE"; touch ALL_DONE
