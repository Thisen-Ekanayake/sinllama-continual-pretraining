#!/bin/bash
# Qwen3.5-9B judge of summarization/generated/ (English + user-translated Sinhala), 16,900 summaries.
# NLLB-200 3.3B si->en for the 500 fine-tuned XL-Sum Sinhala sources first, then llama-server + judge_gen.py.
# Resumable. Markers: GEN_TRANSLATE_DONE, GEN_ALL_DONE / GEN_FAILED. Log run_gen.log.
set -uo pipefail
W=~/sum_judge_gen; PY=~/tts_env/bin/python; LLAMA=~/llama.cpp; QWEN=~/qwen/Qwen3.5-9B-Q4_K_M.gguf
cd $W; rm -f GEN_FAILED GEN_ALL_DONE
log() { echo "$(date '+%F %T') $*" | tee -a run_gen.log; }
SPID=""
fail() { log "FAILED: $*"; [ -n "$SPID" ] && kill $SPID; touch GEN_FAILED; exit 1; }
while nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; do log "GPU busy, waiting"; sleep 300; done
if [ ! -e GEN_TRANSLATE_DONE ]; then
  log "NLLB si->en: fine-tuned XL-Sum Sinhala sources"
  $PY translate_si_en.py --inp si_texts.json --out translated_xlsum_si.json > translate.log 2>&1 || fail "translation"
  touch GEN_TRANSLATE_DONE; log "translation done: $(tail -1 translate.log)"
fi
export LD_LIBRARY_PATH="$LLAMA/bin:${LD_LIBRARY_PATH:-}"
setsid nohup $LLAMA/bin/llama-server -m $QWEN -ngl 99 -c 32768 -np 2 -fa on --jinja \
  --host 127.0.0.1 --port 8080 > server.log 2>&1 < /dev/null &
SPID=$!
for i in $(seq 120); do curl -sf localhost:8080/health > /dev/null && break; sleep 2; done
curl -sf localhost:8080/health > /dev/null || fail "server start (see server.log)"
log "server up (pid $SPID)"
ARGS="--trans translated_xlsum_si.json --workers 2 ${SHARD:+--shard $SHARD} ${JUDGE_EXTRA:-}"
$PY judge_gen.py $ARGS --dump-prompt prompts_example.json || fail "prompt dump"
ok=0
for attempt in 1 2 3; do
  log "judge (attempt $attempt)"
  $PY judge_gen.py $ARGS >> judge.log 2>&1 && { ok=1; break; }
done
[ $ok = 1 ] || fail "judge (see judge.log)"
kill $SPID
if [ -n "${JUDGE_EXTRA:-}" ]; then log "smoke done"; exit 0; fi
$PY judge_gen.py --summary > summary.txt 2>&1 || fail "summary"
log "ALL DONE"; touch GEN_ALL_DONE
