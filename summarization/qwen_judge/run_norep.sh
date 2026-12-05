#!/bin/bash
# Judge the decoding-fix outputs (preds/one_shot_norep: 1-shot M2DS with output-only no-repeat n-grams) with the
# same NLLB + Qwen3.5-9B setup as run.sh. Sources/references reuse translated_en.json; only the new Sinhala
# preds are translated. Markers: NOREP_ALL_DONE / NOREP_FAILED (reason in run_norep.log).
set -uo pipefail
W=~/sum_judge; PY=~/tts_env/bin/python; LLAMA=~/llama.cpp; QWEN=~/qwen/Qwen3.5-9B-Q4_K_M.gguf
cd $W; rm -f NOREP_FAILED NOREP_ALL_DONE
log() { echo "$(date '+%F %T') $*" | tee -a run_norep.log; }
SPID=""
fail() { log "FAILED: $*"; [ -n "$SPID" ] && kill $SPID; touch NOREP_FAILED; exit 1; }
export SETTINGS=one_shot_norep
if [ ! -e NOREP_TRANSLATE_DONE ]; then
  log "prep + NLLB si->en (new preds only)"
  PREDS_ONLY=1 $PY prep_translate.py samples preds si_texts_norep.json >> run_norep.log 2>&1 || fail "prep"
  $PY translate_si_en.py --inp si_texts_norep.json --out translated_norep.json > translate_norep.log 2>&1 || fail "translation"
  $PY -c "
import json; a = json.load(open('translated_en.json')); b = json.load(open('translated_norep.json'))
a['records'] += b['records']; json.dump(a, open('translated_all.json', 'w'), ensure_ascii=False)
print(len(a['records']), 'records')" >> run_norep.log 2>&1 || fail "merge"
  touch NOREP_TRANSLATE_DONE; log "translation done: $(tail -1 translate_norep.log)"
fi
export LD_LIBRARY_PATH="$LLAMA/bin:${LD_LIBRARY_PATH:-}"
setsid nohup $LLAMA/bin/llama-server -m $QWEN -ngl 99 -c 32768 -np 2 -fa on --jinja \
  --host 127.0.0.1 --port 8080 > server_norep.log 2>&1 < /dev/null &
SPID=$!
for i in $(seq 120); do curl -sf localhost:8080/health > /dev/null && break; sleep 2; done
curl -sf localhost:8080/health > /dev/null || fail "server start (see server_norep.log)"
log "server up (pid $SPID)"
ARGS="--pred-root preds --samples samples --trans translated_all.json --workers 2"
ok=0
for attempt in 1 2 3; do
  log "judge (attempt $attempt)"
  $PY judge_qwen.py $ARGS >> judge_norep.log 2>&1 && { ok=1; break; }
done
[ $ok = 1 ] || fail "judge (see judge_norep.log)"
$PY judge_qwen.py --summary > summary.txt 2>&1 || fail "summary"
kill $SPID
log "ALL DONE"; touch NOREP_ALL_DONE
