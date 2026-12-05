#!/bin/bash
# Qwen3.5-9B judge (NLLB-200 3.3B si->en for Sinhala) of the fine-tuned M2DS summaries: reported runs vs the
# no-repeat penalty re-run, 4 models; Sinhala all 275 test clusters, English a fixed 500-cluster sample.
# Same rubric/judge/settings as ~/sum_judge (judge_qwen.py). Waits for the M2DS chain (NOREP_ALL_DONE) and the
# XL-Sum fix job to finish (GPU). Resumable. Markers: FULL_TRANSLATE_DONE, FULL_ALL_DONE / FULL_FAILED.
set -uo pipefail
W=~/sum_judge_full; PY=~/tts_env/bin/python; LLAMA=~/llama.cpp; QWEN=~/qwen/Qwen3.5-9B-Q4_K_M.gguf; E=~/m2ds_eval
cd $W; rm -f FULL_FAILED FULL_ALL_DONE
log() { echo "$(date '+%F %T') $*" | tee -a run_full.log; }
SPID=""
fail() { log "FAILED: $*"; [ -n "$SPID" ] && kill $SPID; touch FULL_FAILED; exit 1; }
log "waiting for the M2DS chain and the XL-Sum fix job"
while [ ! -f $E/NOREP_ALL_DONE ] || pgrep -f "[x]lsum_si_fix.sh" > /dev/null || pgrep -f "[m]2ds_chain_norep.sh" > /dev/null; do sleep 300; done
while nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; do log "GPU busy, waiting"; sleep 300; done
export SETTINGS=reported,penalty
$PY build_penalty_preds.py >> run_full.log 2>&1 || fail "build penalty preds"
if [ ! -e FULL_TRANSLATE_DONE ]; then
  log "prep + NLLB si->en (M2DS Sinhala sources, references, both settings' preds)"
  SRC_TASKS=m2ds_si $PY prep_translate.py samples preds si_texts.json >> run_full.log 2>&1 || fail "prep"
  $PY translate_si_en.py --inp si_texts.json --out translated_en.json > translate.log 2>&1 || fail "translation"
  touch FULL_TRANSLATE_DONE; log "translation done: $(tail -1 translate.log)"
fi
export LD_LIBRARY_PATH="$LLAMA/bin:${LD_LIBRARY_PATH:-}"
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
log "ALL DONE"; touch FULL_ALL_DONE
