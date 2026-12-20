#!/bin/bash
# Local half of the generated-CSV judge (shard 1/2) on the RTX 4060 Laptop (8 GB): same GGUF (md5-identical to the
# lab's), llama-server -c 16384 -np 1. Lab box runs shard 0/2. Resumable. Markers LOCAL_DONE / LOCAL_FAILED.
cd "$(dirname "$0")"; rm -f LOCAL_DONE LOCAL_FAILED
log() { echo "$(date '+%F %T') $*" | tee -a run_local.log; }
if ! curl -sf localhost:8091/health > /dev/null; then
  setsid nohup /ml/llama.cpp/build/bin/llama-server -m /ml-backup/Qwen/Qwen3.5-9B-Q4_K_M.gguf -ngl 99 -c 16384 -np 1 \
    -fa on --jinja --host 127.0.0.1 --port 8091 > server_local.log 2>&1 < /dev/null &
  for i in $(seq 90); do curl -sf localhost:8091/health > /dev/null && break; sleep 2; done
fi
curl -sf localhost:8091/health > /dev/null || { log "server failed"; touch LOCAL_FAILED; exit 1; }
for attempt in 1 2 3; do
  log "judge shard ${SHARD:-1/6} (attempt $attempt)"
  python judge_gen.py --trans translated_xlsum_si.json --server http://127.0.0.1:8091 --workers 1 --shard ${SHARD:-1/6} \
    >> judge_local.log 2>&1 && { log "DONE"; touch LOCAL_DONE; exit 0; }
done
log "FAILED"; touch LOCAL_FAILED
