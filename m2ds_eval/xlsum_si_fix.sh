#!/bin/bash
# Follow-up for m2ds_chain_norep.sh: its Sinhala XL-Sum re-decode inherited DATA=~/m2ds_dedup and failed
# (FileNotFoundError). Waits for NOREP_ALL_DONE, re-fetches SinLlama_instruct_mix, decodes its saved Sinhala
# XL-Sum adapter with the penalty (DATA set explicitly), deletes the model. Log appended to chain_norep.log.
set -u
E=~/m2ds_eval; X=~/xlsum_eval; PY=~/tts_env/bin/python; M=~/sinllama-continual-pretraining/models
RC=~/bin/rclone; name=SinLlama_instruct_mix; out=$X/ft/$name
log() { echo "$(date '+%F %T') [xlsum_si_fix] $*" | tee -a $E/chain_norep.log; }
while [ ! -f $E/NOREP_ALL_DONE ]; do sleep 300; done
[ -f $E/done_norep/xlsum_sinhala_$name ] && { log "already done"; exit 0; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for attempt in 1 2 3; do
  log "fetch $name (attempt $attempt), free $(df -h ~ | awk 'NR==2{print $4}')"
  $RC copy gdrive:sinllama_cpt/$name $M/$name --transfers 4 --retries 5 --stats 0 2>> $E/logs/norep_xlsum_fix_rclone.log && \
    $RC check gdrive:sinllama_cpt/$name $M/$name --one-way 2>&1 | grep -q " 0 differences found" && break
  [ $attempt = 3 ] && { log "FAILED fetch"; exit 1; }
done
log "xlsum decode sinhala_$name -> test_preds_norep.jsonl (OUT_NGRAM_WORDS=4)"
env XL_LANG=sinhala DATA=$X/sinhala_XLSum_v2.0 ADAPTER=$out/best PREDS=test_preds_norep.jsonl OUT_NGRAM_WORDS=4 \
  $PY $X/xlsum_ft.py $M/$name $out > $E/logs/norep_xlsum_sinhala_${name}_fix.log 2>&1
if [ "$(cat $out/test_preds_norep.jsonl 2>/dev/null | wc -l)" -eq 500 ]; then
  rm -f $E/failed_norep/xlsum_sinhala_$name; touch $E/done_norep/xlsum_sinhala_$name; log "done xlsum_sinhala_$name"
else
  log "FAILED xlsum_sinhala_$name (see logs/norep_xlsum_sinhala_${name}_fix.log)"
fi
rm -rf $M/$name; log "removed $name, free $(df -h ~ | awk 'NR==2{print $4}')"; touch $E/XLSUM_FIX_DONE
