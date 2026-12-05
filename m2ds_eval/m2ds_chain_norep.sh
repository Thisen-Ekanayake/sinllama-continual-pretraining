#!/bin/bash
# M2DS re-run with the output-only no-repeat penalty (OUT_NGRAM_WORDS=4, out_norepeat.py), 2026-11-28.
# Models: SinLlama_v01, SinLlama_wiki_uc_gen_mix, SinLlama_instruct_mix, llama-3-8b (textbook_mix dropped).
# Training is unchanged from m2ds_chain.sh / the reported runs (same dedup data ~/m2ds_dedup, recipe,
# seeds, budgets, best-by-val-loss), so each adapter is a re-run of the reported one. Per job:
#   train -> decode WITH the penalty (test_preds_norep.jsonl)
#         -> Sinhala only: decode the same adapter WITHOUT it (test_preds.jsonl) = same-adapter ablation
#         -> adapter deleted.
# English is decoded with the penalty only (the no-penalty English decode is ~4.3 h; compare with the report).
# After instruct_mix's M2DS jobs, while the model is on disk: its saved XL-Sum adapters
# (~/xlsum_eval/ft{,_en}/SinLlama_instruct_mix/best) are re-decoded with the penalty (no retraining).
# One model on disk at a time (gdrive via rclone, size-checked), deleted after its jobs.
# Resumable (done_norep/ markers, training from checkpoints, decoding from partial preds).
# Log ~/m2ds_eval/chain_norep.log (+ logs/norep_*.log); NOREP_ALL_DONE at the end.
set -u
PY=~/tts_env/bin/python
M=~/sinllama-continual-pretraining/models
E=~/m2ds_eval
X=~/xlsum_eval
O=$E/out_norep
D=$E/done_norep
F=$E/failed_norep
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DATA=~/m2ds_dedup
# torch 2.6 defaults torch.load to weights_only=True, which cannot read the rng_state.pth that
# transformers 4.46 writes into each checkpoint -> resuming after a reboot crashed (2026-12-01).
# The checkpoints are this run's own files.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
NG=4
mkdir -p $E/logs $O/sinhala $O/english $D $F $M
rm -f $E/NOREP_ALL_DONE
log() { echo "$(date '+%F %T') $*" | tee -a $E/chain_norep.log; }

while pgrep -f "^$PY $E/[m]2ds_ft.py" > /dev/null || pgrep -f "^$PY $X/[x]lsum_ft.py" > /dev/null; do sleep 60; done

RC=~/bin/rclone
REMOTE=gdrive:sinllama_cpt
fetch() {
  local name=$1 want have
  for attempt in 1 2 3; do
    if [ ! -f $M/$name/model.safetensors.index.json ] || [ $attempt -gt 1 ]; then
      log "downloading $name (attempt $attempt), free $(df -h ~ | awk 'NR==2{print $4}')"
      $RC copy $REMOTE/$name $M/$name --transfers 4 --retries 5 --low-level-retries 20 --stats 0
    fi
    want=$($RC size --json $REMOTE/$name 2>/dev/null | python3 -c "import json,sys; print(json.load(sys.stdin)['bytes'])" 2>/dev/null)
    have=$(find $M/$name -type f -printf '%s\n' 2>/dev/null | awk '{s+=$1} END {print s+0}')
    [ -n "$want" ] && [ "$have" = "$want" ] && return 0
    log "size mismatch $name: source '$want' local $have; retrying"
    sleep 60
  done
  return 1
}

train() {  # train <lang> <name> <out> "<budgets>" [ENV=VAL ...]
  local lang=$1 name=$2 out=$3 budgets=$4; shift 4
  local tlog=$E/logs/norep_train_${lang}_$name.log
  [ -f $out/best/adapter_model.safetensors ] && [ -f $out/max_source.txt ] && return 0
  for b in $budgets; do
    if [ -f $out/max_source.txt ] && [ "$(cat $out/max_source.txt)" -lt "$b" ]; then continue; fi
    echo $b > $out/max_source.txt
    for attempt in 1 2; do
      log "train ${lang}_$name MAX_SOURCE=$b (attempt $attempt)"
      env M2_LANG=$lang "$@" MAX_SOURCE=$b TRAIN_ONLY=1 $PY $E/m2ds_ft.py $M/$name $out >> $tlog 2>&1
      [ -f $out/best/adapter_model.safetensors ] && { rm -rf $out/ckpt; return 0; }
      err=$(grep -oE '[A-Za-z]*Error[^(]{0,60}' $tlog | tail -1)
      log "train ${lang}_$name failed: $err"
      # only a CUDA OOM may move to a smaller budget (and discard checkpoints); anything else
      # keeps the checkpoints for a resume and fails the job (2026-12-01: an unpickling error on
      # resume deleted 300 steps of llama Sinhala training)
      case "$err" in *OutOfMemory*) ;; *) log "not an OOM: keeping $out/ckpt, job failed"; return 1 ;; esac
      ls -d $out/ckpt/checkpoint-* > /dev/null 2>&1 || break
    done
    rm -rf $out/ckpt
  done
  return 1
}

decode() {  # decode <lang> <name> <out> <n_test> <preds> <ngram_words> [ENV=VAL ...]
  local lang=$1 name=$2 out=$3 ntest=$4 preds=$5 ng=$6; shift 6
  local n=0
  for attempt in 1 2 3; do
    log "decode ${lang}_$name -> $preds (OUT_NGRAM_WORDS=$ng, attempt $attempt)"
    env M2_LANG=$lang "$@" MAX_SOURCE=$(cat $out/max_source.txt) ADAPTER=$out/best PREDS=$preds OUT_NGRAM_WORDS=$ng \
      $PY $E/m2ds_ft.py $M/$name $out >> $E/logs/norep_gen_${lang}_$name.log 2>&1
    n=$(cat $out/$preds 2>/dev/null | wc -l)
    [ "$n" -eq "$ntest" ] && return 0
    log "decode ${lang}_$name $preds stopped at $n/$ntest"
    sleep 30
  done
  return 1
}

job() {  # job <lang> <model> <n_test> "<budgets>" [ENV=VAL ...]
  local lang=$1 name=$2 ntest=$3 budgets=$4; shift 4
  local marker=${lang}_$name out=$O/$lang/$name
  [ -f $D/$marker ] && { log "skip $marker (done)"; return 0; }
  [ -f $F/$marker ] && { log "skip $marker (failed earlier)"; return 1; }
  mkdir -p $out
  if train $lang $name $out "$budgets" "$@" && decode $lang $name $out $ntest test_preds_norep.jsonl $NG "$@" \
     && { [ $lang = english ] || decode $lang $name $out $ntest test_preds.jsonl 0 "$@"; }; then
    rm -rf $out/best $out/ckpt
    touch $D/$marker
    log "done $marker"
  else
    touch $F/$marker
    log "FAILED $marker (kept $out for inspection)"
  fi
}

xlsum_redecode() {  # instruct_mix's saved XL-Sum adapters, penalty on
  local name=SinLlama_instruct_mix lang out envs
  for lang in sinhala english; do
    [ -f $D/xlsum_${lang}_$name ] && { log "skip xlsum_${lang}_$name (done)"; continue; }
    if [ $lang = sinhala ]; then out=$X/ft/$name; envs="XL_LANG=sinhala DATA=$X/sinhala_XLSum_v2.0"
    else out=$X/ft_en/$name; envs="XL_LANG=english DATA=$X/english_XLSum_v2.0_sample"; fi
    log "xlsum decode ${lang}_$name -> test_preds_norep.jsonl (OUT_NGRAM_WORDS=$NG)"
    env $envs ADAPTER=$out/best PREDS=test_preds_norep.jsonl OUT_NGRAM_WORDS=$NG \
      $PY $X/xlsum_ft.py $M/$name $out >> $E/logs/norep_xlsum_${lang}_$name.log 2>&1
    if [ "$(cat $out/test_preds_norep.jsonl 2>/dev/null | wc -l)" -eq 500 ]; then
      touch $D/xlsum_${lang}_$name; log "done xlsum_${lang}_$name"
    else
      touch $F/xlsum_${lang}_$name; log "FAILED xlsum_${lang}_$name"
    fi
  done
}

# same settings as m2ds_chain.sh (the reported runs)
SI="MAX_TARGET=512 MAX_NEW=512 EPOCHS=3 EVAL_STEPS=50 GEN_BS=4 GEN_TOK=4400"
EN="MAX_TARGET=384 MAX_NEW=384 MAX_STEPS=450 EVAL_STEPS=50 VAL_N=300 GEN_BS=4 GEN_TOK=4400"
LLSI="MAX_TARGET=4096 MAX_NEW=3072 TRAIN_CTX=6144 MAX_STEPS=450 EVAL_STEPS=50 GEN_BS=1"

log "chain_norep (re)started"
for name in SinLlama_v01 SinLlama_wiki_uc_gen_mix SinLlama_instruct_mix llama-3-8b; do
  todo=0
  for m in sinhala_$name english_$name; do [ -f $D/$m ] || [ -f $F/$m ] || todo=1; done
  if [ $name = SinLlama_instruct_mix ]; then
    for m in xlsum_sinhala_$name xlsum_english_$name; do [ -f $D/$m ] || [ -f $F/$m ] || todo=1; done
  fi
  if [ $todo = 1 ]; then
    if fetch $name; then
      if [ $name = llama-3-8b ]; then
        job english $name 1687 "4096 3072 2048" $EN
        job sinhala $name 275 "3500 3000 2500" $LLSI
      else
        job sinhala $name 275 "4096 3072 2048" $SI
        job english $name 1687 "4096 3072 2048" $EN
      fi
      [ $name = SinLlama_instruct_mix ] && xlsum_redecode
    else
      log "FAILED download $name"
      touch $F/sinhala_$name $F/english_$name
    fi
  fi
  rm -rf $M/$name
  log "removed $name, free $(df -h ~ | awk 'NR==2{print $4}')"
done
{ echo "finished $(date)"; echo "done:"; ls $D; echo "failed:"; ls $F; } > $E/STATUS_norep.txt
log "ALL DONE"; touch $E/NOREP_ALL_DONE
