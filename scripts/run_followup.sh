#!/bin/bash
# 후속 실험 (post-hoc): 학습 -> 병합 -> test_rare, test 예측. 두 조건은 서로 독립이며, 실패하면 그 조건만 멈춘다.
#   GPU 0: gt_sft_300, GPU 1: soft_kd_value
#   nohup setsid scripts/run_followup.sh >> outputs/train/followup_queue.log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/.."
CKPT=/mnt/hdd2/seoin/checkpoints
L=outputs/train
PY=.venv/bin/python
export PYTHONUNBUFFERED=1
rm -f "$L/FAILED_followup"
say() { echo "$(date '+%F %T') $*"; }

step() {  # step <이름> <GPU> <로그> <명령...>
  local name=$1 gpu=$2 logfile=$3; shift 3
  CUDA_VISIBLE_DEVICES=$gpu "$@" >> "$logfile" 2>&1 &
  local pid=$! code=0
  say "시작 $name (GPU ${gpu:-없음}, pid $pid, 로그 $logfile)"
  wait "$pid" || code=$?
  say "종료 $name (코드 $code)"
  if [ "$code" -ne 0 ]; then echo "$name" >> "$L/FAILED_followup"; return 1; fi
}
run() {  # run <조건> <GPU>
  local c=$1 gpu=$2 out=outputs/predictions/$1
  mkdir -p "$out"
  step "학습 $c" "$gpu" "$L/$c.log" $PY src/experiments/train.py --condition "$c" &&
  step "병합 $c" "" "$out/run.log" $PY src/experiments/merge_lora.py --run "$CKPT/$c" &&
  step "예측 $c" "$gpu" "$out/run.log" env VLLM_USE_FLASHINFER_SAMPLER=0 $PY src/experiments/predict.py \
    --task student_eval --model "$CKPT/$c/merged" --splits test_rare test --out "$out"
}
say "큐 시작 (pid $$)"
run gt_sft_300 0 & A=$!
run soft_kd_value 1 & B=$!
ok=0; wait $A || ok=1; wait $B || ok=1
say "큐 종료 (실패: $(cat "$L/FAILED_followup" 2>/dev/null | tr '\n' ' ' || true))"
exit $ok
