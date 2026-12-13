#!/bin/bash
# 학습 -> 병합 -> test_rare, test 예측 -> teacher 예측 재개. 하나라도 실패하면 teacher를 재개하지 않는다.
#   GPU 0: hard_kd 학습 -> gt_sft 학습 -> gt_sft 예측
#   GPU 1: soft_kd 학습 -> soft_kd 예측 -> hard_kd 예측
# 예측은 추론 경로 시험을 통과해 outputs/train/INFER_OK가 생긴 뒤에만 시작한다.
set -uo pipefail
cd "$(dirname "$0")/.."
CKPT=/mnt/hdd2/seoin/checkpoints
L=outputs/train
PY=.venv/bin/python
mkdir -p "$L"
rm -f "$L"/*.done "$L/FAILED"
say() { echo "$(date '+%F %T') $*"; }

step() {  # step <이름> <GPU> <로그> <명령...>
  local name=$1 gpu=$2 logfile=$3; shift 3
  CUDA_VISIBLE_DEVICES=$gpu "$@" >> "$logfile" 2>&1 &
  local pid=$! code=0
  say "시작 $name (GPU ${gpu:-없음}, pid $pid, 로그 $logfile)"
  wait "$pid" || code=$?
  say "종료 $name (코드 $code)"
  if [ "$code" -ne 0 ]; then echo "$name" >> "$L/FAILED"; return 1; fi
}
train() { step "학습 $1" "$2" "$L/$1.log" $PY src/experiments/train.py --condition "$1" && touch "$L/$1.done"; }
predict() {
  until [ -f "$L/INFER_OK" ]; do [ -f "$L/FAILED" ] && return 1; sleep 10; done
  mkdir -p "outputs/predictions/$1"
  step "병합 $1" "" "outputs/predictions/$1/run.log" $PY src/experiments/merge_lora.py --run "$CKPT/$1" &&
  step "예측 $1" "$2" "outputs/predictions/$1/run.log" env VLLM_USE_FLASHINFER_SAMPLER=0 $PY src/experiments/predict.py \
    --task student_eval --model "$CKPT/$1/merged" --splits test_rare test --out "outputs/predictions/$1"
}
wait_train() { until [ -f "$L/$1.done" ]; do [ -f "$L/FAILED" ] && return 1; sleep 10; done; }

( train hard_kd 0 && train gt_sft 0 && predict gt_sft 0 ) & A=$!
( train soft_kd 1 && predict soft_kd 1 && wait_train hard_kd && predict hard_kd 1 ) & B=$!
ok=0; wait $A || ok=1; wait $B || ok=1
if [ "$ok" -ne 0 ]; then say "실패한 단계가 있어 teacher를 재개하지 않음: $(cat "$L/FAILED" 2>/dev/null)"; exit 1; fi
say "모든 student 예측 완료, teacher 재개"
exec scripts/run_predictions.sh
