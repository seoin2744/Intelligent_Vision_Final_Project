#!/bin/bash
# 후속 실험 2 (docs/followup2.md). 끝난 단계는 건너뛰므로 재개할 때도 같은 명령을 쓴다.
#   1) GPU 0: E2 gt_sft_random300 학습
#   2) GPU 0: E2 병합, test_rare와 test 예측 / GPU 1: E1 student v3, v4
#   3) GPU 0+1: E1 teacher v3, v4   4) CPU: 분석
#   nohup setsid scripts/run_followup2.sh >> outputs/followup2/queue.log 2>&1 < /dev/null &
#   일시정지: touch outputs/followup2/PAUSE (예측 배치를 저장한 뒤 멈춤)
set -uo pipefail
cd "$(dirname "$0")/.."
C=gt_sft_random300
RUN=/mnt/hdd2/seoin/checkpoints/$C
O=outputs/followup2
PY=.venv/bin/python
export PYTHONUNBUFFERED=1 VLLM_USE_FLASHINFER_SAMPLER=0
mkdir -p "$O" "outputs/predictions/$C"
exec 9> "$O/.lock"
flock -n 9 || { echo "이미 실행 중"; exit 1; }
rm -f "$O/FAILED" "$O/PAUSE"
say() { echo "$(date '+%F %T') $*"; }

step() {  # step <이름> <GPU> <로그> <명령...>
  local name=$1 gpu=$2 logfile=$3; shift 3
  CUDA_VISIBLE_DEVICES=$gpu "$@" >> "$logfile" 2>&1 9>&- &
  local pid=$! code=0
  say "시작 $name (GPU ${gpu:-없음}, pid $pid, 로그 $logfile)"
  wait "$pid" || code=$?
  say "종료 $name (코드 $code)"
  if [ "$code" -ne 0 ]; then echo "$name" >> "$O/FAILED"; return 1; fi
}
once() {  # once <완료 표시> <step 인자...>: 끝난 단계는 건너뜀
  local mark=$O/$1.done; shift
  if [ -f "$mark" ]; then say "건너뜀 $1"; return 0; fi
  step "$@" && touch "$mark"
}
predict() {  # predict <이름> <GPU> <출력 폴더> <predict.py 인자...>
  local name=$1 gpu=$2 out=$3; shift 3
  mkdir -p "$out"
  step "$name" "$gpu" "$out/run.log" $PY src/experiments/predict.py --out "$out" --pause-file "$O/PAUSE" "$@"
}
e1() { predict "E1 $1 $2" "$3" "$O/$1_$2" --task "$4" --prompt "$2" --splits e1_eval3000; }

say "큐 시작 (pid $$)"
if [ ! -f "$O/train.done" ] && [ -d "$RUN" ]; then
  mv "$RUN" "$RUN.partial_$(date +%Y%m%d_%H%M%S)"  # 중단된 학습은 지우지 않고 옮긴 뒤 처음부터 다시 학습
fi
once train "E2 학습" 0 outputs/train/$C.log $PY src/experiments/train.py --condition $C
( [ -f "$O/train.done" ] &&
  once merge "E2 병합" "" "outputs/predictions/$C/run.log" $PY src/experiments/merge_lora.py --run "$RUN" &&
  predict "E2 예측" 0 "outputs/predictions/$C" --task student_eval --model "$RUN/merged" --splits test_rare test ) & A=$!
( e1 student v3 1 student_eval; e1 student v4 1 student_eval ) & B=$!
wait $A; wait $B
if [ ! -f "$O/PAUSE" ]; then e1 teacher v3 0,1 teacher_labeling; fi
if [ ! -f "$O/PAUSE" ]; then e1 teacher v4 0,1 teacher_labeling; fi
if [ ! -f "$O/FAILED" ]; then step "분석" "" "$O/analysis.log" $PY src/experiments/analyze_followup2.py; fi
say "큐 종료 (실패: $(cat "$O/FAILED" 2>/dev/null | tr '\n' ' '))"
[ ! -f "$O/FAILED" ]
