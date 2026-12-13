#!/bin/bash
# test_rare, test 예측 큐: student zero-shot -> teacher. 끝난 부분은 건너뛰므로 재개할 때도 같은 명령을 쓴다.
#   시작/재개:  nohup setsid scripts/run_predictions.sh >> outputs/predictions/queue.log 2>&1 < /dev/null &
#   일시정지:   touch outputs/predictions/PAUSE
set -euo pipefail
cd "$(dirname "$0")/.."
export VLLM_USE_FLASHINFER_SAMPLER=0
rm -f outputs/predictions/PAUSE
for job in "student_eval zeroshot" "teacher_labeling teacher"; do
  read -r task name <<< "$job"
  mkdir -p "outputs/predictions/$name"
  echo "$(date '+%F %T') 시작 $name"
  code=0
  .venv/bin/python src/experiments/predict.py --task "$task" --splits test_rare test \
    --out "outputs/predictions/$name" >> "outputs/predictions/$name/run.log" 2>&1 || code=$?
  echo "$(date '+%F %T') 종료 $name (코드 $code)"
  [ "$code" -eq 0 ] || exit "$code"
done
