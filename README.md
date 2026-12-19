# Edge case 인식 KD (27B teacher → 2B student)

차량 전방 카메라 이미지에서 edge case flag 10개를 JSON으로 답하는 student를 학습하고 비교합니다.

- 설정: `configs/` (규칙, 프롬프트, 실행, 학습)
- 코드: `src/experiments/`, 테스트: `tests/`
- 이미지 목록과 GT: `data/`, 분석 문서: `docs/`, 모델 출력: `outputs/`
- checkpoint: `/mnt/hdd2/seoin/checkpoints/`

모든 명령은 프로젝트 루트에서 실행합니다.

## 학습

`.venv`에 `trl==1.20.0`, `peft==0.22.0`, `flash-linear-attention==0.6.1`이 필요합니다.

student의 linear attention은 설치된 fla 패키지로만 계산합니다. transformers는 기본적으로 HF Hub의
미리 빌드된 커널(kernels-community)을 자동으로 받아 먼저 쓰는데, `train.py`에서 `USE_HUB_KERNELS=NO`로 껐습니다.
버전을 고정해 재현할 수 있게 하고, 학습 중에 외부 코드를 받지 않기 위해서입니다.

| 구현 (soft_kd, GPU 1개) | 초/step |
|---|---:|
| Hub 커널 (사용 안 함) | 6.03 |
| fla 패키지 (사용) | 6.63 |
| PyTorch 기본 구현 | 9.95 |

loss 단위 테스트 (CPU):

```bash
CUDA_VISIBLE_DEVICES= .venv/bin/python -m unittest discover tests -v
```

smoke 테스트 (8장, 1 step, `checkpoints/smoke/<condition>/`에 저장):

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python src/experiments/train.py --condition soft_kd --smoke
```

본 학습 하나:

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python src/experiments/train.py --condition hard_kd
```

전체 큐 (세 조건 학습 → 마지막 epoch를 병합해 test_rare, test 예측 → teacher 예측 재개):

```bash
nohup setsid scripts/run_training.sh >> outputs/train/queue.log 2>&1 < /dev/null &
```

LoRA 병합만 따로 할 때:

```bash
.venv/bin/python src/experiments/merge_lora.py --run /mnt/hdd2/seoin/checkpoints/hard_kd
```

| 조건 | 정답 | loss |
|---|---|---|
| hard_kd | teacher JSON | CE |
| soft_kd | teacher JSON | 0.5 CE + 0.5 KL (teacher 상위 20개 토큰) |
| gt_sft | 사람 GT | CE |

- loss는 정답 JSON 토큰과 종료 토큰에만 적용합니다.
- teacher가 코드블록으로 감싼 출력은 종료 토큰 위치에 맞는 teacher 분포가 없어, 그 위치는 KL에서 제외합니다.
- `hard_label_only=true`인 행은 CE만 씁니다.

후속 실험 (post-hoc, `gt_sft_300`과 `soft_kd_value`를 학습한 뒤 test_rare, test 예측까지 실행):

```bash
nohup setsid scripts/run_followup.sh >> outputs/train/followup_queue.log 2>&1 < /dev/null &
```

| 조건 | 본 실험과 다른 점 |
|---|---|
| gt_sft_300 | gt_sft와 같지만 학습 목록의 앞 300장만 사용 |
| soft_kd_value | soft_kd와 같지만 KL을 true/false 값 토큰 10곳에서만 계산 |

## test_rare, test 예측 (student zero-shot → teacher)

```bash
nohup setsid scripts/run_predictions.sh >> outputs/predictions/queue.log 2>&1 < /dev/null &   # 시작, 재개
touch outputs/predictions/PAUSE                                                                # 일시정지
```

일시정지하면 진행 중인 배치를 저장한 뒤 종료하고 GPU를 비웁니다. teacher는 최대 4분쯤 걸립니다.
같은 시작 명령을 다시 실행하면 저장된 다음 이미지부터 이어집니다.

## 결과 분석 (CPU, 예측이 모두 끝난 뒤)

```bash
.venv/bin/python src/experiments/analyze.py
```

표는 `outputs/analysis/*.csv`와 `docs/results.md` 아래쪽에 새로 쓰고, `docs/results.md` 위쪽의 핵심 결과 글은 그대로 둡니다.
예측이 바뀌면 그 글의 숫자는 직접 고쳐야 합니다.
