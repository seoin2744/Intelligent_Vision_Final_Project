# Finding Needles in Driving Data: Distilling a Large VLM into a Small Edge-Case Miner

Code for the Intelligent Vision (Fall 2026) final project by Seoin Lee and Junyoung Jeong.
A 27B teacher VLM (Qwen3.8-27B, INT4) labels front-camera frames with ten edge-case
flags, and a 2B student (Qwen3.5-2B, LoRA) is distilled from those labels.
The original Korean notes are in `docs/README_ko.md`.

## Repository layout

| Path | Contents |
|---|---|
| `configs/` | edge-case rules, prompts (frozen version v3), data paths, vLLM runtime, training |
| `src/experiments/` | ground-truth building, teacher labeling, training, merging, prediction, analysis |
| `tests/` | unit tests for the distillation losses (CPU) |
| `data/splits/` | image lists for every split, including `paper.txt` (seven held-out test images) |
| `outputs/labels/` | the teacher's training labels (`teacher_v3.jsonl`) |
| `outputs/predictions/` | saved predictions of all models on the test set and the rare-flag subset |
| `outputs/analysis/`, `docs/` | result tables and analysis notes |

## Data (not redistributed)

BDD100K may not be redistributed, so no images are included. Download:

1. BDD100K images (100K, train/val): http://bdd-data.berkeley.edu/
2. Additional BDD100K Context Annotations (human reference labels), F. Heidecker,
   University of Kassel, 2023: https://doi.org/10.48662/daks-25 (CC BY-NC 4.0)

Set the image folders and the context-annotation JSON files in `configs/data.yaml`,
then build the reference labels:

```bash
python src/experiments/build_gt.py
```

## Environment

Python with the pinned packages in `requirements.lock.txt` (vLLM 0.35.0,
torch 2.14.0+cu130, transformers 5.25.1, TRL 1.20.0, PEFT 0.22.0,
flash-linear-attention 0.6.1). Put the model folders (or symbolic links) at the paths in
`configs/runtime.yaml` (`models/Qwen3.5-2B`, `models/Qwen3.8-27B-INT4`).
The student runs on one GPU; the teacher uses two GPUs with tensor parallelism.

## Running on held-out images

`data/splits/paper.txt` lists seven test images that were never used for training
(including the frames of Fig. 3a and 3c in the report). To run on other images, put
their file names in a new list `data/splits/<name>.txt`; the images must be in the
folders configured in `configs/data.yaml`.

Zero-shot 2B student:

```bash
python src/experiments/predict.py --task student_eval --splits paper \
    --out outputs/paper_demo_zeroshot
```

Distilled student (after training and merging, see below):

```bash
python src/experiments/predict.py --task student_eval --splits paper \
    --model <checkpoint_dir>/hard_kd/merged --out outputs/paper_demo
```

Teacher:

```bash
python src/experiments/predict.py --task teacher_labeling --splits paper \
    --out outputs/paper_demo_teacher
```

Each run writes `<out>/paper.jsonl` with the ten Boolean flags and their scores
(Eq. (3) of the report) for every image. Trained checkpoints are not included in this
repository.

## Reproducing the reported tables

From the saved predictions in `outputs/predictions/` (CPU only, after `build_gt.py`):

```bash
python src/experiments/analyze.py
```

This writes `outputs/analysis/*.csv` and the tables in `docs/results.md`.

## Training

Set `output_dir` in `configs/training.yaml` to a checkpoint folder, then:

```bash
python src/experiments/train.py --condition hard_kd     # also: soft_kd, gt_sft, gt_sft_300, soft_kd_value, gt_sft_random300
python src/experiments/merge_lora.py --run <checkpoint_dir>/hard_kd
```

Hard KD trains on `outputs/labels/teacher_v3.jsonl`. Soft KD also needs the teacher's
top-20 token log probabilities, which are not included because of their size; regenerate
them with `src/experiments/label_teacher.py`. Loss unit tests:

```bash
CUDA_VISIBLE_DEVICES= python -m unittest discover tests -v
```

## Credits

Built on vLLM, Hugging Face Transformers, TRL (SFTTrainer) and PEFT. The Soft KD loss
(`src/experiments/losses.py`) is our own implementation, because the SFT trainer has no
loss for cached top-k teacher distributions. Data: BDD100K and the BDD100K context
annotations (see above). Models: Qwen3.5-2B (Qwen Team) and Qwen3.8-27B-INT4 (Red Hat AI).
