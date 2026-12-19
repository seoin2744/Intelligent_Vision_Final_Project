"""student LoRA 학습 (TRL SFTTrainer + PEFT). 설정은 configs/training.yaml, 프롬프트는 확정 버전.

    python src/experiments/train.py --condition {hard_kd,soft_kd,gt_sft,gt_sft_300,soft_kd_value,gt_sft_random300} [--smoke]
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")  # GPU 하나만 사용 (두 개가 보이면 Trainer가 배치를 나눔)
os.environ["USE_HUB_KERNELS"] = "NO"  # transformers가 HF Hub의 커널을 자동으로 받아 쓰지 않게 함
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fla  # noqa: F401  설치된 fla를 사용. 없으면 느린 기본 구현으로 넘어가지 않고 여기서 멈춘다
import torch
from datasets import Dataset
from datasets.table import InMemoryTable
from peft import LoraConfig
from PIL import Image
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
from trl import SFTConfig, SFTTrainer

import prompting
import runtime_config as rc
from common import ROOT, image_paths, load_config, read_gt, read_split, resolve
from losses import IGNORE, kd_loss, value_token_mask


def strip_fence(rec, tokenizer):
    """teacher 원본 토큰에서 JSON에 해당하는 구간 (시작, 끝). 토큰 경계와 맞지 않으면 오류."""
    js = prompting.parse_output(rec["text"])["json"]
    pieces = [tokenizer.decode([i]) for i in rec["token_ids"]]
    begin = "".join(pieces).index(js)
    edges, pos = {0: 0}, 0
    for i, t in enumerate(pieces):
        pos += len(t)
        edges[pos] = i + 1
    return edges[begin], edges[begin + len(js)]


def build_rows(cfg, condition, tokenizer):
    """행마다 target 토큰과, teacher 조건이면 같은 길이의 상위 k logprob와 KL을 계산할 위치(kl_keep)."""
    value_only = cfg["conditions"][condition].get("kl_positions", "all") == "value"
    value_ids = set()
    for word in (" true", " false"):
        (i,) = tokenizer(word, add_special_tokens=False).input_ids
        value_ids.add(i)
    end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    names = read_split(cfg["train"]["split"])[:cfg["train"]["n"]]
    base = str(resolve(cfg["teacher_labels"]))
    if cfg["conditions"][condition]["target"] == "gt":
        gt = {r["name"]: r["flags"] for r in read_gt("train")}
        rows = []
        for n in names:
            text = json.dumps({k: gt[n][k] for k in prompting.FLAGS}, indent=2)  # teacher 출력과 같은 형식
            rows.append({"target": tokenizer(text, add_special_tokens=False).input_ids + [end],
                         "top_ids": [], "top_logprobs": [], "kl_keep": [], "hard_label_only": True})
    else:
        final = {r["name"]: r for r in map(json.loads, open(f"{base}.jsonl", encoding="utf-8"))}
        raw = {r["name"]: r for r in map(json.loads, open(f"{base}_raw_logprobs.jsonl", encoding="utf-8"))}
        rows = []
        for n in names:
            if final[n]["hard_label_only"]:
                ids = tokenizer(final[n]["text"], add_special_tokens=False).input_ids
                rows.append({"target": ids + [end], "top_ids": [], "top_logprobs": [], "kl_keep": [], "hard_label_only": True})
                continue
            r = raw[n]
            i, j = strip_fence(r, tokenizer)
            target = r["token_ids"][i:j] + [end]
            # 코드블록이 없던 출력은 종료 토큰에도 teacher 분포가 있다. 있던 출력은 종료 토큰을 KL에서 제외한다.
            if r["token_ids"][j] == end:
                j += 1
            keep = value_token_mask(target, value_ids, len(prompting.FLAGS))[:j - i] if value_only else [True] * (j - i)
            rows.append({"target": target, "top_ids": r["top_ids"][i:j], "top_logprobs": r["top_logprobs"][i:j],
                         "kl_keep": keep, "hard_label_only": False})
    return [{"name": n, "image": str(x), **r} for n, x, r in zip(names, image_paths(names), rows, strict=True)]


class Collator:
    """추론과 같은 프롬프트 + 이미지 뒤에 target을 붙인다. 프롬프트와 이미지, 패딩의 label은 -100."""

    def __init__(self, processor, top_k):
        self.processor, self.top_k = processor, top_k
        messages = [{"role": "user", "content": [{"type": "image"},
                                                 {"type": "text", "text": prompting.PROMPTS[prompting.FROZEN]}]}]
        self.prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                    **rc.CHAT_TEMPLATE_KWARGS)

    def __call__(self, rows):
        enc = []
        for r in rows:
            with Image.open(r["image_path"]) as im:
                enc.append(self.processor(text=[self.prompt], images=[im.convert("RGB")], return_tensors="pt"))
        plen = [e["input_ids"].shape[1] for e in enc]
        shape = (len(rows), max(p + len(r["target"]) for p, r in zip(plen, rows)))
        ids = torch.full(shape, self.processor.tokenizer.pad_token_id)
        attn, types = torch.zeros(shape, dtype=torch.long), torch.zeros(shape, dtype=torch.long)
        labels = torch.full(shape, IGNORE)
        t_ids = torch.zeros((*shape, self.top_k), dtype=torch.long)
        t_lp = torch.full((*shape, self.top_k), float("-inf"))
        kl_mask = torch.zeros(shape, dtype=torch.bool)
        for b, (r, e, p) in enumerate(zip(rows, enc, plen)):
            end = p + len(r["target"])
            ids[b, :p], types[b, :p] = e["input_ids"][0], e["mm_token_type_ids"][0]
            ids[b, p:end] = labels[b, p:end] = torch.tensor(r["target"])
            attn[b, :end] = 1
            for i, (a, lp, use) in enumerate(zip(r["top_ids"], r["top_logprobs"], r["kl_keep"], strict=True)):
                k = min(len(a), self.top_k)
                t_ids[b, p + i, :k] = torch.tensor(a[:k])
                t_lp[b, p + i, :k] = torch.tensor([float("-inf") if x is None else x for x in lp[:k]])
                kl_mask[b, p + i] = use
        return {"input_ids": ids, "attention_mask": attn, "mm_token_type_ids": types, "labels": labels,
                "pixel_values": torch.cat([e["pixel_values"] for e in enc]),
                "image_grid_thw": torch.cat([e["image_grid_thw"] for e in enc]),
                "teacher_ids": t_ids, "teacher_logprobs": t_lp, "kl_mask": kl_mask,
                "hard_label_only": torch.tensor([r["hard_label_only"] for r in rows])}


class KDTrainer(SFTTrainer):
    """SFTTrainer의 loss만 kd_loss로 바꾼다."""

    loss_is_scaled_for_ga = False  # kd_loss는 micro-batch 평균이므로 누적 횟수로 나누는 일은 Trainer에 맡긴다

    def __init__(self, *args, ce_weight, kl_weight, **kw):
        super().__init__(*args, **kw)
        self.ce_weight, self.kl_weight = ce_weight, kl_weight

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        inputs = dict(inputs)
        kd = {k: inputs.pop(k) for k in ("labels", "teacher_ids", "teacher_logprobs", "kl_mask", "hard_label_only")}
        # target을 예측하는 위치부터 끝까지만 logit을 계산해 메모리를 아낀다
        keep = kd["labels"].shape[1] - int((kd["labels"] != IGNORE).int().argmax(1).min()) + 1
        out = model(**inputs, use_cache=False, logits_to_keep=keep)
        kd = {k: v if k == "hard_label_only" else v[:, -keep:] for k, v in kd.items()}
        res = kd_loss(out.logits, ce_weight=self.ce_weight, kl_weight=self.kl_weight, **kd)
        for k in ("ce", "kl"):
            if res[k] is not None:
                self._metrics["train"][k].append(res[k].item())
        return (res["loss"], out) if return_outputs else res["loss"]


def make_trainer(cfg, condition, model, processor, rows, out_dir, smoke=False, **overrides):
    cond = cfg["conditions"][condition]
    assert cfg["effective_batch"] % cfg["per_device_batch"] == 0
    accumulation = cfg["effective_batch"] // cfg["per_device_batch"]
    if smoke:
        hard = [r for r in rows if r["hard_label_only"]][:1]  # hard_label_only 경로도 거치도록 한 장 포함
        rows = (hard + [r for r in rows if r not in hard])[:8]
        accumulation = len(rows) // cfg["per_device_batch"]
    top_k = rc.CONFIG["tasks"]["teacher_labeling"]["logprobs"]
    args = SFTConfig(**{**dict(
        output_dir=str(out_dir), seed=cfg["seed"], data_seed=cfg["seed"],
        num_train_epochs=cfg["epochs"], max_steps=1 if smoke else -1,
        per_device_train_batch_size=cfg["per_device_batch"], gradient_accumulation_steps=accumulation,
        learning_rate=cfg["learning_rate"], lr_scheduler_type=cfg["lr_scheduler"], warmup_steps=cfg["warmup_steps"],
        weight_decay=cfg["weight_decay"], bf16=cfg["bf16"], gradient_checkpointing=cfg["gradient_checkpointing"],
        save_strategy="epoch", save_total_limit=None, logging_steps=1 if smoke else 5, report_to="none",
        dataloader_num_workers=4, remove_unused_columns=False, max_length=None,
        dataset_kwargs={"skip_prepare_dataset": True}), **overrides})
    # 열 이름이 image이면 TRL이 자체 vision 전처리를 켜므로 image_path로 넘긴다
    # fingerprint를 직접 주면 datasets가 캐시용 해시를 계산하지 않는다 (현재 dill/pyarrow 조합에서 해시 계산이 실패함)
    data = Dataset(InMemoryTable.from_pylist([{("image_path" if k == "image" else k): v for k, v in r.items()}
                                              for r in rows]), fingerprint=f"{condition}-{len(rows)}")
    lora = cfg["lora"]
    return KDTrainer(model=model, args=args, train_dataset=data, data_collator=Collator(processor, top_k),
                     processing_class=processor, ce_weight=cond["ce_weight"], kl_weight=cond["kl_weight"],
                     peft_config=LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
                                            target_modules=lora["target_modules"], task_type="CAUSAL_LM"))


def main():
    cfg = load_config("training")
    p = argparse.ArgumentParser()
    p.add_argument("--condition", required=True, choices=list(cfg["conditions"]))
    p.add_argument("--smoke", action="store_true", help="8장, 1 step. smoke/<condition>/에 저장")
    a = p.parse_args()
    cfg["train"]["n"] = cfg["conditions"][a.condition].get("n", cfg["train"]["n"])
    cfg["train"]["split"] = cfg["conditions"][a.condition].get("split", cfg["train"]["split"])

    assert torch.cuda.device_count() == 1, "GPU 하나만 보이게 실행 (CUDA_VISIBLE_DEVICES=0)"
    out_dir = Path(cfg["output_dir"]) / ("smoke" if a.smoke else "") / a.condition
    if not a.smoke and out_dir.exists() and any(out_dir.iterdir()):
        sys.exit(f"이미 결과가 있음: {out_dir}")
    path = ROOT / rc.CONFIG["models"]["student"]["path"]
    processor = AutoProcessor.from_pretrained(path)
    rows = build_rows(cfg, a.condition, processor.tokenizer)
    print(f"{a.condition}: {len(rows)}장, hard_label_only {sum(r['hard_label_only'] for r in rows)}장", flush=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(path, dtype=torch.bfloat16)
    trainer = make_trainer(cfg, a.condition, model, processor, rows, out_dir, a.smoke)
    trainer.model.print_trainable_parameters()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run_config.json").write_text(json.dumps(
        {"condition": a.condition, "smoke": a.smoke, "prompt_sha256": prompting.FROZEN_SHA256, **cfg},
        ensure_ascii=False, indent=2))
    trainer.train()
    assert not [m for m in sys.modules.values() if "kernels--" in (getattr(m, "__file__", None) or "")], "Hub 커널이 사용됨"
    (out_dir / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=2))
    print(f"GPU 최대 메모리: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")


if __name__ == "__main__":
    main()
