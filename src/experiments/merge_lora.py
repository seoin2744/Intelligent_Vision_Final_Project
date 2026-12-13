"""마지막 checkpoint의 LoRA를 base student에 병합해 {run}/merged에 저장 (vLLM용). CPU에서 실행.

    python src/experiments/merge_lora.py --run /mnt/hdd2/seoin/checkpoints/hard_kd
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["USE_HUB_KERNELS"] = "NO"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from peft import PeftModel
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import Qwen3_5ForConditionalGeneration

import runtime_config as rc
from common import ROOT


def tensors(folder):
    """파일에 저장된 텐서를 이름별로 하나씩 읽는 함수들."""
    out = {}
    for f in sorted(folder.glob("*.safetensors")):
        h = safe_open(f, framework="pt")
        out.update({k: (lambda h=h, k=k: h.get_tensor(k)) for k in h.keys()})
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    run = Path(p.parse_args().run)
    ckpt = max(run.glob("checkpoint-*"), key=lambda c: int(c.name.split("-")[1]))
    state = json.loads((ckpt / "trainer_state.json").read_text())
    config = json.loads((run / "run_config.json").read_text())
    if not config["smoke"]:
        assert state["epoch"] == config["epochs"], f"마지막 epoch가 아님: {ckpt} epoch {state['epoch']}"

    base = (ROOT / rc.CONFIG["models"]["student"]["path"]).resolve()
    out, tmp = run / "merged", run / "merged.tmp"
    if out.exists():
        sys.exit(f"이미 있음: {out}")
    shutil.rmtree(tmp, ignore_errors=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(base, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, ckpt)
    n_lora = sum(k.endswith("lora_A.default.weight") for k, _ in model.named_parameters())
    model.merge_and_unload(safe_merge=True).save_pretrained(tmp / "peft")

    # LoRA가 바꾼 가중치만 병합값을 쓰고, 나머지는 base 파일의 값과 dtype을 그대로 둔다.
    # (base는 일부 정규화 가중치를 float32로 저장하는데 위 저장 과정에서 bf16으로 반올림됨)
    a, b = tensors(base), tensors(tmp / "peft")
    assert not [k for k in b if k not in a], "base에 없는 이름의 가중치가 있음"
    weights = {k: f() for k, f in a.items()}
    changed = [k for k in b if not torch.equal(weights[k].to(torch.bfloat16), b[k]())]
    assert 0 < len(changed) <= n_lora and all("language_model" in k for k in changed), (len(changed), n_lora, changed[:5])
    for k in changed:
        assert weights[k].dtype == torch.bfloat16 and weights[k].shape == b[k]().shape
        weights[k] = b[k]()
    files = list(base.glob("*.safetensors"))
    assert len(files) == 1
    save_file(weights, tmp / files[0].name, metadata={"format": "pt"})
    shutil.rmtree(tmp / "peft")
    # 가중치 외의 파일(config, tokenizer, 전처리, chat template)은 base 것을 쓴다
    for f in base.iterdir():
        if f.is_file() and f.suffix != ".safetensors":
            shutil.copy2(f, tmp / f.name)
    tmp.rename(out)
    print(f"{ckpt.name} -> {out}: LoRA 층 {n_lora}개, 바뀐 가중치 {len(changed)}개, 전체 {len(weights)}개")


if __name__ == "__main__":
    main()
