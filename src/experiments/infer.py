"""분할 하나에 vLLM 추론 실행. 설정은 configs/runtime.yaml, 프롬프트는 configs/prompts.yaml.

    python src/experiments/infer.py --task teacher_labeling --split dev --prompt v1 --out outputs/pilot/teacher
    python src/experiments/infer.py --task student_eval --split dev --prompt v1 --out outputs/pilot/student [--model 체크포인트]

결과: {out}.jsonl (출력, flag, 점수), {out}_logprobs.jsonl (토큰별 상위 logprob), {out}_meta.json (속도, 설정)
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runtime_config as rc  # vllm보다 먼저: 환경변수 적용
import prompting
from common import load_config, read_gt, read_split, resolve

from PIL import Image
from vllm import LLM, SamplingParams


def image_paths(names):
    """data/images/ 복사본이 있으면 그것을, 없으면(val) 원래 위치를 쓴다."""
    copies = resolve(load_config("data")["image_copy_dir"])
    original = {r["name"]: r["image"] for s in ("train", "val") for r in read_gt(s)}
    return [copies / n if (copies / n).is_file() else Path(original[n]) for n in names]


def generate(llm, sampling, paths, version):
    msgs = []
    for x in paths:
        with Image.open(x) as im:
            msgs.append(prompting.build_messages(im.convert("RGB"), version))
    return llm.chat(msgs, sampling, chat_template_kwargs=rc.CHAT_TEMPLATE_KWARGS, use_tqdm=False)


def to_record(name, output):
    """(출력 해석 결과, 토큰별 상위 logprob). logprob 없이 생성했으면 점수와 두 번째 값은 None."""
    c = output.outputs[0]
    ids = list(c.token_ids)
    parsed = prompting.parse_output(c.text)
    scores = lps = None
    if c.logprobs:
        tokens = [d[i].decoded_token or "" for i, d in zip(ids, c.logprobs, strict=True)]
        top = [[(v.decoded_token or "", v.logprob) for v in d.values()] for d in c.logprobs]
        scores = prompting.flag_scores(parsed["json"], tokens, top)
        ranked = [sorted(d.items(), key=lambda kv: -kv[1].logprob) for d in c.logprobs]
        lps = {"token_ids": ids, "top_ids": [[k for k, _ in d] for d in ranked],
               "top_logprobs": [[round(v.logprob, 5) if v.logprob > -1e9 else None for _, v in d] for d in ranked]}
    return {"name": name, "text": c.text, "flags": parsed["flags"], "error": parsed["error"], "json_kind": parsed["kind"],
            "scores": scores, "finish_reason": c.finish_reason, "output_tokens": len(ids),
            "prompt_tokens": len(output.prompt_token_ids)}, lps


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True, choices=list(rc.CONFIG["tasks"]))
    p.add_argument("--split", required=True)
    p.add_argument("--prompt", default=prompting.FROZEN, choices=list(prompting.PROMPTS), help="프롬프트 버전 (기본: 확정 버전)")
    p.add_argument("--limit", type=int, help="앞에서부터 N장")
    p.add_argument("--model", help="학습된 체크포인트 경로")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    names = read_split(a.split)[:a.limit]
    paths = image_paths(names)
    forced = rc.CONFIG["tasks"][a.task]["structured_outputs"] == "json_schema"
    llm_kw = rc.llm_kwargs(a.task, a.model)
    sampling = SamplingParams(**rc.sampling_kwargs(a.task, prompting.SCHEMA if forced else None))

    t = time.perf_counter()
    llm = LLM(**llm_kw)
    load_s = time.perf_counter() - t
    blank = [prompting.build_messages(Image.new("RGB", (1280, 720), c), a.prompt) for c in ("gray", "navy")]
    llm.chat(blank, sampling, chat_template_kwargs=rc.CHAT_TEMPLATE_KWARGS)  # 워밍업
    t = time.perf_counter()
    outputs = generate(llm, sampling, paths, a.prompt)
    infer_s = time.perf_counter() - t

    out = resolve(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_tok = 0
    with open(f"{out}.jsonl", "w", encoding="utf-8") as f, open(f"{out}_logprobs.jsonl", "w") as g:
        for name, o in zip(names, outputs, strict=True):
            rec, lps = to_record(name, o)
            n_tok += rec["output_tokens"]
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if lps:
                g.write(json.dumps({"name": name, **lps}, separators=(",", ":")) + "\n")
    meta = {"args": vars(a), "llm_kwargs": llm_kw, "task": rc.CONFIG["tasks"][a.task], "images": len(names),
            "load_s": load_s, "infer_s": infer_s, "images_per_s": len(names) / infer_s,
            "output_tokens_per_s": n_tok / infer_s}
    Path(f"{out}_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
