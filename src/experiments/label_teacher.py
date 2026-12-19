"""teacher 라벨링. 중단되면 같은 명령으로 이어서 실행한다. 프롬프트는 확정 버전만 사용.

    python src/experiments/label_teacher.py --out outputs/labels/teacher_v3

{out}_raw_logprobs.jsonl   스키마 없는 원본 출력과 토큰별 상위 logprob (한 배치마다 추가)
{out}_regen.jsonl          순수 JSON이 아닌 출력만 스키마를 강제해 다시 생성
{out}.jsonl                KD 학습용 라벨 (모두 끝난 뒤 작성)
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runtime_config as rc  # vllm보다 먼저: 환경변수 적용
import prompting
from common import load_config, read_split, resolve
from infer import generate, image_paths, to_record

from vllm import LLM, SamplingParams


def log(msg):
    print(time.strftime("[%Y-%m-%d %H:%M:%S]"), msg, flush=True)


def load_done(path):
    """이미 저장된 줄을 읽고, 중단으로 잘린 마지막 줄은 파일에서 지운다."""
    if not path.exists():
        return {}
    done, good = {}, 0
    with open(path, "rb") as f:
        for line in f:
            if not line.endswith(b"\n"):
                break
            r = json.loads(line)
            done[r["name"]] = {k: r[k] for k in ("name", "text", "flags", "scores", "json_kind")}
            good += len(line)
    os.truncate(path, good)
    return done


def run_stage(title, llm, sampling, names, path, batch, done, should_stop=lambda: False,
              version=prompting.FROZEN):
    """배치마다 저장한다. should_stop()이 참이 되면 저장을 마친 배치 뒤에서 멈춘다."""
    todo = [n for n in names if n not in done]
    log(f"{title}: 전체 {len(names)}, 완료 {len(names) - len(todo)}, 남음 {len(todo)}")
    start = time.perf_counter()
    with open(path, "a", encoding="utf-8") as f:
        for i in range(0, len(todo), batch):
            part = todo[i:i + batch]
            outputs = generate(llm, sampling, image_paths(part), version)
            for name, o in zip(part, outputs, strict=True):
                rec, lps = to_record(name, o)
                f.write(json.dumps({**rec, **(lps or {})}, ensure_ascii=False, separators=(",", ":")) + "\n")
                done[name] = {k: rec[k] for k in ("name", "text", "flags", "scores", "json_kind")}
            f.flush()
            os.fsync(f.fileno())
            n = i + len(part)
            rate = n / (time.perf_counter() - start)
            bad = sum(r["json_kind"] != "pure" for r in done.values())
            log(f"{title}: {len(names) - len(todo) + n}/{len(names)}, {rate:.2f}장/초, "
                f"남은 시간 {(len(todo) - n) / rate / 60:.0f}분, 순수 JSON 아님 {bad}")
            if should_stop():
                break
    return done


def main():
    cfg = load_config("training")["train"]
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--split", default=cfg["split"])
    p.add_argument("--n", type=int, default=cfg["n"])
    p.add_argument("--batch", type=int, default=200)
    a = p.parse_args()

    out = resolve(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    names = read_split(a.split)[:a.n]
    assert len(names) == a.n
    missing = [x for x in image_paths(names) if not x.is_file()]
    assert not missing, f"이미지 없음: {missing[:3]}"

    # 이어서 실행할 때 프롬프트나 설정이 다르면 섞이지 않도록 멈춘다.
    meta = {"prompt_version": prompting.FROZEN, "prompt_sha256": prompting.FROZEN_SHA256, "split": a.split,
            "llm_kwargs": rc.llm_kwargs("teacher_labeling"), "chat_template_kwargs": rc.CHAT_TEMPLATE_KWARGS,
            "labeling": rc.CONFIG["tasks"]["teacher_labeling"],
            "regeneration": rc.CONFIG["tasks"]["teacher_regeneration"]}
    meta_path = Path(f"{out}_meta.json")
    if meta_path.exists():
        assert json.loads(meta_path.read_text()) == meta, "이전 실행과 설정이 다름"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2))

    raw_path, regen_path = Path(f"{out}_raw_logprobs.jsonl"), Path(f"{out}_regen.jsonl")
    raw, regen = load_done(raw_path), load_done(regen_path)
    log(f"시작 pid={os.getpid()} 프롬프트 {prompting.FROZEN} {prompting.FROZEN_SHA256[:12]}")
    llm = LLM(**meta["llm_kwargs"])
    raw = run_stage("라벨링", llm, SamplingParams(**rc.sampling_kwargs("teacher_labeling")), names, raw_path, a.batch, raw)
    redo = [n for n in names if raw[n]["json_kind"] != "pure"]
    regen = run_stage("스키마 재생성", llm, SamplingParams(**rc.sampling_kwargs("teacher_regeneration", prompting.SCHEMA)),
                      redo, regen_path, a.batch, regen)

    tmp = Path(f"{out}.jsonl.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for n in names:
            hard_only = n in set(redo)
            r = regen[n] if hard_only else raw[n]
            assert r["json_kind"] == "pure", f"재생성도 순수 JSON이 아님: {n}"
            assert hard_only or None not in r["scores"].values(), f"점수 없음: {n}"
            f.write(json.dumps({"name": n, "text": r["text"], "flags": r["flags"],
                                "scores": None if hard_only else r["scores"], "hard_label_only": hard_only},
                               ensure_ascii=False) + "\n")
    tmp.replace(f"{out}.jsonl")
    log(f"완료: {len(names)}장, hard_label_only {len(redo)}장 -> {out}.jsonl")


if __name__ == "__main__":
    main()
