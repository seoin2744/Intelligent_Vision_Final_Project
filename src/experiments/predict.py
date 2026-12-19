"""평가 분할 예측. 배치마다 저장하며, 중단되면 같은 명령으로 이어서 실행한다. 지표는 계산하지 않는다.

    python src/experiments/predict.py --task student_eval --splits test_rare test --out outputs/predictions/zeroshot
    python src/experiments/predict.py --task teacher_labeling --splits test_rare test --out outputs/predictions/teacher

일시정지: touch outputs/predictions/PAUSE (진행 중인 배치를 저장한 뒤 종료 코드 75로 끝남)
{out}/{split}_raw_logprobs.jsonl  출력과 토큰별 상위 logprob (배치마다 추가)
{out}/{split}.jsonl               출력, flag, 점수만 모은 파일 (분할이 끝나면 작성)
"""
import argparse
import fcntl
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runtime_config as rc  # vllm보다 먼저: 환경변수 적용
import prompting
from common import read_split, resolve
from infer import image_paths
from label_teacher import load_done, log, run_stage

from vllm import LLM, SamplingParams

PAUSED = 75


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True, choices=["student_eval", "teacher_labeling"])
    p.add_argument("--splits", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--prompt", default=prompting.FROZEN, choices=list(prompting.PROMPTS), help="프롬프트 버전 (기본: 확정 버전)")
    p.add_argument("--model", help="학습된 체크포인트 경로")
    p.add_argument("--batch", type=int, default=200)
    p.add_argument("--limit", type=int, help="시험용: 분할마다 앞에서 N장")
    p.add_argument("--gpu-util", type=float, help="시험용: 학습과 GPU를 같이 쓸 때 메모리 비율")
    p.add_argument("--pause-file", default="outputs/predictions/PAUSE")
    a = p.parse_args()

    out, pause = resolve(a.out), resolve(a.pause_file)
    out.mkdir(parents=True, exist_ok=True)
    lock = open(out / ".lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # 같은 출력 폴더에 두 작업이 동시에 쓰지 못하게 함

    meta = {"prompt_version": a.prompt, "prompt_sha256": hashlib.sha256(prompting.PROMPTS[a.prompt].encode()).hexdigest(),
            "llm_kwargs": rc.llm_kwargs(a.task, a.model), "chat_template_kwargs": rc.CHAT_TEMPLATE_KWARGS,
            "task": rc.CONFIG["tasks"][a.task]}
    if a.gpu_util:
        meta["llm_kwargs"]["gpu_memory_utilization"] = a.gpu_util
    meta_path = out / "meta.json"
    if meta_path.exists():
        assert json.loads(meta_path.read_text()) == meta, "이전 실행과 설정이 다름"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2))

    jobs = []
    for split in a.splits:
        names = read_split(split)[:a.limit]
        missing = [x for x in image_paths(names) if not x.is_file()]
        assert not missing, f"이미지 없음: {missing[:3]}"
        raw = out / f"{split}_raw_logprobs.jsonl"
        jobs.append((split, names, raw, load_done(raw)))
    log(f"시작 pid={os.getpid()} {a.task} 프롬프트 {a.prompt}, "
        + ", ".join(f"{s} {len(d)}/{len(n)}" for s, n, _, d in jobs))

    llm = None
    for split, names, raw, done in jobs:
        if len(done) < len(names):
            if llm is None:
                llm = LLM(**meta["llm_kwargs"])
                schema = prompting.SCHEMA if meta["task"]["structured_outputs"] == "json_schema" else None
                sampling = SamplingParams(**rc.sampling_kwargs(a.task, schema))
            done = run_stage(split, llm, sampling, names, raw, a.batch, done, pause.exists, a.prompt)
            if len(done) < len(names):
                log(f"일시정지: {split} {len(done)}/{len(names)} 저장됨")
                sys.exit(PAUSED)
        tmp = out / f"{split}.jsonl.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            for n in names:
                f.write(json.dumps(done[n], ensure_ascii=False) + "\n")
        tmp.replace(out / f"{split}.jsonl")
        log(f"완료: {split} {len(names)}장")


if __name__ == "__main__":
    main()
