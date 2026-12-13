"""configs/prompts.yaml 프롬프트, 출력 JSON 스키마, 출력 해석. 라벨링·학습·평가가 공용으로 사용."""
import hashlib
import json
import math
import re
from pathlib import Path

import yaml

_CONFIGS = Path(__file__).resolve().parents[1] / "configs"
_load = lambda name: yaml.safe_load((_CONFIGS / name).read_text(encoding="utf-8"))

_FILE = _load("prompts.yaml")
PROMPTS = _FILE["edge_case"]  # 버전 -> 프롬프트
FROZEN, FROZEN_SHA256 = _FILE["frozen"]["version"], _FILE["frozen"]["sha256"]
assert hashlib.sha256(PROMPTS[FROZEN].encode()).hexdigest() == FROZEN_SHA256, "확정된 프롬프트가 바뀌었음"
_RULES = _load("edge_cases.yaml")
CATEGORIES = {c: v["flags"] for c, v in _RULES["categories"].items()}
# 출력 키 순서는 프롬프트의 키 목록 줄을 따른다.
_KEY_LISTS = {v: next((ks for ks in (line.split(", ") for line in text.splitlines())
                       if sorted(ks) == sorted(_RULES["flags"])), None) for v, text in PROMPTS.items()}
FLAGS = next(iter(_KEY_LISTS.values()))
assert FLAGS and all(ks == FLAGS for ks in _KEY_LISTS.values()), "프롬프트 버전의 키 목록이 edge_cases.yaml 또는 서로 다름"

SCHEMA = {"type": "object", "properties": {f: {"type": "boolean"} for f in FLAGS},
          "required": FLAGS, "additionalProperties": False}
_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.S)


def build_messages(image, version):
    return [{"role": "user", "content": [{"type": "image_pil", "image_pil": image},
                                         {"type": "text", "text": PROMPTS[version]}]}]


def to_categories(flags):
    return {c: any(flags[f] for f in fs) for c, fs in CATEGORIES.items()}


def parse_output(text):
    """평가와 KD 데이터가 함께 쓰는 해석기. dict를 돌려준다.

    flags: 해석한 값 또는 None, error: 오류 또는 None, json: 해석에 쓴 JSON 문자열 또는 None
    kind: "pure"(코드블록을 벗기면 전체가 JSON), "embedded"(설명 글 속의 JSON), None(쓸 수 있는 JSON 없음)
    평가는 pure와 embedded를 모두 쓰고, KD 학습 데이터는 pure만 쓴다.
    """
    m = _FENCE.match(text)
    body = (m.group(1) if m else text).strip()
    error = "JSON 없음"
    for i in (i for i, ch in enumerate(text) if ch == "{"):
        try:
            obj, end = json.JSONDecoder().raw_decode(text, i)
        except json.JSONDecodeError:
            continue
        if list(obj) != FLAGS:
            error = "키 목록 또는 순서가 다름"
        elif not all(isinstance(v, bool) for v in obj.values()):
            error = "true/false가 아닌 값"
        else:
            raw = text[i:end]
            return {"flags": obj, "error": None, "json": raw, "kind": "pure" if raw == body else "embedded"}
    return {"flags": None, "error": error, "json": None, "kind": None}


def flag_scores(json_text, tokens, top):
    """flag별 p(true)/(p(true)+p(false)). 값을 시작하는 토큰 위치의 상위 logprob에서 계산.

    json_text: parse_output이 고른 JSON, tokens: 생성된 토큰 문자열,
    top: 위치별 [(토큰 문자열, logprob), ...]. 계산할 수 없으면 None.
    """
    out = dict.fromkeys(FLAGS)
    joined = "".join(tokens)
    begin = joined.find(json_text) if json_text else -1
    if begin < 0:
        return out
    starts = [i for i, t in enumerate(tokens) for _ in t]
    for f in FLAGS:
        m = re.compile(rf'"{f}"\s*:\s*(true|false)').search(joined, begin)
        p = {"true": 0.0, "false": 0.0}
        for tok, lp in top[starts[m.start(1)]]:
            if tok.strip() in p:
                p[tok.strip()] += math.exp(lp)
        if sum(p.values()) > 0:
            out[f] = p["true"] / (p["true"] + p["false"])
    return out
