"""configs/prompts.yaml 프롬프트, 출력 JSON 스키마, 출력 해석. 라벨링·학습·평가가 공용으로 사용."""
import json
import math
import re
from pathlib import Path

import yaml

_CONFIGS = Path(__file__).resolve().parents[1] / "configs"
_load = lambda name: yaml.safe_load((_CONFIGS / name).read_text(encoding="utf-8"))

PROMPT = _load("prompts.yaml")["edge_case"]["user"]
_RULES = _load("edge_cases.yaml")
CATEGORIES = {c: v["flags"] for c, v in _RULES["categories"].items()}
# 출력 키 순서는 프롬프트의 키 목록 줄을 따른다.
FLAGS = next((ks for ks in (line.split(", ") for line in PROMPT.splitlines())
              if sorted(ks) == sorted(_RULES["flags"])), None)
assert FLAGS, "프롬프트의 키 목록과 edge_cases.yaml의 flag가 다름"

SCHEMA = {"type": "object", "properties": {f: {"type": "boolean"} for f in FLAGS},
          "required": FLAGS, "additionalProperties": False}
_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.S)


def build_messages(image):
    return [{"role": "user", "content": [{"type": "image_pil", "image_pil": image},
                                         {"type": "text", "text": PROMPT}]}]


def to_categories(flags):
    return {c: any(flags[f] for f in fs) for c, fs in CATEGORIES.items()}


def parse_output(text):
    """(flags 또는 None, 오류 또는 None, 코드블록으로 감쌌는지)"""
    m = _FENCE.match(text)
    try:
        obj = json.loads(m.group(1) if m else text)
    except json.JSONDecodeError as e:
        return None, f"JSON 오류: {e}", bool(m)
    if not isinstance(obj, dict) or list(obj) != FLAGS:
        return None, "키 목록 또는 순서가 다름", bool(m)
    if not all(isinstance(v, bool) for v in obj.values()):
        return None, "true/false가 아닌 값", bool(m)
    return obj, None, bool(m)


def flag_scores(text, tokens, top):
    """flag별 p(true)/(p(true)+p(false)). 값을 시작하는 토큰 위치의 상위 logprob에서 계산.

    tokens: 생성된 토큰 문자열, top: 위치별 [(토큰 문자열, logprob), ...]. 계산할 수 없으면 None.
    """
    starts, pos = {}, 0
    for i, t in enumerate(tokens):
        for j in range(pos, pos + len(t)):
            starts[j] = i
        pos += len(t)
    joined = "".join(tokens)
    out = dict.fromkeys(FLAGS)
    for f in FLAGS:
        m = re.search(rf'"{f}"\s*:\s*(true|false)', joined)
        if not m:
            continue
        p = {"true": 0.0, "false": 0.0}
        for tok, lp in top[starts[m.start(1)]]:
            if tok.strip() in p:
                p[tok.strip()] += math.exp(lp)
        if sum(p.values()) > 0:
            out[f] = p["true"] / (p["true"] + p["false"])
    return out
