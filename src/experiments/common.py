"""데이터 준비 스크립트 공용 함수."""
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(name):
    return yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text(encoding="utf-8"))


def resolve(path):
    p = Path(path).expanduser()
    return p if p.is_absolute() else ROOT / p


def read_gt(split):
    with open(resolve(load_config("data")["gt"][split]), encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def read_split(name):
    return (resolve(load_config("data")["splits_dir"]) / f"{name}.txt").read_text().split()


def image_paths(names):
    """data/images/ 복사본이 있으면 그것을, 없으면 원래 위치를 쓴다."""
    copies = resolve(load_config("data")["image_copy_dir"])
    original = {r["name"]: r["image"] for s in ("train", "val") for r in read_gt(s)}
    return [copies / n if (copies / n).is_file() else Path(original[n]) for n in names]


def md_table(header, rows):
    lines = [header, ["---"] + ["---:"] * (len(header) - 1), *rows]
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in lines)
