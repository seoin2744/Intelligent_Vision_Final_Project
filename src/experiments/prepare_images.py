"""분할 이미지 존재 확인 -> data/images/ 복사 -> docs/data_split_report.md"""
import shutil
import subprocess
from itertools import combinations
from pathlib import Path

from common import ROOT, load_config, md_table, read_gt, read_split, resolve

COPY = ["train_pool_ordered", "dev", "rare_holdout"]
SPLITS = ["test", "test_rare", "rare_holdout", "dev", "train_pool_ordered"]


def main():
    data, cfg, rules = load_config("data"), load_config("splits"), load_config("edge_cases")
    flags, cats = list(rules["flags"]), list(rules["categories"])
    train, val = ({r["name"]: r for r in read_gt(s)} for s in ("train", "val"))
    assert not train.keys() & val.keys()
    gt = {**train, **val}
    splits = {s: read_split(s) for s in SPLITS}

    ok = {n: Path(gt[n]["image"]).is_file() and Path(gt[n]["image"]).stat().st_size > 0
          for n in set().union(*splits.values())}
    missing = {s: [n for n in items if not ok[n]] for s, items in splits.items()}

    dst_dir = resolve(data["image_copy_dir"])
    dst_dir.mkdir(parents=True, exist_ok=True)
    wanted = sorted(set().union(*(splits[s] for s in COPY)))
    for n in wanted:
        src, dst = Path(gt[n]["image"]), dst_dir / n
        if ok[n] and not (dst.is_file() and dst.stat().st_size == src.stat().st_size):
            shutil.copy2(src, dst)
    good = [n for n in wanted if ok[n] and (dst_dir / n).stat().st_size == Path(gt[n]["image"]).stat().st_size]
    extra = {p.name for p in dst_dir.iterdir()} - set(wanted)
    size_mb = sum((dst_dir / n).stat().st_size for n in good) / 1e6

    columns = {s: splits[s] for s in SPLITS if s != "train_pool_ordered"}
    for k in cfg["train_pool_ordered"]["report_prefixes"]:
        columns[f"pool 앞 {k:,}"] = splits["train_pool_ordered"][:k]
    count = lambda items, key, f: f"{sum(gt[n][key][f] for n in items):,}"
    rows = [["**장수**", *(f"**{len(v):,}**" for v in columns.values())]]
    rows += [[f, *(count(v, "flags", f) for v in columns.values())] for f in flags]
    rows += [["flag 없음", *(f"{sum(not any(gt[n]['flags'].values()) for n in v):,}" for v in columns.values())]]
    cat_rows = [[c, *(count(v, "categories", c) for v in columns.values())] for c in cats]

    hold, dev = set(splits["rare_holdout"]), set(splits["dev"])
    g = cfg["train_pool_ordered"]
    head = splits["train_pool_ordered"][:g["guarantee_at"]]
    g_rows = []
    for f in flags:
        total = sum(r["flags"][f] for r in train.values())
        h, d = (sum(gt[n]["flags"][f] for n in s) for s in (hold, dev))
        need = min(total - h - d, g["min_positives"])
        got = sum(gt[n]["flags"][f] for n in head)
        g_rows.append([f, f"{total:,}", h, d, f"{total - h - d:,}", need, got, "통과" if got >= need else "실패"])

    pairs = [[f"{a} / {b}", len(set(splits[a]) & set(splits[b]))] for a, b in combinations(COPY, 2)]
    pairs += [[f"{s} / val 전체", len(set(splits[s]) & val.keys())] for s in COPY]
    pairs += [["test_rare / train_pool_ordered", len(set(splits["test_rare"]) & set(splits["train_pool_ordered"]))],
              ["test_rare / dev", len(set(splits["test_rare"]) & dev)]]
    n_val = sum(n in val for n in splits["test_rare"])
    df = subprocess.run(["df", "-h", "/"], capture_output=True, text=True, check=True).stdout.strip()

    out = ["# 데이터 분할 보고서", "",
           f"- seed {cfg['seed']}, 설정: `configs/splits.yaml`, 목록: `data/splits/*.txt`",
           f"- `test_rare` = rare_holdout {len(hold):,}장 + val의 희귀 flag 양성 {n_val:,}장. "
           "이 val 이미지는 `test`에도 들어 있습니다.",
           "- 학습 목록은 `train_pool_ordered.txt` 하나이며 앞에서부터 N장을 잘라 씁니다.", "",
           "## 장수와 flag별 양성 수", "", md_table(["", *columns], rows), "",
           "## 대분류별 양성 수", "", md_table(["", *columns], cat_rows), "",
           f"## 학습 목록 앞 {g['guarantee_at']:,}장의 최소 양성 수", "",
           f"필요 = min(남은 양성 수, {g['min_positives']}). 남은 양성 = train 전체 - rare_holdout - dev.", "",
           md_table(["flag", "train 전체", "rare_holdout", "dev", "남은 양성", "필요", "실제", "결과"], g_rows), "",
           "## 겹침 검사 (겹치는 이미지 수)", "", md_table(["분할 쌍", "겹침"], pairs), "",
           "## 이미지 파일", "",
           md_table(["분할", "누락"], [[s, len(m)] for s, m in missing.items()]), "",
           f"- `data/images/` 복사: {len(good):,} / {len(wanted):,}장, {size_mb:,.0f} MB, 목록에 없는 파일 {len(extra)}개",
           "- val 이미지는 복사하지 않고 원래 위치에서 읽습니다.", "",
           "## 루트 디스크 (복사 후)", "", "```", df, "```", ""]
    (ROOT / "docs" / "data_split_report.md").write_text("\n".join(out), encoding="utf-8")

    assert not any(missing.values()) and len(good) == len(wanted), "누락 또는 복사 실패 이미지 있음"
    assert all(n == 0 for _, n in pairs), "겹침 있음"


if __name__ == "__main__":
    main()
