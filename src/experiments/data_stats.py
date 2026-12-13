"""data/gt_*.jsonl -> docs/data_stats.md"""
from collections import Counter

from common import ROOT, load_config, md_table, read_gt


def main():
    rules = load_config("edge_cases")
    flags = list(rules["flags"])
    gt = {s: read_gt(s) for s in ("train", "val")}
    pct = lambda n, d: f"{100 * n / d:.2f}%" if d else "-"

    def pos(split, key, name):
        return [r for r in gt[split] if r[key][name]]

    def rate_rows(key, names):
        rows = []
        for n in names:
            row = [n]
            for s in gt:
                k = len(pos(s, key, n))
                row += [f"{k:,}", pct(k, len(gt[s]))]
            rows.append(row)
        return rows

    head = ["train 양성", "train 비율", "val 양성", "val 비율"]
    out = ["# 데이터 통계", "",
           f"- 라벨이 있는 이미지: train {len(gt['train']):,}장, val {len(gt['val']):,}장",
           "- 규칙: `configs/edge_cases.yaml`, 생성: `src/experiments/data_stats.py`", "",
           "## flag별 양성", "", md_table(["flag", *head], rate_rows("flags", flags)), "",
           "## 대분류별 양성", "", md_table(["대분류", *head], rate_rows("categories", rules["categories"])), ""]

    rows = []
    for label, test in (("flag 0개", lambda n: n == 0), ("flag 1개", lambda n: n == 1), ("flag 2개 이상", lambda n: n > 1)):
        row = [label]
        for s in gt:
            k = sum(test(sum(r["flags"].values())) for r in gt[s])
            row += [f"{k:,}", pct(k, len(gt[s]))]
        rows.append(row)
    out += ["## 이미지당 양성 flag 수", "",
            md_table(["구분", "train 장수", "train 비율", "val 장수", "val 비율"], rows), ""]

    for s in gt:
        out += [f"## flag 쌍별 동시 양성 수 ({s})", "", "대각선은 해당 flag의 전체 양성 수입니다.", "",
                md_table(["flag", *flags],
                         [[a, *(f"{sum(r['flags'][a] and r['flags'][b] for r in gt[s]):,}" for b in flags)]
                          for a in flags]), ""]

    rows = []
    for n in [*flags, None]:
        row = [n or "(전체 이미지)"]
        for s in gt:
            p = pos(s, "flags", n) if n else gt[s]
            c = Counter(r["time_of_day"] for r in p)
            row += [f"{c['night']:,} / {len(p):,}", pct(c["night"], len(p))]
        rows.append(row)
    out += ["## flag별 양성 중 night 비율", "", "Context 라벨의 `time_of_day == night` 기준입니다.", "",
            md_table(["flag", "train night / 양성", "train 비율", "val night / 양성", "val 비율"], rows), ""]
    (ROOT / "docs" / "data_stats.md").write_text("\n".join(out), encoding="utf-8")


if __name__ == "__main__":
    main()
