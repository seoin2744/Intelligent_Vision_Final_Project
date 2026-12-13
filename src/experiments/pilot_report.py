"""outputs/pilot/{teacher,student}* -> outputs/pilot/report.md, outputs/pilot/metrics.json (docs/pilot.md는 이후 결정을 직접 덧붙인 문서라 덮어쓰지 않음)"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ROOT, load_config, md_table, read_gt, read_split
from metrics import average_precision, prf
from prompting import CATEGORIES, FLAGS, to_categories

PILOT = ROOT / "outputs" / "pilot"
MODELS = ["teacher", "student"]
ALL_FALSE = dict.fromkeys(FLAGS, False)


def fmt(x):
    return "-" if x is None else f"{x:.3f}"


def mean(xs):
    xs = [x or 0 for x in xs]  # 정의되지 않는 값(양성 예측 없음)은 0으로 계산
    return sum(xs) / len(xs)


def main():
    names = read_split("dev")
    gt = {r["name"]: r for r in read_gt("train")}
    pred, meta, res = {}, {}, {}
    for m in MODELS:
        rows = [json.loads(line) for line in open(PILOT / f"{m}.jsonl", encoding="utf-8")]
        assert [r["name"] for r in rows] == names
        pred[m] = rows
        meta[m] = json.loads((PILOT / f"{m}_meta.json").read_text())
        flags = [r["flags"] or ALL_FALSE for r in rows]
        res[m] = {"flags": {}, "categories": {}}
        for f in FLAGS:
            g = [gt[n]["flags"][f] for n in names]
            assert all(r["scores"][f] is not None for r in rows)
            res[m]["flags"][f] = {**prf(g, [x[f] for x in flags]),
                                  "ap": average_precision(g, [r["scores"][f] for r in rows])}
        for c in CATEGORIES:
            res[m]["categories"][c] = prf([gt[n]["categories"][c] for n in names],
                                          [to_categories(x)[c] for x in flags])
    (PILOT / "metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=2))

    t, s = res["teacher"], res["student"]
    npos = lambda key, k: sum(gt[n][key][k] for n in names)
    cells = lambda key, k, metrics: [fmt(r[key][k][x]) for x in metrics for r in (t, s)]
    four = ["precision", "recall", "f1", "ap"]
    flag_rows = [[f, npos("flags", f), *cells("flags", f, four)] for f in FLAGS]
    flag_rows.append(["**평균**", "", *(f"**{mean(r['flags'][f][x] for f in FLAGS):.3f}**" for x in four for r in (t, s))])
    err_rows = [[f, npos("flags", f), *(f"{r['flags'][f][x]}" for r in (t, s) for x in ("tp", "fp", "fn"))] for f in FLAGS]
    cat_rows = [[c, npos("categories", c), *cells("categories", c, ["precision", "recall", "f1"])] for c in CATEGORIES]
    cat_rows.append(["**평균 F1**", "", "", "", "", "", *(f"**{mean(r['categories'][c]['f1'] for c in CATEGORIES):.3f}**" for r in (t, s))])
    pair_head = lambda xs: [f"{m} {x}" for x in xs for m in ("T", "S")]

    rows_t = pred["teacher"]
    fails = [r for r in rows_t if r["error"]]
    fenced = sum(r["fenced"] for r in rows_t)
    n = len(names)

    # 오답 예시: teacher 오류가 많은 flag 5개에서 가장 확신하며 틀린 이미지를 하나씩
    order = sorted(FLAGS, key=lambda f: -(t["flags"][f]["fp"] + t["flags"][f]["fn"]))
    examples = []
    for f in order[:5]:
        wrong = [r for r in rows_t if r["flags"] and r["flags"][f] != gt[r["name"]]["flags"][f]
                 and r["name"] not in {e["name"] for _, e in examples}]
        if wrong:
            examples.append((f, max(wrong, key=lambda r: abs(r["scores"][f] - gt[r["name"]]["flags"][f]))))
    on = lambda d: ", ".join(f for f in FLAGS if d[f]) or "(모두 false)"
    ex_rows = [[r["name"], f, on(gt[r["name"]]["flags"]), on(r["flags"]), f"{r['scores'][f]:.3f}"] for f, r in examples]

    sizes = load_config("splits")["train_pool_ordered"]["report_prefixes"]
    minutes = lambda m, k: (k / meta[m]["images_per_s"] + meta[m]["load_s"]) / 60
    speed = [[m, f"{meta[m]['images_per_s']:.2f}", f"{meta[m]['infer_s']:.0f}초", f"{meta[m]['load_s']:.0f}초"] for m in MODELS]

    out = ["# Pilot: dev 200장", "",
           "- teacher: Qwen3.8-27B-INT4, 스키마 없음, greedy. student: Qwen3.5-2B zero-shot, 스키마 강제, greedy.",
           "- 프롬프트 `configs/prompts.yaml`, 실행 설정 `configs/runtime.yaml`, 원본 결과 `outputs/pilot/`",
           "- 표의 T = teacher, S = student. 예측은 모델이 출력한 true/false, AP는 p(true)/(p(true)+p(false)) 점수로 계산.",
           "- precision의 `-`는 양성 예측이 하나도 없다는 뜻이며, 평균에서는 0으로 계산.",
           f"- teacher 파싱 실패 {len(fails)}장은 precision/recall/F1에서 모두 false로 계산. AP에는 출력 안의 값 위치 점수를 사용.",
           "- dev는 희귀 flag를 일부러 더 넣은 분할이라 precision과 AP는 실제 주행 분포의 값이 아님.", "",
           "## flag별 성능", "", md_table(["flag", "양성", *pair_head(["P", "R", "F1", "AP"])], flag_rows), "",
           "### 맞은 수와 틀린 수", "",
           md_table(["flag", "양성", "T 정탐", "T 오탐", "T 미탐", "S 정탐", "S 오탐", "S 미탐"], err_rows), "",
           "## 대분류별 성능", "", md_table(["대분류", "양성", *pair_head(["P", "R", "F1"])], cat_rows), "",
           "## teacher JSON 파싱", "",
           f"- 코드블록(```` ```json ````)을 벗긴 뒤 파싱 실패: **{len(fails)} / {n} ({100 * len(fails) / n:.1f}%)**",
           f"- 코드블록으로 감싼 출력: {fenced} / {n}. 출력 전체를 그대로 JSON으로 읽으면 "
           f"{fenced + len(fails)} / {n}장이 실패하므로 코드블록 제거가 필요함.", ""]
    for r in fails[:5]:
        out += [f"실패 예시 `{r['name']}` ({r['error']}):", "", "~~~text", r["text"], "~~~", ""]
    out += ["## 처리 속도", "",
            md_table(["모델", "장/초", f"{n}장 추론", "모델 로드"], speed), "",
            "teacher 라벨링 예상 시간 (로드 포함, 이번 속도가 유지된다고 가정):", "",
            md_table(["N", "예상 시간"], [[f"{k:,}", f"{minutes('teacher', k):.0f}분 ({minutes('teacher', k) / 60:.1f}시간)"] for k in sizes]), "",
            "## teacher 오답 예시", "",
            "teacher 오류가 많은 flag 5개에서, 가장 확신하며 틀린 이미지를 하나씩 골랐음.", "",
            md_table(["이미지", "기준 flag", "GT 양성", "teacher 양성", "teacher 점수"], ex_rows), ""]
    (PILOT / "report.md").write_text("\n".join(out), encoding="utf-8")


if __name__ == "__main__":
    main()
