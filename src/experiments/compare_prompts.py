"""dev에서 프롬프트 v1(outputs/pilot)과 v2(outputs/pilot_v2) 비교 -> outputs/pilot_v2/compare.json, 표준 출력.

점수가 없는 이미지(출력에 JSON이 없음)의 AP 처리:
  A (기준): 그 이미지의 모든 flag 점수를 0으로 계산
  B (참고): 그 이미지를 v1, v2 AP에서 모두 제외
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ROOT, md_table, read_gt, read_split
from metrics import average_precision, prf
from prompting import CATEGORIES, FLAGS, parse_output, to_categories

RUNS = {"v1": "pilot", "v2": "pilot_v2"}
MODELS = ["teacher", "student"]
CHANGED = ["dark", "tunnel", "tunnel_exposure", "windshield_contamination"]
A3 = "windshield_contamination"


def load(version, model):
    path = ROOT / "outputs" / RUNS[version] / f"{model}.jsonl"
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    return {r["name"]: {**r, "flags": (p := parse_output(r["text"]))["flags"], "error": p["error"], "json_kind": p["kind"]}
            for r in rows}


def flags_of(row):
    return row["flags"] or dict.fromkeys(FLAGS, False)


def no_score(row):
    return any(row["scores"][k] is None for k in FLAGS)


def ap_table(gt, rows, names):
    score = lambda n, k: 0.0 if no_score(rows[n]) else rows[n]["scores"][k]
    return {k: average_precision([gt[n]["flags"][k] for n in names], [score(n, k) for n in names]) for k in FLAGS}


def evaluate(gt, rows, names):
    """이미지는 name으로, flag는 키 이름으로 GT와 짝짓는다. AP는 A 방식."""
    ap = ap_table(gt, rows, names)
    f = {k: {**prf([gt[n]["flags"][k] for n in names], [flags_of(rows[n])[k] for n in names]),
             "ap": ap[k]}
         for k in FLAGS}
    c = {k: prf([gt[n]["categories"][k] for n in names], [to_categories(flags_of(rows[n]))[k] for n in names])
         for k in CATEGORIES}
    avg = lambda xs: sum(x or 0 for x in xs) / len(xs)
    return {"flags": f, "categories": c,
            "cat_f1": avg([c[k]["f1"] for k in c]), "cat_f1_no_a3": avg([c[k]["f1"] for k in c if k != A3]),
            "ap": avg([f[k]["ap"] for k in f]), "ap_no_a3": avg([f[k]["ap"] for k in f if k != A3])}


def tunnel_state(flags):
    a, b = flags["tunnel"], flags["tunnel_exposure"]
    return "둘 다" if a and b else "tunnel" if a else "tunnel_exposure" if b else "없음"


def main():
    names = read_split("dev")
    gt = {r["name"]: r for r in read_gt("train") if r["name"] in set(names)}
    rows = {(m, v): load(v, m) for m in MODELS for v in RUNS}
    assert all(r.keys() == set(names) for r in rows.values())
    res = {k: evaluate(gt, r, names) for k, r in rows.items()}

    # 이미지 순서와 키 순서를 섞어도 결과가 같아야 한다.
    rng = random.Random(0)
    mix = lambda d: dict(rng.sample(list(d.items()), len(d)))
    for k, r in rows.items():
        shuffled = {n: {**x, "flags": x["flags"] and mix(x["flags"]), "scores": mix(x["scores"])} for n, x in mix(r).items()}
        assert evaluate({n: {**x, "flags": mix(x["flags"])} for n, x in gt.items()}, shuffled, rng.sample(names, len(names))) == res[k]
    print("키 이름 기준 매칭 검사 통과\n")

    fmt = lambda x: "-" if x is None else f"{x:.3f}"
    for m in MODELS:
        a, b = res[m, "v1"], res[m, "v2"]
        print(f"## {m} flag별\n\n" + md_table(
            ["flag", "양성", *(f"{x} {v}" for x in ("P", "R", "F1", "AP") for v in RUNS)],
            [[k, sum(gt[n]["flags"][k] for n in names),
              *(fmt(r["flags"][k][x]) for x in ("precision", "recall", "f1", "ap") for r in (a, b))] for k in FLAGS]) + "\n")
        print(md_table([m, "v1", "v2"], [
            *([f"{c} F1", fmt(a["categories"][c]["f1"]), fmt(b["categories"][c]["f1"])] for c in CATEGORIES),
            *([lab, fmt(a[k]), fmt(b[k])] for lab, k in (("대분류 평균 F1", "cat_f1"), ("대분류 평균 F1 (A3 제외)", "cat_f1_no_a3"),
                                                        ("flag 평균 AP", "ap"), ("flag 평균 AP (A3 제외)", "ap_no_a3"))),
            ["파싱 실패", *(sum(r["error"] is not None for r in rows[m, v].values()) for v in RUNS)],
            ["dark 오탐", a["flags"]["dark"]["fp"], b["flags"]["dark"]["fp"]]]) + "\n")
        states = ["tunnel", "tunnel_exposure", "둘 다", "없음"]
        conf = {v: Counter((tunnel_state(gt[n]["flags"]), tunnel_state(flags_of(rows[m, v][n]))) for n in names) for v in RUNS}
        print(md_table([f"{m} 터널 GT", *(f"{v} {s}" for v in RUNS for s in states)],
                       [[g, *(conf[v][g, s] for v in RUNS for s in states)] for g in ("tunnel", "tunnel_exposure", "없음")]) + "\n")
        out = []
        for k in FLAGS:
            p = {v: {n: flags_of(rows[m, v][n])[k] for n in names} for v in RUNS}
            ch = [n for n in names if p["v1"][n] != p["v2"][n]]
            fixed = sum(p["v2"][n] == gt[n]["flags"][k] for n in ch)
            out.append([k + (" (정의 변경)" if k in CHANGED else ""), len(ch), fixed, len(ch) - fixed,
                        *(f"{r['flags'][k]['tp']}/{r['flags'][k]['fp']}/{r['flags'][k]['fn']}" for r in (a, b))])
        any_ch = sum(flags_of(rows[m, "v1"][n]) != flags_of(rows[m, "v2"][n]) for n in names)
        print(f"{m}: 출력이 바뀐 이미지 {any_ch}장\n\n" +
              md_table([m, "바뀐 이미지", "오답→정답", "정답→오답", "v1 TP/FP/FN", "v2 TP/FP/FN"], out) + "\n")
        rng = random.Random(42)
        diffs = {"ap": [], "cat_f1": []}
        while len(diffs["ap"]) < 2000:
            s = [rng.choice(names) for _ in names]
            x, y = (evaluate(gt, rows[m, v], s) for v in RUNS)
            for k in diffs:
                diffs[k].append(y[k] - x[k])
        for k, d in diffs.items():
            d.sort()
            print(f"{m} {k} v2-v1: {b[k] - a[k]:+.4f}, 95% 구간 [{d[50]:+.3f}, {d[1949]:+.3f}]")
        print()
    mean = lambda d, skip=(): sum(x for k, x in d.items() if k not in skip) / sum(k not in skip for k in d)
    ap_b = {}
    for m in MODELS:
        drop = {n for n in names if any(no_score(rows[m, v][n]) for v in RUNS)}
        kept = [n for n in names if n not in drop]
        for v in RUNS:
            ap_b[m, v] = ap_table(gt, rows[m, v], kept)
        b1, b2 = ap_b[m, "v1"], ap_b[m, "v2"]
        print(f"B 방식 {m}: 제외 {sorted(drop)}, flag 평균 AP {mean(b1):.4f} -> {mean(b2):.4f} ({mean(b2) - mean(b1):+.4f}), "
              f"A3 제외 {mean(b1, [A3]):.4f} -> {mean(b2, [A3]):.4f}")
        print("  " + ", ".join(f"{k} {b1[k]:.3f}->{b2[k]:.3f}" for k in FLAGS))
        print(f"A 방식 {m}: {res[m, 'v1']['ap']:.4f} -> {res[m, 'v2']['ap']:.4f}")
    dark_down = res["teacher", "v2"]["flags"]["dark"]["fp"] < res["teacher", "v1"]["flags"]["dark"]["fp"]
    bm = {v: mean(ap_b["teacher", v]) for v in RUNS}
    print("B 규칙:", "AP 조건", bm["v2"] >= bm["v1"] - 0.01, "->", "v2" if bm["v2"] >= bm["v1"] - 0.01 and dark_down else "v1")
    t1, t2 = res["teacher", "v1"], res["teacher", "v2"]
    ok_ap, ok_fp = t2["ap"] >= t1["ap"] - 0.01, t2["flags"]["dark"]["fp"] < t1["flags"]["dark"]["fp"]
    print("A 규칙:", "AP 조건", ok_ap, "/ dark 오탐 감소", ok_fp, "->", "v2" if ok_ap and ok_fp else "v1")
    (ROOT / "outputs/pilot_v2/compare.json").write_text(
        json.dumps({**{f"{m}_{v}": r for (m, v), r in res.items()}, "ap_B": {f"{m}_{v}": x for (m, v), x in ap_b.items()}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
