"""후속 실험 2 분석 (CPU). 정의와 재표본 방식은 analyze.py와 같고, 기존 표와 문서는 건드리지 않는다.

    .venv/bin/python src/experiments/analyze_followup2.py

outputs/followup2/analysis/*.csv, docs/followup2.md의 표시 줄(MARK) 아래
"""
import json

import numpy as np

import analyze as an
from analyze import A3, CATS, CODE, CONDS, FLAGS, MIN_POS, PAIR_COLS, WeightedAP, ci, ci_text, emit, load_rows, mark, measure, num, summarize, to_cats
from common import ROOT, load_config, md_table, read_gt, read_split
from prompting import CATEGORIES

OUT, DOC = ROOT / "outputs/followup2", ROOT / "docs/followup2.md"
MARK = "<!-- 아래 표는 src/experiments/analyze_followup2.py가 생성. 직접 고치지 말 것 -->"
MODELS, VERSIONS = ("teacher", "student"), ("v3", "v4")
NEW, PAIRS = "gt_sft_random300", [("gt_sft_random300", "hard_kd"), ("gt_sft_random300", "gt_sft_300")]


def arrays(rows):
    """an.to_arrays와 같고, JSON이 없는 출력은 모두 false, 0점으로 계산 (pilot과 같음)."""
    return an.to_arrays([r if r["flags"] else {"flags": dict.fromkeys(FLAGS, False), "scores": None} for r in rows])


def e1(gt_rows):
    names = read_split("e1_eval3000")
    gt = np.array([[gt_rows[n]["flags"][f] for f in FLAGS] for n in names], dtype=bool)
    raw = {(m, v): load_rows(OUT / f"{m}_{v}/e1_eval3000.jsonl", names) for m in MODELS for v in VERSIONS}
    gc = to_cats(gt)
    # 열: 양성 20장 이상 flag와 대분류 4개. 대분류 점수는 하위 flag 점수의 최댓값 (docs/results.md 표 7과 같음)
    keep = [i for i in range(len(FLAGS)) if gt[:, i].sum() >= MIN_POS]
    labels = [FLAGS[i] for i in keep] + [f"{CODE[c]} {c}" for c in CATS]
    G = np.concatenate([gt[:, keep], gc], 1)
    P, X = {}, {}
    for k, rows in raw.items():
        pred, score = arrays(rows)
        P[k] = np.concatenate([pred[:, keep], to_cats(pred)], 1)
        X[k] = np.concatenate([score[:, keep], np.stack([score[:, [FLAGS.index(f) for f in CATEGORIES[c]]].max(1) for c in CATS], 1)], 1)
    point = {k: [measure(G[:, j], P[k][:, j], X[k][:, j]) for j in range(len(labels))] for k in raw}
    fns = {k: [WeightedAP(G[:, j], X[k][:, j]) for j in range(len(labels))] for k in raw}
    boot = {(k, m): [] for k in raw for m in ("f1", "ap")}
    for w in an.bootstrap_weights(len(gt)):
        pos = w @ G
        for k in raw:
            den = pos + w @ P[k]
            boot[k, "f1"].append(np.where(den > 0, 2 * (w @ (G & P[k])) / np.maximum(den, 1), 0))
            boot[k, "ap"].append([fn(w) for fn in fns[k]])
    boot = {k: np.array(v) for k, v in boot.items()}

    value = lambda m, v, j, key: point[m, v][j][key] or 0
    parts, csv_rows, cell = [], [], {}
    for key in ("f1", "ap"):
        table = []
        for j, label in enumerate(labels):
            line = [label, int(G[:, j].sum())]
            diffs = {}
            for m in MODELS:
                d = value(m, "v4", j, key) - value(m, "v3", j, key)
                diffs[m] = boot[(m, "v4"), key][:, j] - boot[(m, "v3"), key][:, j]
                lo, hi = ci(diffs[m])
                cell[label[:2], key, m] = (d, lo, hi)
                line += [num(value(m, "v3", j, key)), num(value(m, "v4", j, key)), ci_text(d, lo, hi)]
                csv_rows.append({"target": label, "positives": line[1], "metric": key, "model": m, "v3": value(m, "v3", j, key),
                                 "v4": value(m, "v4", j, key), "diff": d, "ci_low": lo, "ci_high": hi})
            d = cell[label[:2], key, "teacher"][0] - cell[label[:2], key, "student"][0]
            lo, hi = ci(diffs["teacher"] - diffs["student"])
            cell[label[:2], key, "gap"] = (d, lo, hi)
            csv_rows.append({"target": label, "positives": line[1], "metric": key, "model": "teacher - student", "v3": "", "v4": "", "diff": d, "ci_low": lo, "ci_high": hi})
            table.append(line + [ci_text(d, lo, hi)])
        parts += [f"### E1-{1 if key == 'f1' else 2}. {key.upper()}", md_table(
            ["대상", "양성", "teacher v3", "teacher v4", "teacher v4 − v3", "student v3", "student v4", "student v4 − v3", "변화의 차이 (teacher − student)"], table)]
    emit("E1_v3_v4", csv_rows)

    table, detail = [], []
    for j, label in enumerate(labels):
        for m in MODELS:
            a, b = point[m, "v3"][j], point[m, "v4"][j]
            table.append([label, m, *(f"{x['tp'] + x['fp']} (맞음 {x['tp']})" for x in (a, b)), num(a["precision"]), num(b["precision"]), num(a["recall"]), num(b["recall"])])
            detail += [{"target": label, "model": m, "prompt": v, **point[m, v][j]} for v in VERSIONS]
    emit("E1_detail", detail)
    parts += ["### E1-3. 양성 예측 수, precision, recall", md_table(["대상", "모델", "v3 양성 예측", "v4 양성 예측", "P v3", "P v4", "R v3", "R v4"], table)]
    absent = [i for i in range(len(FLAGS)) if i not in keep]
    parts += ["### E1-4. 표본에 양성이 없거나 적은 flag의 양성 예측 수", md_table(
        ["flag", "양성", *(f"{m} {v}" for m, v in raw)], [[FLAGS[i], int(gt[:, i].sum()), *(int(arrays(r)[0][:, i].sum()) for r in raw.values())] for i in absent])]
    base = {c: float(gc[:, i].mean()) for i, c in enumerate(CATS)}
    parts += ["모두 true로 답했을 때의 F1: " + ", ".join(f"{CODE[c]} {2 * b / (1 + b):.3f}" for c, b in base.items())
              + ". 같은 경우의 AP(양성 비율): " + ", ".join(f"{CODE[c]} {b:.3f}" for c, b in base.items()) + ".",
              "JSON을 읽지 못해 모두 false로 계산한 출력: " + ", ".join(f"{m} {v} {sum(not r['flags'] for r in rows)}장" for (m, v), rows in raw.items()) + "."]

    rose = {(c, k, m): cell[c, k, m][1] > 0 for c in ("A2", "A3") for k in ("f1", "ap") for m in MODELS}
    alike = {(c, k): cell[c, k, "gap"][1] <= 0 <= cell[c, k, "gap"][2] for c in ("A2", "A3") for k in ("f1", "ap")}
    verdict = md_table(["지표", "teacher 변화", "올랐나", "student 변화", "올랐나", "변화의 차이", "구간이 0을 포함하나"], [
        [f"{c} {k.upper()}", *(x for m in MODELS for x in (ci_text(*cell[c, k, m]), "예" if rose[c, k, m] else "아니요")),
         ci_text(*cell[c, k, "gap"]), "예" if alike[c, k] else "아니요"] for c, k in alike])
    parts = ["## 사전 예측 판정표", f"규칙은 문서 맨 위. 오른 칸 {sum(rose.values())}/8, 변화의 차이가 0과 구분되지 않는 칸 {sum(alike.values())}/4.", verdict,
             "## E1 표 (train에서 뽑은 3,000장)",
             f"v4 − v3은 같은 이미지를 {an.N_BOOT:,}회 재표본(seed {an.SEED})한 95% 백분위수 구간, `*` = 0을 포함하지 않음. 다중 비교 보정 없음. 대분류 AP의 점수는 하위 flag 점수의 최댓값.", *parts]
    return parts


def e2(gt_rows):
    names, rare = read_split("test"), read_split("test_rare")
    gt, rare_gt = (np.array([[gt_rows[n]["flags"][f] for f in FLAGS] for n in ns], dtype=bool) for ns in (names, rare))
    every = [*CONDS, "gt_sft_300", NEW]
    conds = ["zeroshot", "hard_kd", "gt_sft_300", NEW, "gt_sft", "teacher"]
    load = lambda split, ns: {c: arrays(load_rows(ROOT / f"outputs/predictions/{c}/{split}.jsonl", ns)) for c in every}
    data, rare_data = load("test", names), load("test_rare", rare)
    res = {c: summarize(gt, *data[c]) for c in every}
    S, _ = an.bootstrap(gt, data, res, every)
    npos, gc = gt.sum(0), to_cats(gt)
    emit("E2_test_summary", [*({"metric": f"{k}_f1", **{c: res[c]["cats"][k]["f1"] for c in conds}} for k in CATS),
                             *({"metric": k, **{c: res[c][k] for c in conds}} for k, _ in PAIR_COLS)])
    emit("E2_test_flags", [{"condition": NEW, "flag": f, "positives": int(npos[i]), **res[NEW]["flags"][f]} for i, f in enumerate(FLAGS)])
    train_gt = {c: [gt_rows[n]["flags"] for n in ns] for c, ns in (("gt_sft_300", read_split("train_pool_ordered")[:300]), (NEW, read_split("gt_random300")))}
    rows, rare_rows = [], []
    for f in load_config("splits")["rare_holdout"]["flags"]:
        i = FLAGS.index(f)
        n, line = int(rare_gt[:, i].sum()), []
        for c in conds:
            k = int((rare_gt[:, i] & rare_data[c][0][:, i]).sum())
            lo, hi = an.wilson(k, n)
            rare_rows.append({"flag": f, "condition": c, "hits": k, "positives": n, "recall": k / n, "ci_low": lo, "ci_high": hi})
            line.append(f"{k}/{n} = {k / n:.2f} [{lo:.2f}, {hi:.2f}]")
        rows.append([f, n, *line])
    emit("E2_test_rare_recall", rare_rows)
    return ["## E2 표 (test 10,000장, test_rare 407장)", "정의, 재표본, 표기는 docs/results.md 표 1, 2와 같음.",
            "### E2-1. 학습 300장의 양성 수", md_table(["조건", *FLAGS], [[c, *(sum(r[f] for r in rs) for f in FLAGS)] for c, rs in train_gt.items()]),
            "### E2-2. test 성능", md_table(["지표", "양성", *conds], [
                *([f"{CODE[k]} {k} F1", int(gc[:, i].sum()), *(num(res[c]["cats"][k]["f1"]) for c in conds)] for i, k in enumerate(CATS)),
                *([t, "", *(num(res[c][k]) for c in conds)] for k, t in PAIR_COLS)]), an.POST_HOC_METRIC,
            "### E2-3. 조건 간 차이 (paired bootstrap)", an.pair_rows("E2_bootstrap_pairs", PAIRS, res, S),
            "### E2-4. flag별 F1과 AP (test)", md_table(["flag", "양성", "지표", *conds], [
                [mark(f, npos[i]), int(npos[i]), k.upper(), *(num(res[c]["flags"][f][k]) for c in conds)] for k in ("f1", "ap") for i, f in enumerate(FLAGS)]),
            "### E2-5. test_rare recall", "맞은 수/양성 수와 Wilson 95% 구간.", md_table(["flag", "양성", *conds], rows)]


def main():
    an.OUT = OUT / "analysis"  # emit과 pair_rows가 기존 outputs/analysis에 쓰지 않게 함
    an.OUT.mkdir(parents=True, exist_ok=True)
    gt_rows = {r["name"]: r for s in ("train", "val") for r in read_gt(s)}
    tables = [*e1(gt_rows), *e2(gt_rows)]
    head = DOC.read_text(encoding="utf-8").split(MARK)[0].rstrip()
    DOC.write_text("\n\n".join([head, MARK, *tables]) + "\n", encoding="utf-8")
    print("완료:", DOC.relative_to(ROOT))


if __name__ == "__main__":
    main()
