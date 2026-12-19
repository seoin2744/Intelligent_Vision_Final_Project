"""KD의 F1 상승이 임계값 때문인지 보는 post-hoc 진단. CPU만 사용하고 예측 파일은 읽기만 한다.

    .venv/bin/python src/experiments/diagnostics.py

outputs/diagnostics/*.csv  표
docs/diagnostics.md        표시 줄(MARK) 아래의 표만 새로 쓰고, 위쪽 글은 그대로 둔다.
"""
import csv

import numpy as np

from analyze import (A3, CATS, CODE, CONDS, MIN_POS, N_BOOT, SEED, bootstrap_weights, ci, ci_text, load_rows,
                     num, to_arrays, to_cats)
from common import ROOT, md_table, read_gt, read_split
from prompting import CATEGORIES, FLAGS

PAIRS = [("hard_kd", "zeroshot"), ("soft_kd", "zeroshot"), ("teacher", "zeroshot")]
BINS = 10
OUT, DOC = ROOT / "outputs/diagnostics", ROOT / "docs/diagnostics.md"
MARK = "<!-- 아래 표는 src/experiments/diagnostics.py가 생성. 직접 고치지 말 것 -->"


class BestF1:
    """가중치(재표본 횟수)를 준 최대 F1. 점수 >= 임계값이면 true, 동점은 함께 움직인다."""

    def __init__(self, gt, score):
        self.order = np.argsort(-score, kind="stable")
        s = score[self.order]
        self.end = np.r_[np.nonzero(s[1:] != s[:-1])[0], len(s) - 1]
        self.cut, self.gt = s[self.end], gt[self.order]

    def curve(self, w):
        w = w[self.order]
        tp, n = np.cumsum(w * self.gt)[self.end], np.cumsum(w)[self.end]
        return 2 * tp / np.maximum(n + (w * self.gt).sum(), 1)


def f1(gt, pred, w):
    return 2 * (w @ (gt & pred)) / max(w @ gt + w @ pred, 1)


def ece(gt, score, b, w):
    """10개 등간격 구간. sum_b |sum w(y - s)| / n."""
    return np.abs(np.bincount(b, w * (gt - score), BINS)).sum() / w.sum()


def emit(name, rows):
    with open(OUT / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gt_rows = {r["name"]: r for s in ("train", "val") for r in read_gt(s)}
    names = read_split("test")
    gt = np.array([[gt_rows[n]["flags"][f] for f in FLAGS] for n in names], dtype=bool)
    data = {c: to_arrays(load_rows(ROOT / f"outputs/predictions/{c}/test.jsonl", names)) for c in CONDS}
    n, ones = len(gt), np.ones(len(gt), dtype=int)
    keep = [i for i in range(len(FLAGS)) if gt[:, i].sum() >= MIN_POS]
    gc = to_cats(gt)
    items = [("category", c, f"{CODE[c]} {c}") for c in CATS] + [("flag", FLAGS[i], FLAGS[i]) for i in keep]
    Y = np.c_[gc, gt[:, keep]]
    P = {c: np.c_[to_cats(data[c][0]), data[c][0][:, keep]] for c in CONDS}
    X = {c: np.c_[np.stack([data[c][1][:, [FLAGS.index(f) for f in CATEGORIES[k]]].max(1) for k in CATS], 1),
                  data[c][1][:, keep]] for c in CONDS}
    B = {c: np.minimum((X[c] * BINS).astype(int), BINS - 1) for c in CONDS}
    best = {c: [BestF1(Y[:, j], X[c][:, j]) for j in range(len(items))] for c in CONDS}
    groups = {"cat": [j for j, t in enumerate(items) if t[0] == "category"],
              "cat_no_a3": [j for j, t in enumerate(items) if t[0] == "category" and t[1] != A3],
              "flag": [j for j, t in enumerate(items) if t[0] == "flag"],
              "flag_no_a3": [j for j, t in enumerate(items) if t[0] == "flag" and t[1] != A3]}
    gname = {"cat": "대분류 평균", "cat_no_a3": "대분류 평균 (A3 제외)", "flag": f"flag 평균 (양성 {MIN_POS}장 이상 {len(keep)}개)",
             "flag_no_a3": f"flag 평균 (양성 {MIN_POS}장 이상, A3 제외 {len(keep) - 1}개)"}

    M, thr, peak = {}, {}, {}  # M[metric][cond] = 대상별 값
    for c in CONDS:
        curves = [b.curve(ones) for b in best[c]]
        peak[c] = [int(v.argmax()) for v in curves]
        thr[c] = [float(b.cut[p]) for b, p in zip(best[c], peak[c])]
        for k, v in {"f1": [f1(Y[:, j], P[c][:, j], ones) for j in range(len(items))],
                     "best_f1": [v.max() for v in curves],
                     "brier": ((X[c] - Y) ** 2).mean(0),
                     "ece": [ece(Y[:, j], X[c][:, j], B[c][:, j], ones) for j in range(len(items))]}.items():
            M.setdefault(k, {})[c] = np.array(v, dtype=float)

    used = sorted({c for p in PAIRS for c in p})
    S = {k: {c: [] for c in used} for k in ("f1", "best_f1", "fixed_f1", "brier", "ece")}
    for w in bootstrap_weights(n):
        for c in used:
            cv = [b.curve(w) for b in best[c]]
            S["best_f1"][c].append([v.max() for v in cv])
            S["fixed_f1"][c].append([v[p] for v, p in zip(cv, peak[c])])
            S["f1"][c].append([f1(Y[:, j], P[c][:, j], w) for j in range(len(items))])
            S["brier"][c].append(w @ (X[c] - Y) ** 2 / n)
            S["ece"][c].append([ece(Y[:, j], X[c][:, j], B[c][:, j], w) for j in range(len(items))])
    S = {k: {c: np.array(v) for c, v in d.items()} for k, d in S.items()}
    M["fixed_f1"] = M["best_f1"]

    emit("1_scores", [{"level": t[0], "name": t[1], "positives": int(Y[:, j].sum()), "condition": c, "f1": M["f1"][c][j],
                       "best_f1": M["best_f1"][c][j], "best_threshold": thr[c][j], "predicted_true_at_best": int((X[c][:, j] >= thr[c][j]).sum()),
                       "brier": M["brier"][c][j], "ece": M["ece"][c][j]} for j, t in enumerate(items) for c in CONDS])
    rows, text = [], {}
    for k in S:
        for a, b in PAIRS:
            for g, idx in list(groups.items()) + [(f"{t[0]}:{t[1]}", [j]) for j, t in enumerate(items)]:
                d = (M[k][a] - M[k][b])[idx].mean()
                lo, hi = ci((S[k][a] - S[k][b])[:, idx].mean(1))
                rows.append({"pair": f"{a} - {b}", "metric": k, "target": g, "diff": d, "ci_low": lo, "ci_high": hi,
                             "excludes_zero": bool(lo > 0 or hi < 0)})
                text[k, a, b, g] = (d, lo, hi)
    emit("2_bootstrap_pairs", rows)
    same = {c: int(((X[c] >= .5) == P[c]).all(1).sum()) for c in CONDS}

    def table(k, d, extra=None):
        body = [[t[2], int(Y[:, j].sum()), *([num(extra[j], d)] if extra is not None else []), *(num(float(M[k][c][j]), d) for c in CONDS)] for j, t in enumerate(items)]
        body += [[gname[g], "", *([num(float(extra[i].mean()), d)] if extra is not None else []), *(num(float(M[k][c][i].mean()), d) for c in CONDS)] for g, i in groups.items()]
        return md_table(["대상", "양성", *(["상수 예측"] if extra is not None else []), *CONDS], body)

    def t4(v):
        return f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]" + (" *" if v[1] > 0 or v[2] < 0 else "")

    pair_tab = lambda ks, f: md_table(["쌍", "평균 대상", *(h for _, h in ks)], [
        [f"{a} − {b}", gname[g], *(f(text[k, a, b, g]) for k, _ in ks)] for a, b in PAIRS for g in groups])
    base = Y.mean(0)
    parts = [
        "## 표 1. 최적 임계값 F1 (test)",
        "최적 임계값은 test 자체에서 골랐으므로 이 값은 분석용 상한이며 공정한 성능 수치가 아님. 점수 ≥ 임계값이면 true. flag는 양성 20장 이상만.",
        "### 1-1. 생성된 답의 F1 (비교용, results.md 표 1과 같은 값)", table("f1", 3),
        "점수 0.5 기준의 답과 생성된 답이 모든 대상에서 같은 이미지: " + ", ".join(f"{c} {v:,}장" for c, v in same.items()) + f" (전체 {n:,}장).",
        "### 1-2. 최적 임계값 F1 (상한)", table("best_f1", 3),
        "### 1-3. 최적 임계값", md_table(["대상", "양성", *CONDS], [[t[2], int(Y[:, j].sum()), *(f"{thr[c][j]:.4f}" for c in CONDS)] for j, t in enumerate(items)]),
        "## 표 2. Brier와 ECE (test)",
        f"둘 다 낮을수록 좋음. ECE는 {BINS}개 등간격 구간. `상수 예측`은 모든 이미지에 양성 비율을 점수로 줬을 때의 Brier이며, 이보다 높으면 점수를 확률로 쓸 때 양성 비율만 답하는 것보다 나쁨.",
        "### 2-1. Brier", table("brier", 4, base * (1 - base)), "### 2-2. ECE", table("ece", 4),
        "## 표 3. 조건 간 차이 (paired bootstrap)",
        f"results.md 표 2와 같은 재표본 {N_BOOT:,}회 (seed {SEED}), 95% 백분위수 구간. `*` = 구간이 0을 포함하지 않음. 다중 비교 보정 없음.",
        "### 3-1. F1", "`최적 임계값 F1`은 재표본마다 임계값을 다시 고름. `임계값 고정`은 전체 test에서 고른 임계값을 그대로 쓴 확인용 구간임.",
        pair_tab([("f1", "생성된 답의 F1"), ("best_f1", "최적 임계값 F1"), ("fixed_f1", "최적 임계값 F1 (임계값 고정)")], lambda v: ci_text(*v)),
        "### 3-2. Brier와 ECE", "음수면 zeroshot보다 좋음. ECE 구간은 요청에 없던 추가 항목임.",
        pair_tab([("brier", "Brier"), ("ece", "ECE")], t4),
        "### 3-3. 대상별 차이", md_table(["쌍", "대상", "생성된 답의 F1", "최적 임계값 F1", "Brier", "ECE"], [
            [f"{a} − {b}", t[2], *(ci_text(*text[k, a, b, f"{t[0]}:{t[1]}"]) for k in ("f1", "best_f1")),
             *(t4(text[k, a, b, f"{t[0]}:{t[1]}"]) for k in ("brier", "ece"))] for a, b in PAIRS for j, t in enumerate(items)]),
    ]
    head = DOC.read_text(encoding="utf-8").split(MARK)[0].rstrip()
    DOC.write_text("\n\n".join([head, MARK, *parts]) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
