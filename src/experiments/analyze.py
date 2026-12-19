"""test, test_rare, teacher 라벨의 전체 분석. CPU만 사용하고 예측 파일은 읽기만 한다.

    .venv/bin/python src/experiments/analyze.py

outputs/analysis/*.csv     표
docs/results.md            표시 줄(MARK) 아래의 표만 새로 쓰고, 위쪽 글은 그대로 둔다.
"""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ROOT, load_config, md_table, read_gt, read_split, resolve
from metrics import average_precision, prf
from prompting import CATEGORIES, FLAGS

CONDS = ["zeroshot", "hard_kd", "soft_kd", "gt_sft", "teacher"]
STUDENTS = CONDS[:4]
PAIRS = [("hard_kd", "zeroshot"), ("soft_kd", "zeroshot"), ("soft_kd", "hard_kd"),
         ("gt_sft", "hard_kd"), ("gt_sft", "soft_kd"), ("teacher", "hard_kd"), ("teacher", "zeroshot")]
FOLLOW = ["gt_sft_300", "soft_kd_value"]  # 후속 실험 (post-hoc). 예측이 모두 있을 때만 표를 만든다
FOLLOW_PAIRS = [("gt_sft_300", "hard_kd"), ("gt_sft_300", "gt_sft"), ("soft_kd_value", "soft_kd"), ("soft_kd_value", "hard_kd")]
A3 = "windshield_contamination"
CATS = list(CATEGORIES)
CODE = {c: v["code"] for c, v in load_config("edge_cases")["categories"].items()}
MIN_POS, N_BOOT, SEED, KS = 20, 1000, 42, (50, 100, 500)
OUT, DOC = ROOT / "outputs/analysis", ROOT / "docs/results.md"
MARK = "<!-- 아래 표는 src/experiments/analyze.py가 생성. 직접 고치지 말 것 -->"
DOC_PARTS = []
POST_HOC_METRIC = f"† 양성 {MIN_POS}장 이상 flag만의 평균 AP는 test 결과를 본 뒤에 추가한 지표임 (사전에 정한 지표가 아님)."


# ---------- 입출력 ----------
def load_rows(path, names):
    rows = {r["name"]: r for r in map(json.loads, open(path, encoding="utf-8"))}
    assert rows.keys() == set(names) and len(names) == len(set(names)), path
    return [rows[n] for n in names]


def to_arrays(rows):
    """예측 (n, 10) bool과 점수 (n, 10). 점수가 없으면 모든 flag 0 (방식 A)."""
    pred = np.array([[r["flags"][f] for f in FLAGS] for r in rows], dtype=bool)
    score = np.array([[(r["scores"] or {}).get(f) or 0.0 for f in FLAGS] for r in rows], dtype=float)
    return pred, score


def to_cats(flags):
    return np.stack([flags[:, [FLAGS.index(f) for f in CATEGORIES[c]]].any(1) for c in CATS], 1)


def num(x, d=3):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def mark(flag, n):
    return f"{flag} ※" if n < MIN_POS else flag


def emit(name, rows):
    with open(OUT / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def doc(*parts):
    DOC_PARTS.extend(parts)


# ---------- 지표 ----------
def wilson(k, n, z=1.959964):
    if not n:
        return None, None
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


def measure(gt, pred, score=None):
    m = prf(gt.tolist(), pred.tolist())
    return {**m, "ap": None if score is None else average_precision(gt.tolist(), score.tolist())}


def summarize(gt, pred, score):
    """flag별, 대분류별 지표와 평균. 평균에서 정의되지 않는 F1은 0 (pilot과 같음)."""
    flags = {f: measure(gt[:, i], pred[:, i], score[:, i]) for i, f in enumerate(FLAGS)}
    gc, pc = to_cats(gt), to_cats(pred)
    cats = {c: measure(gc[:, i], pc[:, i]) for i, c in enumerate(CATS)}
    mean = lambda xs: sum(x or 0 for x in xs) / len(xs)
    ok = [f for i, f in enumerate(FLAGS) if gt[:, i].sum() >= MIN_POS]
    return {"flags": flags, "cats": cats,
            "cat_f1": mean([cats[c]["f1"] for c in CATS]),
            "cat_f1_no_a3": mean([cats[c]["f1"] for c in CATS if c != A3]),
            "ap": mean([flags[f]["ap"] for f in FLAGS]),
            "ap_no_a3": mean([flags[f]["ap"] for f in FLAGS if f != A3]),
            "ap_ok": mean([flags[f]["ap"] for f in ok]),
            "ap_ok_no_a3": mean([flags[f]["ap"] for f in ok if f != A3])}


class WeightedAP:
    """이미지별 가중치(재표본 횟수)로 AP를 계산. metrics.average_precision과 같은 정의."""

    def __init__(self, gt, score):
        self.order = np.argsort(-score, kind="stable")
        s = score[self.order]
        self.end = np.r_[np.nonzero(s[1:] != s[:-1])[0], len(s) - 1]
        self.gt = gt[self.order]

    def __call__(self, w):
        w = w[self.order]
        tp, n = np.cumsum(w * self.gt)[self.end], np.cumsum(w)[self.end]
        if not tp[-1]:
            return math.nan
        return float((np.diff(tp, prepend=0) * tp / np.maximum(n, 1)).sum() / tp[-1])


def bootstrap_weights(n):
    rng = np.random.default_rng(SEED)
    for _ in range(N_BOOT):
        yield np.bincount(rng.integers(0, n, n), minlength=n)


def ci(x):
    return np.nanpercentile(np.asarray(x, dtype=float), [2.5, 97.5], axis=0)


def ci_text(v, lo, hi):
    return f"{v:+.3f} [{lo:+.3f}, {hi:+.3f}]" + (" *" if lo > 0 or hi < 0 else "")


# ---------- 1 ----------
def main_table(gt, data, res):
    npos, rows = gt.sum(0), []
    doc("## 표 1. test 성능", f"test {len(gt):,}장. ※ = test 양성 {MIN_POS}장 미만이라 신뢰할 수 없는 값. `-` = 양성 예측이 없어 정의되지 않음.",
        "AP의 무작위 기준선은 양성 비율과 같음.")
    for c in CONDS:
        for i, f in enumerate(FLAGS):
            rows.append({"condition": c, "flag": f, "positives": int(npos[i]), "base_rate": npos[i] / len(gt),
                         "unreliable": bool(npos[i] < MIN_POS), **res[c]["flags"][f]})
    emit("1_test_flags", rows)
    for key, title in [("f1", "F1"), ("ap", "AP"), ("precision", "Precision"), ("recall", "Recall")]:
        head = ["flag", "양성", *(["양성 비율"] if key == "ap" else []), *CONDS]
        doc(f"### 1-{['f1', 'ap', 'precision', 'recall'].index(key) + 1}. flag별 {title}", md_table(head, [
            [mark(f, npos[i]), int(npos[i]), *([num(npos[i] / len(gt), 4)] if key == "ap" else []),
             *(num(res[c]["flags"][f][key]) for c in CONDS)] for i, f in enumerate(FLAGS)]))
    gc = to_cats(gt)
    rows = [{"condition": c, "category": k, "code": CODE[k], "positives": int(gc[:, i].sum()),
             **{m: v for m, v in res[c]["cats"][k].items() if m != "ap"}} for c in CONDS for i, k in enumerate(CATS)]
    emit("1_test_categories", rows)
    means = [("cat_f1", "대분류 평균 F1"), ("cat_f1_no_a3", "대분류 평균 F1 (A3 제외)"),
             ("ap", "flag 평균 AP"), ("ap_no_a3", "flag 평균 AP (A3 제외)"),
             ("ap_ok", f"† flag 평균 AP (양성 {MIN_POS}장 이상 6개)"), ("ap_ok_no_a3", f"† flag 평균 AP (양성 {MIN_POS}장 이상, A3 제외 5개)")]
    emit("1_test_means", [{"metric": k, **{c: res[c][k] for c in CONDS}} for k, _ in means])
    doc("### 1-5. 대분류 F1과 평균", md_table(["지표", "양성", *CONDS], [
        *([f"{CODE[k]} {k} F1", int(gc[:, i].sum()), *(num(res[c]["cats"][k]["f1"]) for c in CONDS)] for i, k in enumerate(CATS)),
        *([t, "", *(num(res[c][k]) for c in CONDS)] for k, t in means)]))
    doc(POST_HOC_METRIC)
    base = gc.mean(0)[CATS.index(A3)]
    doc(f"참고: A3는 모든 이미지를 true로 답해도 F1이 {2 * base / (1 + base):.3f}임.")


# ---------- 2, 5, 6의 부트스트랩 ----------
def bootstrap(gt, data, res, conds=CONDS):
    gc, n = to_cats(gt), len(gt)
    pc = {c: to_cats(data[c][0]) for c in conds}
    ap_fn = {c: [WeightedAP(gt[:, i], data[c][1][:, i]) for i in range(len(FLAGS))] for c in conds}
    ones = np.ones(n, dtype=int)
    for c in conds:
        for i, f in enumerate(FLAGS):
            assert abs(ap_fn[c][i](ones) - res[c]["flags"][f]["ap"]) < 1e-9
    wrong = data["teacher"][0] != gt
    same = {c: data[c][0] == data["teacher"][0] for c in STUDENTS}
    no3c, no3f = [c != A3 for c in CATS], [f != A3 for f in FLAGS]
    ok = gt.sum(0) >= MIN_POS
    S = {k: {c: [] for c in conds} for k in ("cat_f1", "cat_f1_no_a3", "ap", "ap_no_a3", "ap_ok", "ap_ok_no_a3", "flag_ap", "flag_recall")}
    T = {c: [] for c in STUDENTS}
    for w in bootstrap_weights(n):
        pos, posf = w @ gc, w @ gt
        for c in conds:
            den = pos + w @ pc[c]
            f1 = np.where(den > 0, 2 * (w @ (gc & pc[c])) / np.maximum(den, 1), 0)
            ap = np.array([fn(w) for fn in ap_fn[c]])
            for k, v in [("cat_f1", f1.mean()), ("cat_f1_no_a3", f1[no3c].mean()), ("ap", np.nanmean(ap)),
                         ("ap_no_a3", np.nanmean(ap[no3f])), ("ap_ok", np.nanmean(ap[ok])),
                         ("ap_ok_no_a3", np.nanmean(ap[ok & no3f])), ("flag_ap", ap),
                         ("flag_recall", np.where(posf > 0, (w @ (gt & data[c][0])) / np.maximum(posf, 1), np.nan))]:
                S[k][c].append(v)
        nw = w @ wrong
        for c in STUDENTS:
            hit = w @ (wrong & same[c])
            T[c].append(np.r_[np.where(nw > 0, hit / np.maximum(nw, 1), np.nan), hit.sum() / nw.sum(),
                              hit[no3f].sum() / nw[no3f].sum()])
    return {k: {c: np.array(v) for c, v in d.items()} for k, d in S.items()}, {c: np.array(v) for c, v in T.items()}


PAIR_COLS = [("cat_f1", "대분류 평균 F1"), ("cat_f1_no_a3", "대분류 평균 F1 (A3 제외)"), ("ap", "flag 평균 AP"),
             ("ap_no_a3", "flag 평균 AP (A3 제외)"), ("ap_ok", "† AP (양성 20+)"), ("ap_ok_no_a3", "† AP (양성 20+, A3 제외)")]


def pair_rows(name, pairs, res, S):
    rows, table = [], []
    for a, b in pairs:
        line = [f"{a} − {b}"]
        for k, _ in PAIR_COLS:
            d, (lo, hi) = res[a][k] - res[b][k], ci(S[k][a] - S[k][b])
            rows.append({"pair": f"{a} - {b}", "metric": k, "diff": d, "ci_low": lo, "ci_high": hi, "excludes_zero": bool(lo > 0 or hi < 0)})
            line.append(ci_text(d, lo, hi))
        table.append(line)
    emit(name, rows)
    return md_table(["쌍", *(t for _, t in PAIR_COLS)], table)


def pair_table(res, S):
    table = pair_rows("2_bootstrap_pairs", PAIRS, res, S)
    doc("## 표 2. 조건 간 차이 (paired bootstrap)",
        f"test 이미지를 같은 표본으로 {N_BOOT:,}회 재표본 (seed {SEED}), 95% 백분위수 구간. `*` = 구간이 0을 포함하지 않음. 여러 쌍과 지표를 비교했지만 다중 비교 보정은 하지 않음.",
        "재표본에 양성이 하나도 없는 flag는 그 회차의 AP 평균에서 뺌. 두 조건에 똑같이 적용됨.",
        POST_HOC_METRIC + " flag 평균 AP의 10개 중 4개가 양성 14장 이하라서 추가함. teacher − zeroshot 쌍도 첫 결과를 본 뒤에 추가함.",
        table)


# ---------- 3 ----------
def rare_table(gt, preds, in_test):
    rare, rows, table = load_config("splits")["rare_holdout"]["flags"], [], []
    for f in rare:
        i = FLAGS.index(f)
        n, line = int(gt[:, i].sum()), [f]
        line.append(n)
        for c in CONDS:
            k = int((gt[:, i] & preds[c][:, i]).sum())
            lo, hi = wilson(k, n)
            rows.append({"flag": f, "condition": c, "hits": k, "positives": n, "recall": k / n, "ci_low": lo, "ci_high": hi})
            line.append(f"{k}/{n} = {k / n:.2f} [{lo:.2f}, {hi:.2f}]")
        table.append(line)
    emit("3_test_rare_recall", rows)
    doc("## 표 3. test_rare recall",
        f"test_rare {len(gt)}장, 맞은 수/양성 수와 Wilson 95% 구간. 희귀 flag 양성만 모은 분할이라 precision은 의미가 없어 싣지 않음.",
        f"{in_test}장은 test에도 있으므로 표 1과 독립된 결과가 아님.",
        md_table(["flag", "양성", *CONDS], table))


# ---------- 4 ----------
def label_table(gt, pred, score, res, missing):
    emit("4_teacher_labels", [{"flag": f, "positives": int(gt[:, i].sum()), **res["flags"][f]} for i, f in enumerate(FLAGS)])
    emit("4_teacher_labels_means", [{k: res[k] for k in ("cat_f1", "cat_f1_no_a3", "ap", "ap_no_a3")}])
    doc("## 표 4. teacher 라벨 품질 (학습 3,000장)",
        f"희귀 양성을 더 넣은 목록이라 precision과 AP는 test와 직접 비교할 수 없음. ※ = 이 3,000장의 양성이 {MIN_POS}장 미만. 점수가 없는 {missing}장은 AP에서 0점 처리.",
        md_table(["flag", "양성", "teacher 양성", "P", "R", "F1", "AP"], [
            [mark(f, gt[:, i].sum()), int(gt[:, i].sum()), int(pred[:, i].sum()),
             *(num(res["flags"][f][k]) for k in ("precision", "recall", "f1", "ap"))] for i, f in enumerate(FLAGS)]),
        md_table(["평균", "A3 포함", "A3 제외"], [["대분류 평균 F1", num(res["cat_f1"]), num(res["cat_f1_no_a3"])],
                                              ["flag 평균 AP", num(res["ap"]), num(res["ap_no_a3"])]]))


# ---------- 5 ----------
def transfer_table(gt, preds, T):
    t = preds["teacher"]
    wrong, npos = t != gt, gt.sum(0)
    no3 = [i for i, f in enumerate(FLAGS) if f != A3]
    groups = [*((mark(f, npos[i]), f, [i], i) for i, f in enumerate(FLAGS)),
              ("모든 flag 합계", "all", list(range(len(FLAGS))), len(FLAGS)), ("합계 (A3 제외)", "all_no_a3", no3, len(FLAGS) + 1)]
    rows, t1, t2 = [], [], []
    for label, f, idx, b in groups:
        w = wrong[:, idx]
        kinds = {"all": w, "fp": w & t[:, idx], "fn": w & ~t[:, idx]}
        same = {c: preds[c][:, idx] == t[:, idx] for c in STUDENTS}
        rate = {(c, k): (float((m & same[c]).sum() / m.sum()) if m.any() else None) for c in STUDENTS for k, m in kinds.items()}
        line = [label, int(npos[idx].sum()), int(w.sum()), num(rate["zeroshot", "all"])]
        for c in STUDENTS:
            d = None if rate[c, "all"] is None else rate[c, "all"] - rate["zeroshot", "all"]
            lo, hi = ci(T[c][:, b] - T["zeroshot"][:, b]) if d is not None else (None, None)
            rows.append({"flag": f, "positives": int(npos[idx].sum()), "condition": c, "teacher_wrong": int(w.sum()),
                         "teacher_fp": int(kinds["fp"].sum()), "teacher_fn": int(kinds["fn"].sum()),
                         "same_wrong_rate": rate[c, "all"], "same_wrong_rate_fp": rate[c, "fp"], "same_wrong_rate_fn": rate[c, "fn"],
                         "change_vs_zeroshot": d, "ci_low": lo, "ci_high": hi})
            if c != "zeroshot":
                line += [num(rate[c, "all"]), "-" if d is None else ci_text(d, lo, hi)]
        t1.append(line)
        t2.append([label, int(npos[idx].sum()), *(x for k in ("fp", "fn") for x in (int(kinds[k].sum()), *(num(rate[c, k]) for c in STUDENTS)))])
    emit("5_error_transfer", rows)
    tr = ["hard_kd", "soft_kd", "gt_sft"]
    doc("## 표 5. teacher 오류 전이 (test)",
        "teacher가 틀린 (이미지, flag) 중 student도 같은 오답을 낸 비율. gt_sft는 teacher를 보지 않고 학습했으므로 대조군임.",
        "### 5-1. 같은 오답 비율과 zeroshot 대비 변화",
        f"대괄호 안은 표 2와 같은 재표본으로 구한 변화량의 95% 구간, `*` = 0을 포함하지 않음.",
        md_table(["flag", "양성", "teacher 오답", "zeroshot", *(x for c in tr for x in (c, f"{c} 변화"))], t1),
        "### 5-2. teacher 오탐과 미탐으로 나눈 같은 오답 비율",
        md_table(["flag", "양성", *(x for k in ("오탐", "미탐") for x in (f"teacher {k}", *(f"{k}: {c}" for c in STUDENTS)))], t2))
    rows, table = [], []
    for label, f, idx, _ in groups:
        line = [label.replace("합계", "평균"), int(npos[idx].sum())]
        for c in STUDENTS:
            a = float((preds[c][:, idx] == t[:, idx]).mean())
            pe = np.mean([(p := preds[c][:, i].mean()) * (q := t[:, i].mean()) + (1 - p) * (1 - q) for i in idx])
            kappa = float((a - pe) / (1 - pe)) if len(idx) == 1 else None
            rows.append({"flag": f, "positives": int(npos[idx].sum()), "condition": c, "agreement": a, "kappa": kappa})
            line.append(num(a, 4) + (f" ({num(kappa, 2)})" if kappa is not None else ""))
        table.append(line)
    for label, f, idx in [("10개 flag 모두 일치", "exact_all", list(range(len(FLAGS)))), ("9개 flag 모두 일치 (A3 제외)", "exact_no_a3", no3)]:
        ex = {c: float((preds[c][:, idx] == t[:, idx]).all(1).mean()) for c in STUDENTS}
        rows += [{"flag": f, "positives": "", "condition": c, "agreement": v, "kappa": None} for c, v in ex.items()]
        table.append([label, "", *(num(v, 4) for v in ex.values())])
    emit("5_teacher_agreement", rows)
    doc("### 5-3. 모든 이미지에서 teacher와의 일치율", "괄호 안은 Cohen's kappa. 일치율은 대부분 false인 flag에서 저절로 높아지므로 kappa를 함께 표시함.",
        md_table(["flag", "양성", *STUDENTS], table))


# ---------- 6 ----------
def deep_dive(gt, data, res, S, rare_gt, rare_data):
    rows, t1, t2 = [], [], []
    for f in ("dark", A3):
        i = FLAGS.index(f)
        n = int(gt[:, i].sum())
        for k, sk in (("recall", "flag_recall"), ("ap", "flag_ap")):
            h, s = res["hard_kd"]["flags"][f][k], res["soft_kd"]["flags"][f][k]
            lo, hi = ci(S[sk]["soft_kd"][:, i] - S[sk]["hard_kd"][:, i])
            t1.append([mark(f, n), n, k, *(num(res[c]["flags"][f][k]) for c in CONDS), ci_text(s - h, lo, hi)])
            rows.append({"flag": f, "positives": n, "metric": k, **{c: res[c]["flags"][f][k] for c in CONDS}, "soft_minus_hard": s - h, "ci_low": lo, "ci_high": hi})
    emit("6_hard_vs_soft", rows)
    rows = []
    for split, g, d in (("test", gt, data), ("test_rare", rare_gt, rare_data)):
        for f in ("dark", A3):
            i = FLAGS.index(f)
            for c in CONDS:
                for kind, m in (("양성", g[:, i]), ("음성", ~g[:, i])):
                    if split == "test_rare" and kind == "음성":
                        continue
                    x = d[c][1][m, i]
                    q = np.percentile(x, [10, 25, 50, 75, 90])
                    r = {"split": split, "flag": f, "condition": c, "group": "positive" if kind == "양성" else "negative", "n": len(x),
                         "mean": x.mean(), **dict(zip(("p10", "p25", "p50", "p75", "p90"), q)), "share_ge_0.5": (x >= .5).mean(),
                         "share_0.1_0.9": ((x > .1) & (x < .9)).mean()}
                    rows.append(r)
                    t2.append([split, mark(f, len(x)) if kind == "양성" else f, c, kind, len(x), *(num(float(r[k])) for k in list(r)[5:])])
    emit("6_score_distribution", rows)
    doc("## 표 6. Hard KD와 Soft KD 비교 (dark, windshield_contamination)", "### 6-1. recall과 AP (test)", "마지막 열은 soft_kd − hard_kd와 bootstrap 95% 구간. dark recall은 두 조건이 같은 양성 1장만 맞혀 구간 폭이 0임.",
        md_table(["flag", "양성", "지표", *CONDS, "soft − hard"], t1),
        "### 6-2. 점수 분포", "점수 = p(true)/(p(true)+p(false)). p10~p90은 백분위수, 마지막 열은 0과 1에 몰리지 않은 점수의 비율.",
        md_table(["분할", "flag", "조건", "GT", "장수", "평균", "p10", "p25", "p50", "p75", "p90", "0.5 이상", "0.1~0.9"], t2))


# ---------- 7 ----------
def precision_at_k(gt, score, k):
    """K 경계에서 점수가 같으면 그 묶음의 평균 양성 비율로 채운 기댓값."""
    cut = np.sort(score)[-k]
    above, tie = score > cut, score == cut
    return float((gt[above].sum() + (k - above.sum()) * gt[tie].mean()) / k)


def mining_table(gt, data):
    gc, n, rows = to_cats(gt), len(gt), []
    doc("## 표 7. Mining: Precision@K (test)",
        "점수가 높은 K장만 검토할 때의 precision. 괄호 안은 검토 감소 배수 = P@K / 양성 비율 (무작위 검토와 비교해 양성 1장을 찾는 데 드는 검토량이 몇 배 줄어드는지).",
        "대분류 점수는 하위 flag 점수의 최댓값 (요청에 정의가 없어 정한 규칙, 대분류 = OR에 대응). `상한` = 양성 수 때문에 가능한 최대 P@K.")
    items = [(f"{CODE[c]} {c}", "category", c, gc[:, i], {m: data[m][1][:, [FLAGS.index(f) for f in CATEGORIES[c]]].max(1) for m in CONDS}) for i, c in enumerate(CATS)]
    items += [(f, "flag", f, gt[:, i], {m: data[m][1][:, i] for m in CONDS}) for i, f in enumerate(FLAGS) if gt[:, i].sum() >= MIN_POS]
    for j, k in enumerate(KS, 1):
        table, by = [], {"category": [], "flag": []}
        for label, level, key, g, s in items:
            base, pk = float(g.mean()), {m: precision_at_k(g, s[m], k) for m in CONDS}
            by[level].append((key, pk))
            rows += [{"level": level, "name": key, "positives": int(g.sum()), "base_rate": base, "k": k, "condition": m,
                      "precision_at_k": v, "max_possible": min(1, g.sum() / k), "reduction_factor": v / base} for m, v in pk.items()]
            table.append([label, int(g.sum()), num(base, 4), num(min(1.0, float(g.sum()) / k), 2), *(f"{v:.3f} ({v / base:.1f}배)" for v in pk.values())])
        for lv, t in (("category", "대분류"), ("flag", "flag")):
            for no3 in (False, True):
                sel = [pk for key, pk in by[lv] if not (no3 and key == A3)]
                mean = {m: sum(pk[m] for pk in sel) / len(sel) for m in CONDS}
                table.append([f"{t} 평균" + (" (A3 제외)" if no3 else ""), "", "", "", *(num(v) for v in mean.values())])
                rows += [{"level": f"{lv}_mean" + ("_no_a3" if no3 else ""), "name": "", "positives": "", "base_rate": "", "k": k, "condition": m,
                          "precision_at_k": v, "max_possible": "", "reduction_factor": ""} for m, v in mean.items()]
        doc(f"### 7-{j}. K = {k}", md_table(["대상", "양성", "양성 비율", "상한", *CONDS], table))
    emit("7_precision_at_k", rows)


# ---------- 8 ----------
def day_night(gt, data, tod):
    values, rows, table = {v: int((tod == v).sum()) for v in sorted(set(tod))}, [], []
    for v, label in (("daytime", "낮"), ("night", "밤")):
        m = tod == v
        res = {c: summarize(gt[m], data[c][0][m], data[c][1][m]) for c in CONDS}
        gc = to_cats(gt[m])
        for i, k in enumerate(CATS):
            n = int(gc[:, i].sum())
            rows += [{"timeofday": v, "images": int(m.sum()), "category": k, "positives": n,
                      **{x: y for x, y in res[c]["cats"][k].items() if x != "ap"}, "condition": c} for c in CONDS]
            table.append([label, mark(f"{CODE[k]} {k}", n), n, *(num(res[c]["cats"][k]["f1"]) for c in CONDS)])
        for key, t in (("cat_f1", "대분류 평균"), ("cat_f1_no_a3", "대분류 평균 (A3 제외)")):
            table.append([label, t, "", *(num(res[c][key]) for c in CONDS)])
            rows += [{"timeofday": v, "images": int(m.sum()), "category": key, "positives": "", "tp": "", "fp": "", "fn": "",
                      "precision": "", "recall": "", "f1": res[c][key], "condition": c} for c in CONDS]
    emit("8_day_night", rows)
    doc("## 표 8. 낮과 밤의 대분류 F1 (test)",
        "BDD 원본 `timeofday` 기준: " + ", ".join(f"{k} {n:,}장" for k, n in values.items()) + ". daytime과 night만 비교하고 나머지는 제외.",
        f"※ = 그 시간대의 양성이 {MIN_POS}장 미만. 이 값이 들어간 평균도 신뢰할 수 없음.",
        md_table(["시간대", "대분류", "양성", *CONDS], table))


# ---------- 9 (보조) ----------
def error_detail(gt, preds, contexts):
    """해석의 근거로 쓰는 집계: 터널 두 flag의 혼동과 sun_glare 오탐의 GT 속성."""
    a, b, s = (FLAGS.index(f) for f in ("tunnel", "tunnel_exposure", "sun_glare"))
    anyt, rows = gt[:, a] | gt[:, b], []
    attr = lambda ill, exp: np.array([c["illumination"] == ill and c["light_exposure"] is exp for c in contexts])
    groups = {"sun_glare, 노출 false": attr("sun_glare", False), "natural, 노출 false": attr("natural", False)}
    for c in CONDS:
        p, fp = preds[c], preds[c][:, s] & ~gt[:, s]
        pt = p[:, a] | p[:, b]
        rows.append({"조건": c, "터널 합침 맞음": f"{(pt & anyt).sum()}/{anyt.sum()}", "터널 합침 오탐": int((pt & ~anyt).sum()),
                     "tunnel_exposure를 tunnel로만 답함": f"{(gt[:, b] & p[:, a] & ~p[:, b]).sum()}/{gt[:, b].sum()}",
                     "sun_glare 오탐": int(fp.sum()), **{f"오탐 중 {k}": int((fp & m).sum()) for k, m in groups.items()},
                     "오탐 중 그 외": int((fp & ~np.any(list(groups.values()), 0)).sum())})
    emit("9_error_detail", rows)
    same = int((preds["hard_kd"] == preds["soft_kd"]).all(1).sum())
    doc("## 표 9. 보조 집계 (test)", "핵심 결과의 해석에 쓴 근거. 요청에 없던 표.",
        "터널 합침 = tunnel 또는 tunnel_exposure. sun_glare의 GT는 illumination = sun_glare이면서 light_exposure = true일 때만 양성이므로, 오탐을 그 두 속성(illumination, light_exposure)으로 나눔.",
        md_table(list(rows[0]), [list(r.values()) for r in rows]),
        f"hard_kd와 soft_kd가 10개 flag를 모두 똑같이 답한 이미지: {same:,} / {len(gt):,}장.")


# ---------- 후속 실험 (post-hoc) ----------
def teacher_confidence(label_rows, base):
    """학습 라벨의 값 토큰 위치에서 teacher 1순위 토큰 확률. 생성 토큰 위치는 값이 시작하는 글자로 찾는다."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ROOT / load_config("runtime")["models"]["teacher"]["path"])
    piece = {}
    use = {r["name"] for r in label_rows if not r["hard_label_only"]}
    value, other, answers = [], [], []
    for r in map(json.loads, open(f"{base}_raw_logprobs.jsonl", encoding="utf-8")):
        if r["name"] not in use:
            continue
        texts = [piece.setdefault(i, tok.decode([i])).strip() for i in r["token_ids"]]
        begin, end = next(i for i, t in enumerate(texts) if t.startswith("{")), max(i for i, t in enumerate(texts) if t.endswith("}"))
        top = [math.exp(x[0]) for x in r["top_logprobs"]]
        at = [i for i in range(begin, end + 1) if texts[i] in ("true", "false")]
        assert [texts[i] == "true" for i in at] == [r["flags"][f] for f in FLAGS], r["name"]
        value.append([top[i] for i in at])
        answers.append([texts[i] == "true" for i in at])
        other += [top[i] for i in range(begin, end + 1) if i not in at]
    value, answers = np.array(value), np.array(answers)
    stat = lambda g, x: {"group": g, "positions": x.size, "gt_0.99": (x > .99).mean(), "gt_0.9": (x > .9).mean(), "le_0.9": (x <= .9).mean(),
                         "le_0.7": (x <= .7).mean(), "p1": np.percentile(x, 1), "p10": np.percentile(x, 10), "p50": np.percentile(x, 50), "mean": x.mean()}
    rows = [stat("값 토큰 전체", value), stat("값 토큰 (A3 제외)", value[:, [f != A3 for f in FLAGS]]),
            stat("teacher가 true로 답한 값", value[answers]), stat("teacher가 false로 답한 값", value[~answers]),
            *(stat(f, value[:, i]) for i, f in enumerate(FLAGS)), stat("값이 아닌 JSON 토큰", np.array(other))]
    emit("F1_teacher_top1", rows)
    per_image = (value <= .9).any(1).mean()
    doc("### 표 F1. teacher의 값 토큰 확신도 (학습 이미지)",
        f"hard_label_only 4장을 뺀 {len(value):,}장. 값은 1순위 토큰 확률 (어휘 전체 기준). 10개 값 중 하나라도 0.9 이하인 이미지는 {per_image:.1%}.",
        md_table(["위치", "개수", "> 0.99", "> 0.9", "≤ 0.9", "≤ 0.7", "p1", "p10", "중앙값", "평균"],
                 [[r["group"], f"{r['positions']:,}", *(num(float(r[k])) for k in list(r)[2:])] for r in rows]))


def kl_share(n_value=10, n_all=90):
    """soft_kd 로그에는 위치별 KL이 없다. 이미지 순서가 같은 soft_kd_value 로그로 초반의 값 토큰 비중만 어림한다."""
    root = Path(load_config("training")["output_dir"])
    log = {c: [r for r in json.loads((root / c / "log_history.json").read_text()) if "kl" in r and "loss" in r] for c in ("soft_kd", "soft_kd_value")}
    rows = [{"last_step": a["step"], "soft_kd_kl_mean": a["kl"], "soft_kd_value_kl_mean": b["kl"],
             "approx_value_share": b["kl"] * n_value / (a["kl"] * n_all)} for a, b in zip(log["soft_kd"], log["soft_kd_value"]) if a["step"] <= 20]
    emit("F1_kl_share_estimate", rows)
    doc("soft_kd의 KL 총합에서 값 토큰이 차지한 비중은 로그로 복원할 수 없음 (위치 평균만 기록됨). 아래는 같은 이미지 순서로 학습한 soft_kd_value의 로그를 빌린 초반 추정치."
        f" 추정 = 값 위치 평균 KL × {n_value} / (전체 위치 평균 KL × {n_all}). 두 모델은 첫 update부터 달라지므로 대략적인 값임.",
        md_table(["step", "soft_kd 평균 KL", "soft_kd_value 평균 KL", "값 토큰 비중 추정"],
                 [[f"{r['last_step'] - 4}~{r['last_step']}", num(r["soft_kd_kl_mean"], 4), num(r["soft_kd_value_kl_mean"], 4), f"{r['approx_value_share']:.0%}"] for r in rows]))


def follow_up(gt, data, res, rare_gt, rare_data):
    """본 결과와 같은 정의, 같은 재표본으로 후속 조건을 비교."""
    conds = ["zeroshot", "hard_kd", "soft_kd", "soft_kd_value", "gt_sft_300", "gt_sft", "teacher"]
    npos, gc = gt.sum(0), to_cats(gt)
    kl_share()
    S, _ = bootstrap(gt, data, res, [*CONDS, *FOLLOW])
    doc("### 표 F2. 후속 조건의 test 성능", md_table(["지표", "양성", *conds], [
        *([f"{CODE[k]} {k} F1", int(gc[:, i].sum()), *(num(res[c]["cats"][k]["f1"]) for c in conds)] for i, k in enumerate(CATS)),
        *([t, "", *(num(res[c][k]) for c in conds)] for k, t in PAIR_COLS)]), POST_HOC_METRIC)
    emit("F2_test_summary", [*({"metric": f"{k}_f1", **{c: res[c]["cats"][k]["f1"] for c in conds}} for k in CATS),
                             *({"metric": k, **{c: res[c][k] for c in conds}} for k, _ in PAIR_COLS)])
    doc("### 표 F3. 후속 조건 간 차이 (paired bootstrap)", "표 2와 같은 재표본, 같은 표기. 다중 비교 보정 없음.",
        pair_rows("F3_bootstrap_pairs", FOLLOW_PAIRS, res, S),
        "test에서 10개 flag의 답이 모두 같은 이미지: " + ", ".join(
            f"soft_kd_value와 {c} {int((data['soft_kd_value'][0] == data[c][0]).all(1).sum()):,}장" for c in ("soft_kd", "hard_kd")) + f" (전체 {len(gt):,}장).")
    emit("F4_test_flags", [{"condition": c, "flag": f, "positives": int(npos[i]), "unreliable": bool(npos[i] < MIN_POS), **res[c]["flags"][f]}
                           for c in FOLLOW for i, f in enumerate(FLAGS)])
    doc("### 표 F4. flag별 F1과 AP (test)", md_table(["flag", "양성", "지표", *conds], [
        [mark(f, npos[i]), int(npos[i]), k.upper(), *(num(res[c]["flags"][f][k]) for c in conds)]
        for k in ("f1", "ap") for i, f in enumerate(FLAGS)]))
    rows, table = [], []
    for f in load_config("splits")["rare_holdout"]["flags"]:
        i = FLAGS.index(f)
        n, line = int(rare_gt[:, i].sum()), []
        for c in conds:
            k = int((rare_gt[:, i] & rare_data[c][0][:, i]).sum())
            lo, hi = wilson(k, n)
            rows.append({"flag": f, "condition": c, "hits": k, "positives": n, "recall": k / n, "ci_low": lo, "ci_high": hi})
            line.append(f"{k}/{n} = {k / n:.2f} [{lo:.2f}, {hi:.2f}]")
        table.append([f, n, *line])
    emit("F5_test_rare_recall", rows)
    doc("### 표 F5. test_rare recall", "맞은 수/양성 수와 Wilson 95% 구간. precision은 의미가 없음 (표 3과 같음).", md_table(["flag", "양성", *conds], table))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gt_rows = {r["name"]: r for s in ("train", "val") for r in read_gt(s)}
    gt_of = lambda names: np.array([[gt_rows[n]["flags"][f] for f in FLAGS] for n in names], dtype=bool)
    names, rare = read_split("test"), read_split("test_rare")
    load = lambda split, ns: {c: to_arrays(load_rows(ROOT / f"outputs/predictions/{c}/{split}.jsonl", ns)) for c in CONDS}
    data, rare_data = load("test", names), load("test_rare", rare)
    gt, rare_gt = gt_of(names), gt_of(rare)
    preds = {c: data[c][0] for c in CONDS}
    res = {c: summarize(gt, *data[c]) for c in CONDS}

    main_table(gt, data, res)
    S, T = bootstrap(gt, data, res)
    pair_table(res, S)
    rare_table(rare_gt, {c: rare_data[c][0] for c in CONDS}, len(set(rare) & set(names)))

    cfg = load_config("training")
    train = read_split(cfg["train"]["split"])[:cfg["train"]["n"]]
    label_rows = load_rows(resolve(cfg["teacher_labels"] + ".jsonl"), train)
    pred, score = to_arrays(label_rows)
    label_table(gt_of(train), pred, score, summarize(gt_of(train), pred, score), sum(not r["scores"] for r in label_rows))

    transfer_table(gt, preds, T)
    deep_dive(gt, data, res, S, rare_gt, rare_data)
    mining_table(gt, data)
    with open(resolve(load_config("data")["labels"]["val"]), encoding="utf-8") as f:
        tod = {r["name"]: r["attributes"]["timeofday"] for r in json.load(f)}
    day_night(gt, data, np.array([tod[n] for n in names]))

    error_detail(gt, preds, [gt_rows[n]["context"] for n in names])

    doc("## 후속 실험 표 (post-hoc)", "본 결과(표 1~9)를 본 뒤에 정한 분석과 실험. 정의는 본 결과와 같음.")
    teacher_confidence(label_rows, resolve(cfg["teacher_labels"]))
    if all((ROOT / f"outputs/predictions/{c}/{s}.jsonl").exists() for c in FOLLOW for s in ("test", "test_rare")):
        for c in FOLLOW:
            data[c] = to_arrays(load_rows(ROOT / f"outputs/predictions/{c}/test.jsonl", names))
            rare_data[c] = to_arrays(load_rows(ROOT / f"outputs/predictions/{c}/test_rare.jsonl", rare))
            res[c] = summarize(gt, *data[c])
        follow_up(gt, data, res, rare_gt, rare_data)

    head = DOC.read_text(encoding="utf-8").split(MARK)[0].rstrip() if DOC.exists() else "# test 결과"
    DOC.write_text("\n\n".join([head, MARK, *DOC_PARTS]) + "\n", encoding="utf-8")
    print(f"완료: {OUT.relative_to(ROOT)}/ CSV {len(list(OUT.glob('*.csv')))}개, {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
