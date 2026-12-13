"""저장된 dev 출력을 통일된 파서로 다시 평가하고 v3 확정 조건을 확인 -> outputs/pilot_v3/reevaluation.{json,md}"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compare_prompts as cp
from common import ROOT, md_table, read_gt, read_split
from prompting import FLAGS, flag_scores
from transformers import AutoTokenizer

cp.RUNS = {"v1": "pilot", "v2": "pilot_v2", "v3": "pilot_v3"}


def main():
    names = read_split("dev")
    gt = {r["name"]: r for r in read_gt("train") if r["name"] in set(names)}
    tok = AutoTokenizer.from_pretrained(ROOT / "models/Qwen3.8-27B-INT4")
    res, cols = {}, {}
    for m in cp.MODELS:
        for v, d in cp.RUNS.items():
            rows = cp.load(v, m)
            assert rows.keys() == set(names)
            for lp in map(json.loads, open(ROOT / "outputs" / d / f"{m}_logprobs.jsonl")):
                r = rows[lp["name"]]
                # 저장된 logprob에서 점수를 다시 계산해 기존 값과 같은지 확인
                tokens = [tok.decode([i]) for i in lp["token_ids"]]
                top = [[(tok.decode([i]), x) for i, x in zip(a, b) if x is not None]
                       for a, b in zip(lp["top_ids"], lp["top_logprobs"])]
                new = flag_scores(cp.parse_output(r["text"])["json"], tokens, top)
                for k in FLAGS:
                    assert (new[k] is None) == (r["scores"][k] is None), (m, v, lp["name"], k)
                    assert new[k] is None or abs(new[k] - r["scores"][k]) < 1e-4, (m, v, lp["name"], k, new[k], r["scores"][k])
            e = cp.evaluate(gt, rows, names)
            e["ap_non_dark"] = sum(e["flags"][k]["ap"] for k in FLAGS if k != "dark") / (len(FLAGS) - 1)
            e["kinds"] = {str(k): n for k, n in Counter(r["json_kind"] for r in rows.values()).items()}
            res[f"{m}_{v}"] = cols[m, v] = e
    print("점수 재계산 검사 통과")
    row = lambda lab, f: [lab, *(f(e) for e in cols.values())]
    num = lambda k: lambda e: f"{e[k]:.3f}"
    table = md_table(["지표", *(f"{m} {v}" for m, v in cols)], [
        *(row(f"{c} F1", lambda e, c=c: f"{e['categories'][c]['f1']:.3f}") for c in cp.CATEGORIES),
        row("대분류 평균 F1", num("cat_f1")), row("대분류 평균 F1 (A3 제외)", num("cat_f1_no_a3")),
        row("flag 평균 AP", num("ap")), row("flag 평균 AP (A3 제외)", num("ap_no_a3")), row("flag 평균 AP (dark 제외)", num("ap_non_dark")),
        row("dark 오탐 / 미탐", lambda e: f"{e['flags']['dark']['fp']} / {e['flags']['dark']['fn']}"),
        row("설명 + JSON", lambda e: e["kinds"].get("embedded", 0)), row("JSON 없음", lambda e: e["kinds"].get("None", 0))])
    print(table)
    t1, t3 = cols["teacher", "v1"], cols["teacher", "v3"]
    res["v3_ok"] = t3["flags"]["dark"]["fp"] <= 2 and t3["ap_non_dark"] >= t1["ap_non_dark"]
    print("v3 확정 조건:", res["v3_ok"], f"(dark 오탐 {t3['flags']['dark']['fp']}, dark 제외 AP {t1['ap_non_dark']:.4f} -> {t3['ap_non_dark']:.4f})")
    (ROOT / "outputs/pilot_v3/reevaluation.json").write_text(json.dumps(res, ensure_ascii=False, indent=2))
    (ROOT / "outputs/pilot_v3/reevaluation.md").write_text(table + "\n")


if __name__ == "__main__":
    main()
