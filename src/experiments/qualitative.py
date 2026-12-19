"""보고서용 정성 예시 후보 (test 분할만). CPU만 사용하고 예측 파일은 읽기만 한다.

    .venv/bin/python src/experiments/qualitative.py            # 패널과 index.md
    .venv/bin/python src/experiments/qualitative.py --list 10  # 순위만 출력

순위: case마다 정한 점수(소수 4자리로 반올림)의 내림차순, 같으면 이미지 이름 오름차순. 앞 3장을 고른다.
KD = hard_kd와 soft_kd 둘 다. 답은 모델이 생성한 true/false, 점수는 p(true)/(p(true)+p(false)).
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ROOT, md_table, read_gt, read_split
from prompting import FLAGS

CONDS = ["zeroshot", "hard_kd", "soft_kd", "gt_sft", "teacher"]
KD = ["hard_kd", "soft_kd"]
OUT = ROOT / "outputs/figures/qualitative"
TOP = 3
A3 = "windshield_contamination"


class Item:
    """test 이미지 한 장의 GT, 원본 속성, 다섯 조건의 답과 점수."""

    def __init__(self, gt, preds):
        self.name, self.image, self.gt, self.ctx, self.tod = gt["name"], gt["image"], gt["flags"], gt["context"], gt["time_of_day"]
        self.ans = {c: preds[c]["flags"] for c in CONDS}
        self.score = {c: preds[c]["scores"] for c in CONDS}
        for c in CONDS:
            for f in FLAGS:  # 답과 점수의 방향이 같은지 검사 (0.5 동점은 허용)
                s = self.score[c][f]
                assert abs(s - .5) < 1e-4 or (s > .5) == self.ans[c][f], (self.name, c, f)

    def ok(self, c, f):
        return self.ans[c][f] == self.gt[f]

    def says(self, conds, f, value):
        return all(self.ans[c][f] is value for c in conds)

    def kd_mean(self, f):
        return sum(self.score[c][f] for c in KD) / len(KD)

    def conf(self, c, f):
        """조건 c가 자기 답에 준 점수."""
        return self.score[c][f] if self.ans[c][f] else 1 - self.score[c][f]


# 각 case: (id, 제목, 순위 점수 설명, 매칭 함수). 매칭 함수는 [(순위 점수, 표시할 flag 목록)]을 돌려준다.
def case1(x):
    f, g = "tunnel_exposure", "tunnel"
    hit = x.gt[f] and x.says([*KD, "teacher"], g, True) and x.says([*KD, "teacher"], f, False) and x.ok("gt_sft", f) and x.ok("gt_sft", g)
    return [(x.kd_mean(g), [g, f])] if hit else []


def case2(x):
    f = "sun_glare"
    hit = x.ctx["illumination"] == "sun_glare" and x.ctx["light_exposure"] is False and x.says(KD, f, True)
    return [(x.kd_mean(f), [f])] if hit else []


def case3(tod):
    return lambda x: [(x.score["gt_sft"][A3], [A3])] if x.tod == tod and x.gt[A3] and x.says(KD, A3, False) and x.ans["gt_sft"][A3] else []


def case4(x):
    f = "dark"
    return [(x.score["zeroshot"][f], [f])] if x.tod == "night" and not x.gt[f] and x.ans["zeroshot"][f] and x.says(KD, f, False) else []


def case5(x):
    f = "dark"
    return [(x.score["gt_sft"][f], [f])] if x.gt[f] and x.says(KD, f, False) and x.ans["gt_sft"][f] else []


def case6(f):
    return lambda x: [(x.conf("zeroshot", f), [f])] if not x.ok("zeroshot", f) and all(x.ok(c, f) for c in KD) else []


def case7(x):
    return [(min(x.conf(c, f) for c in CONDS), [f]) for f in FLAGS
            if not any(x.ok(c, f) for c in CONDS) and all(x.score[c][f] > .9 or x.score[c][f] < .1 for c in CONDS)]


CASES = [
    ("1", "GT tunnel_exposure, KD와 teacher는 tunnel로만 답함, gt_sft 정답", "두 KD의 tunnel 점수 평균", case1),
    ("2", "KD의 sun_glare 오탐 (GT illumination = sun_glare, light_exposure = false)", "두 KD의 sun_glare 점수 평균", case2),
    ("3a", "windshield_contamination, 낮: GT 양성, 두 KD 미탐, gt_sft 정답", "gt_sft의 windshield_contamination 점수", case3("daytime")),
    ("3b", "windshield_contamination, 밤: GT 양성, 두 KD 미탐, gt_sft 정답", "gt_sft의 windshield_contamination 점수", case3("night")),
    ("4", "가로등이 있는 밤: zeroshot은 dark = true, 두 KD는 false (정답)", "zeroshot의 dark 점수", case4),
    ("5", "GT dark: 두 KD 미탐, gt_sft 정답", "gt_sft의 dark 점수", case5),
    ("6a", "fog: zeroshot 오답, 두 KD 정답", "zeroshot이 자기 오답에 준 점수", case6("fog")),
    ("6b", "construction_zone: zeroshot 오답, 두 KD 정답", "zeroshot이 자기 오답에 준 점수", case6("construction_zone")),
    ("7", "GT 오류 의심: 다섯 조건이 모두 GT와 다르고 점수가 모두 > 0.9 또는 < 0.1", "다섯 조건이 자기 답에 준 점수의 최솟값", case7),
]

# case 4의 가로등은 GT 라벨이 없어 순위 1~29위를 눈으로 확인함. 켜진 가로등 램프가 뚜렷한 첫 3장.
# 나머지 26장은 건너뜀. 이 중 9, 10, 16위는 멀리 작은 불빛이 있으나 가로등인지 불확실함.
STREETLIGHT = ["bf80a27d-2933a89a.jpg", "b4d18d1a-e9faf80a.jpg", "ba65317f-d4aba330.jpg"]

# 이미지를 직접 보고 적은 설명 (선정에는 쓰지 않음)
NOTES = {
    ("1", "b8da2353-61f13dfb.jpg"): "양쪽 벽 위에 조명이 줄지어 켜진 터널 안",
    ("1", "c1715aef-9c4e4c40.jpg"): "조명이 줄지어 켜진 굽은 터널 안",
    ("1", "bc886d37-5b22c313.jpg"): "천장에 조명과 붉은 후미등이 반사된, 정체 중인 터널 안",
    ("2", "bee09035-01100c39.jpg"): "강한 햇빛 줄기가 화면을 가로지름. 육안으로는 빛 노출이 있어 보여 GT light_exposure = false가 의심됨",
    ("2", "bfaca2bb-22fbe726.jpg"): "건물 사이의 하얗게 날아간 하늘과 햇빛 줄기",
    ("2", "beb712cc-ee31a67b.jpg"): "나무 위쪽의 햇빛과 앞유리에 번진 빛",
    ("3a", "bebc2a98-728ce6e0.jpg"): "고가 철로 아래 젖은 도로, 앞유리 위쪽의 얼룩이 흐릿함",
    ("3a", "c4c5ba90-bb1f87c2.jpg"): "앞유리 전체에 흐린 점이 퍼져 있음. 물방울인지 먼지인지 구분이 어려움",
    ("3a", "b5fc1373-94aaab40.jpg"): "어두운 지하차도 출구, 앞유리에 작은 점이 많음. 물방울일 수 있음",
    ("3b", "b78dd814-b57822af.jpg"): "눈이 쌓인 밤길, 앞유리 위쪽 전체에 얼룩이 퍼져 있음",
    ("3b", "c82e10a6-a19ceb0b.jpg"): "젖은 밤길, 앞유리에 작은 점이 흩어져 있음. 물방울일 수 있음",
    ("3b", "c06defbe-d63aaecb.jpg"): "젖은 밤길, 신호등 빛이 앞유리의 방울에 둥글게 번짐. 물방울일 수 있음",
    ("4", "bf80a27d-2933a89a.jpg"): "머리 위 가로등 하나와 먼 불빛이 보이는 밤길",
    ("4", "b4d18d1a-e9faf80a.jpg"): "좌우에 가로등이 켜진 밤 교차로",
    ("4", "ba65317f-d4aba330.jpg"): "앞차 후미등과 멀리 줄지어 선 가로등",
    ("5", "ca3bbb0a-255bb069.jpg"): "전조등만 도로를 비추는 숲길. 먼 곳에 작은 불빛 두 개가 있음",
    ("5", "c605bc6e-a4a48e5c.jpg"): "눈 쌓인 어두운 길. 먼 불빛이 여러 개 보여 프롬프트의 dark 정의와는 맞지 않을 수 있음",
    ("5", "b4c86653-a5abaf4e.jpg"): "어두운 커브길, 오른쪽에 앞차 후미등이 보임",
    ("6a", "b26cfcdc-7b00747d.jpg"): "흐리고 젖은 거리를 와이퍼가 가림. 안개는 보이지 않음",
    ("6a", "b1d0a191-5490450b.jpg"): "눈 더미가 있는 교차로, 하늘이 하얗게 날아감. 안개는 보이지 않음",
    ("6a", "c1b16eee-24ccb54b.jpg"): "앞유리의 빗물 때문에 앞이 흐릿함",
    ("6b", "ca55fb23-6aec0f71.jpg"): "길가에 짓고 있는 건물과 크레인이 있음. 도로 위 공사 표지는 보이지 않음",
    ("6b", "c4f723f1-5ba8f7ee.jpg"): "매우 어두운 밤, 가림막 같은 담장만 보임",
    ("6b", "b48fc70b-34dc3139.jpg"): "철망 울타리와 멀리 짓고 있는 건물이 있음. 도로 위 공사 표지는 보이지 않음",
    ("7", "c556b94f-70bb8f52.jpg"): "공사용 드럼, 방호벽, 화살표 표시등이 뚜렷함. GT 누락으로 보임",
    ("7", "c7eab2ff-29602d7b.jpg"): "공사용 드럼이 줄지어 있고 주황색 표지판이 있음. GT 누락으로 보임",
    ("7", "bb321d10-119ded2e.jpg"): "맑은 낮, 앞유리 오염이 거의 보이지 않음. GT 오류로 보임",
}


def load():
    names = read_split("test")
    gt = {r["name"]: r for r in read_gt("val")}
    preds = {}
    for c in CONDS:
        rows = {r["name"]: r for r in map(json.loads, open(ROOT / f"outputs/predictions/{c}/test.jsonl", encoding="utf-8"))}
        assert rows.keys() == set(names), c
        preds[c] = rows
    return [Item(gt[n], {c: preds[c][n] for c in CONDS}) for n in names]


def rank(items, match):
    # 반올림: 같은 logit 차이에서 나온 점수가 1e-6쯤 달라 동점이 깨지는 것을 막는다
    found = [(s, x, flags) for x in items for s, flags in match(x)]
    return sorted(found, key=lambda t: (-round(t[0], 4), t[1].name, t[2]))


def fmt(s):
    return "<0.001" if s < .001 else ">0.999" if s > .999 else f"{s:.3f}"


def pick(cid, found):
    """[(순위, 점수, Item, flag 목록)]"""
    ranked = [(i, *t) for i, t in enumerate(found, 1)]
    if cid == "4":
        ranked = [t for t in ranked if t[2].name in STREETLIGHT]
        assert len(ranked) == TOP
    return ranked[:TOP]


# ---------- 패널 ----------
W, IMG_H, PAD, ROW = 1280, 720, 24, 38
INK, MUTED, GOOD, BAD = "#1a1a1a", "#666666", "#1b6e3c", "#b3261e"
font = lambda size, bold=False: ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if bold else ''}.ttf", size)


def draw_panel(x, cid, k, flags, path):
    """위: 이미지. 아래 왼쪽: GT flag 10개와 원본 속성. 아래 오른쪽: 조건별 답과 점수."""
    n_rows = len(flags) * (len(CONDS) + 2)
    h = PAD * 2 + 34 + max(n_rows * ROW, 10 * 30 + 150)
    im = Image.new("RGB", (W, IMG_H + h), "white")
    im.paste(Image.open(x.image).convert("RGB").resize((W, IMG_H)), (0, 0))
    d = ImageDraw.Draw(im)
    top = IMG_H + PAD
    d.text((PAD, top), f"Case {cid}-{k}   {x.name}", font=font(20), fill=MUTED)
    y = top + 40
    d.text((PAD, y), "GT flags", font=font(20, True), fill=INK)
    for i, f in enumerate(FLAGS):
        on = x.gt[f]
        d.text((PAD, y + 32 + i * 28), f, font=font(19, on or f in flags), fill=INK if on or f in flags else MUTED)
        d.text((PAD + 330, y + 32 + i * 28), str(on).lower(), font=font(19, on), fill=INK if on or f in flags else MUTED)
    y2 = y + 32 + 10 * 28 + 12
    for i, keys in enumerate((("time_of_day", "illumination"), ("light_exposure", "tunnel"), ("precipitation", "clear_windshield"))):
        d.text((PAD, y2 + i * 25), "   ".join(f"{key}={x.ctx[key]}" for key in keys), font=font(16), fill=MUTED)
    left = 600
    for f in flags:
        d.text((left, y), f"{f}   (GT = {str(x.gt[f]).lower()})", font=font(20, True), fill=INK)
        for t, dx in (("answer", 170), ("score", 300), ("vs GT", 520)):
            d.text((left + dx, y + 32), t, font=font(16), fill=MUTED)
        y += ROW + 20
        for c in CONDS:
            good, s = x.ok(c, f), x.score[c][f]
            d.text((left, y), c, font=font(20), fill=INK)
            d.text((left + 170, y), str(x.ans[c][f]).lower(), font=font(20), fill=INK)
            d.text((left + 300, y), fmt(s), font=font(20), fill=INK)
            d.rectangle((left + 395, y + 7, left + 495, y + 19), fill="#e6e6e6")
            d.rectangle((left + 395, y + 7, left + 395 + round(100 * s), y + 19), fill="#5b7083")
            d.text((left + 520, y), "correct" if good else "wrong", font=font(20, True), fill=GOOD if good else BAD)
            y += 32
        y += 12
    im.save(path)


# ---------- index.md ----------
def describe(x, flags):
    f = flags[-1]
    return f"GT {f} = {str(x.gt[f]).lower()}, " + ", ".join(f"{c} {str(x.ans[c][f]).lower()} {fmt(x.score[c][f])}" for c in CONDS)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--list", type=int)
    args = p.parse_args()
    items = load()
    summary, body = [], []
    OUT.mkdir(parents=True, exist_ok=True)
    for cid, title, key, match in CASES:
        found = rank(items, match)
        n_img = len({x.name for _, x, _ in found})
        print(f"== {cid} {title}: {len(found)}건, {n_img}장", dict(Counter(f"{f[-1]}={x.gt[f[-1]]}" for _, x, f in found)))
        if args.list:
            for s, x, flags in found[:args.list]:
                print(f"  {s:.4f}", x.name, describe(x, flags))
            continue
        summary.append([cid, title, f"{n_img:,}장" + (f" ({len(found)}건)" if len(found) != n_img else ""), key])
        rows = []
        for k, (r, s, x, flags) in enumerate(pick(cid, found), 1):
            file = f"case{cid}_{k}_{Path(x.name).stem}.png"
            draw_panel(x, cid, k, flags, OUT / file)
            rows.append(f"| [{cid}-{k}]({file}) | {x.name} | {r} | {s:.4f} | {NOTES[cid, x.name]}. {describe(x, flags)} |")
            print(" ", rows[-1])
        extra = []
        if cid == "4":
            extra = ["가로등은 GT에 라벨이 없어 조건에 맞는 전체 장수에는 반영되지 않았습니다. 순위 1~29위를 눈으로 보고 켜진 가로등이 뚜렷한 첫 3장을 골랐습니다.",
                     "9, 10, 16위는 멀리 작은 불빛이 있으나 가로등인지 불확실해 건너뛰었습니다. 가로등 조건을 빼면 1~3위는 " + ", ".join(x.name for _, x, _ in found[:3]) + "입니다.", ""]
        if cid == "7":
            by = Counter(f"{f[0]} (GT {str(x.gt[f[0]]).lower()})" for _, x, f in found)
            extra = ["flag별 건수: " + ", ".join(f"{k} {v}" for k, v in by.most_common()) + ".", ""]
        body += [f"## Case {cid}. {title}", "", f"조건에 맞는 이미지: {n_img:,}장. 순위 점수: {key}.", "", *extra,
                 "| 패널 | 이미지 | 순위 | 순위 점수 | 내용 |", "|---|---|---:|---:|---|", *rows, ""]
    if args.list:
        return
    head = ["# 정성 예시 후보 (test)", "", "src/experiments/qualitative.py가 생성합니다. 직접 고치지 마세요.", "",
            f"- 대상: test {len(items):,}장. test_rare는 쓰지 않음.",
            "- 선정: 순위 점수(소수 4자리로 반올림)가 높은 순, 동점이면 이미지 이름순으로 앞 3장. case 4만 가로등을 눈으로 확인함.",
            "- KD는 hard_kd와 soft_kd가 모두 해당할 때만 셈. 정답은 해당 flag의 답이 GT와 같다는 뜻.",
            "- 답은 모델이 생성한 true/false, 점수는 p(true)/(p(true)+p(false)).",
            "- 점수가 높은 예시이므로 그 case의 평균적인 모습은 아님.",
            "- 장면 설명은 이미지를 보고 쓴 관찰이며 선정에는 쓰지 않음.", "",
            "## 전체 건수", "", md_table(["case", "조건", "맞는 이미지", "순위 점수"], summary), ""]
    (OUT / "index.md").write_text("\n".join(head + body), encoding="utf-8")


if __name__ == "__main__":
    main()
