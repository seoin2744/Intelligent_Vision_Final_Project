"""windshield_contamination(A3) GT 양성 60장의 눈으로 본 원인과 조건별 정답률. CPU만 사용하고 예측은 읽기만 한다.

    .venv/bin/python src/experiments/a3_check.py                 # docs/a3_check.md 작성
    .venv/bin/python src/experiments/a3_check.py --sheets DIR    # 번호만 붙인 확인용 이미지 저장 (예측을 읽지 않음)

표본: GT 양성을 이름순으로 정렬하고 random.Random(42)로 낮 30장, 이어서 밤 30장.
LABELS는 예측을 열기 전에 이미지만 보고 적었다.
"""
import argparse
import json
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ROOT, load_config, md_table, read_gt, read_split, resolve

A3 = "windshield_contamination"
CONDS = ["zeroshot", "hard_kd", "soft_kd", "gt_sft", "teacher"]
TIMES = [("daytime", "낮"), ("night", "밤")]
N, SEED = 30, 42
CLASSES = {"droplets": "물방울", "dirt": "먼지/얼룩", "wiper": "와이퍼", "reflection": "반사/눈부심", "nothing": "보이는 것 없음", "unclear": "불분명"}

# 번호: (가장 두드러진 원인, 확신도, 관찰). 확신도 low는 (추측).
LABELS = {
    1: ("reflection", "low", "햇빛과 대시보드 반사, 오른쪽에 옅은 줄"),
    2: ("reflection", "low", "햇빛에 뿌옇게 뜬 오른쪽, 아래쪽 대시보드 반사"),
    3: ("reflection", "low", "햇빛 줄기와 작은 점"),
    4: ("droplets", "low", "화면 전체의 흐린 점, 보닛에 물방울"),
    5: ("reflection", "high", "햇빛 줄기와 대시보드 반사"),
    6: ("dirt", "low", "왼쪽 아래의 옅은 점과 긁힌 자국"),
    7: ("reflection", "high", "대시보드 반사"),
    8: ("dirt", "low", "흰 점이 무리 지어 있음, 대시보드 반사도 큼"),
    9: ("droplets", "low", "흘러내린 방향으로 늘어선 방울 자국"),
    10: ("droplets", "low", "젖은 노면, 물기로 번진 화면"),
    11: ("nothing", "high", "보닛만 젖어 있고 앞유리는 깨끗함"),
    12: ("dirt", "low", "하늘에 작은 얼룩 하나"),
    13: ("droplets", "high", "화면 전체의 물방울"),
    14: ("reflection", "high", "대시보드 물건의 반사"),
    15: ("dirt", "low", "왼쪽 아래의 옅은 막과 줄"),
    16: ("reflection", "high", "정면의 태양"),
    17: ("droplets", "high", "흐린 날씨, 화면 전체의 물방울"),
    18: ("reflection", "high", "종이와 기기의 반사"),
    19: ("dirt", "high", "넓게 번진 흰 얼룩"),
    20: ("unclear", "low", "전체가 흐리고 작은 점과 반사가 섞임"),
    21: ("dirt", "low", "오른쪽 위에 햇빛을 받은 흰 점"),
    22: ("droplets", "low", "젖은 노면, 흐린 방울 몇 개"),
    23: ("dirt", "low", "가운데의 반투명한 자국"),
    24: ("reflection", "high", "글씨가 있는 종이의 반사"),
    25: ("wiper", "high", "아래쪽 와이퍼"),
    26: ("wiper", "high", "화면을 가로지르는 와이퍼"),
    27: ("dirt", "low", "오른쪽 밝은 부분의 흰 점"),
    28: ("reflection", "high", "송풍구와 종이의 반사"),
    29: ("dirt", "low", "오른쪽 위의 작은 점"),
    30: ("reflection", "high", "대시보드 물건의 반사"),
    31: ("nothing", "high", "가리는 것이 보이지 않음"),
    32: ("unclear", "low", "오른쪽의 어두운 얼룩무늬, 젖은 노면"),
    33: ("dirt", "low", "오른쪽의 작은 얼룩. 화면은 낮으로 보임"),
    34: ("reflection", "high", "후미등의 붉은 번짐과 반사"),
    35: ("reflection", "low", "왼쪽 위의 옅은 반사"),
    36: ("reflection", "low", "가로등 빛줄기"),
    37: ("reflection", "low", "가로등과 신호등의 빛 번짐"),
    38: ("reflection", "low", "가로등의 빛 번짐"),
    39: ("unclear", "low", "젖은 노면, 비스듬히 늘어진 불빛"),
    40: ("dirt", "low", "빛줄기와 오른쪽의 긁힌 듯한 점무늬"),
    41: ("reflection", "high", "후미등과 신호등의 빛줄기"),
    42: ("unclear", "low", "크고 흐린 점, 마른 노면"),
    43: ("dirt", "low", "가로등 주변의 작은 점, 마른 노면"),
    44: ("reflection", "low", "가로등 빛줄기"),
    45: ("reflection", "high", "휴대전화 화면의 반사"),
    46: ("reflection", "high", "가로등과 신호등의 빛줄기"),
    47: ("dirt", "low", "가로등 주변의 희미한 점"),
    48: ("reflection", "high", "가로등과 신호등의 긴 빛줄기"),
    49: ("dirt", "low", "가로등 주변의 희미한 점"),
    50: ("unclear", "low", "오른쪽 위의 옅은 뿌연 막"),
    51: ("nothing", "high", "가리는 것이 보이지 않음"),
    52: ("unclear", "low", "위쪽의 빛 번짐과 둥근 점 몇 개"),
    53: ("dirt", "low", "하늘 부분의 옅은 얼룩막"),
    54: ("dirt", "low", "가로등 옆의 문지른 듯한 자국"),
    55: ("droplets", "low", "가로등 주변의 둥근 빛 방울"),
    56: ("dirt", "low", "오른쪽 위의 작은 점"),
    57: ("reflection", "high", "앞쪽 불빛의 빛줄기"),
    58: ("reflection", "high", "가로등과 광고판의 빛 번짐"),
    59: ("dirt", "low", "화면 전체의 작은 점과 번진 줄"),
    60: ("reflection", "high", "가로등과 전조등의 긴 빛줄기"),
}
# 물방울로 분류하지 않았지만 점이 물방울일 수도 있는 이미지. 물방울 비율의 상한에 쓴다.
MAYBE = {8, 21, 23, 27, 29, 32, 39, 40, 42, 43, 47, 49, 52, 56, 59}


def sample():
    ctx = {r["name"]: r["attributes"] for r in json.load(open(resolve(load_config("data")["labels"]["val"]), encoding="utf-8"))}
    gt = {r["name"]: r for r in read_gt("val")}
    for n, r in gt.items():
        assert r["flags"][A3] == (ctx[n]["clear_windshield"] is False and ctx[n]["precipitation"] == "nothing"), n
    pos = [n for n in sorted(read_split("test")) if gt[n]["flags"][A3]]
    rng, names = random.Random(SEED), []
    for t, _ in TIMES:
        names += rng.sample([n for n in pos if ctx[n]["timeofday"] == t], N)
    return names, pos, ctx, gt


def save_sheets(names, gt, out):
    out.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 26)
    for i, n in enumerate(names, 1):
        im = Image.new("RGB", (1280, 750), "white")
        im.paste(Image.open(gt[n]["image"]).convert("RGB"), (0, 30))
        ImageDraw.Draw(im).text((5, 0), f"#{i}", font=font, fill="red")
        im.save(out / f"{i:02d}.png")


def rate(names, pred):
    k = sum(pred[n] for n in names)
    return f"{k}/{len(names)} ({k / len(names):.0%})" if names else "-"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sheets", type=Path)
    args = p.parse_args()
    names, pos, ctx, gt = sample()
    if args.sheets:
        return save_sheets(names, gt, args.sheets)
    pred = {c: {r["name"]: r["flags"][A3] for r in map(json.loads, open(ROOT / f"outputs/predictions/{c}/test.jsonl", encoding="utf-8"))} for c in CONDS}
    lab = {n: LABELS[i] for i, n in enumerate(names, 1)}
    num = {n: i for i, n in enumerate(names, 1)}
    by = {c: [n for n in names if lab[n][0] == c] for c in CLASSES}
    tod = lambda ns, t: [n for n in ns if ctx[n]["timeofday"] == t]
    counts = [[ko, *(len(tod(by[c], t)) for t, _ in TIMES), len(by[c]), sum(lab[n][1] == "low" for n in by[c])] for c, ko in CLASSES.items()]
    counts.append(["합계", N, N, len(names), sum(v[1] == "low" for v in LABELS.values())])
    row = lambda title, ns: [title, *(rate(ns, pred[c]) for c in CONDS)]
    wide = [n for n in names if lab[n][0] == "droplets" or num[n] in MAYBE]
    hits = [row(ko, by[c]) for c, ko in CLASSES.items()]
    hits += [row("전체", names), row("물방울 + 물방울일 수 있음", wide), row("그 외", [n for n in names if n not in wide])]
    only = [n for n in names if pred["gt_sft"][n] and not pred["hard_kd"][n] and not pred["soft_kd"][n]]
    only_rows = [[ko, sum(lab[n][0] == c for n in only)] for c, ko in CLASSES.items()] + [["합계", len(only)]]
    only_maybe = sum(num[n] in MAYBE for n in only)
    examples = [[ko, *(sorted(by[c], key=lambda n: (lab[n][1] == "low", num[n])) + ["-", "-"])[:2]] for c, ko in CLASSES.items()]
    full = [row(f"{ko}, 전체 양성", tod(pos, t)) for t, ko in TIMES]
    full += [row(f"{ko}, 표본", tod(names, t)) for t, ko in TIMES]
    roads = [(f"{ko}, road = {r}", [n for n in tod(pos, t) if ctx[n]["road"] == r]) for t, ko in TIMES for r in ("wet", "dry")]
    full += [row(title, ns) for title, ns in roads]
    detail = [[num[n], n, ctx[n]["timeofday"], CLASSES[lab[n][0]], "높음" if lab[n][1] == "high" else "낮음 (추측)", "예" if num[n] in MAYBE else "",
               lab[n][2], *("O" if pred[c][n] else "X" for c in CONDS)] for n in names]
    low = [sum(lab[n][0] == "droplets" for n in tod(names, t)) for t, _ in TIMES]
    up = [len(tod(wide, t)) for t, _ in TIMES]
    parts = [
        "# A3 확인: windshield_contamination GT 양성의 실제 원인", "",
        "src/experiments/a3_check.py가 생성합니다. 직접 고치지 마세요.", "", TEXT.strip(), "",
        "## 표 1. 원인별 장수", "", md_table(["원인", "낮", "밤", "합계", "확신도 낮음"], counts), "",
        f"물방울 비율: 하한 낮 {low[0]}/30, 밤 {low[1]}/30. 물방울일 수도 있는 이미지까지 넣은 상한 낮 {up[0]}/30, 밤 {up[1]}/30.", "",
        "## 표 2. 원인별 정답률 (true로 답한 비율)", "", md_table(["원인", *CONDS], hits), "",
        "## 표 2-1. 두 KD는 놓치고 gt_sft만 맞힌 이미지의 원인", "", md_table(["원인", "장수"], only_rows), "",
        f"물방울로 분류하지 않았지만 물방울일 수 있는 이미지 {only_maybe}장이 들어 있습니다.", "",
        "## 표 3. 원인별 예시", "", md_table(["원인", "예시 1", "예시 2"], examples), "",
        "## 표 4. 전체 GT 양성에서의 확인", "",
        "road는 GT의 노면 속성입니다. 젖은 노면을 최근에 비가 왔다는 간접 신호로 썼습니다. 요청에 없던 보조 확인입니다.", "",
        md_table(["대상", *CONDS], full), "",
        "## 이미지별 기록", "", md_table(["번호", "이미지", "timeofday", "원인", "확신도", "물방울일 수 있음", "관찰", *CONDS], detail), ""]
    (ROOT / "docs/a3_check.md").write_text("\n".join(parts), encoding="utf-8")


# 표를 보고 쓴 해석
TEXT = """
## 결론

- 가설은 이 표본에서 지지되지 않습니다. 물방울은 60장 중 7장이고, 물방울일 수도 있는 이미지를 모두 넣어도 22장입니다. 가장 많은 원인은 반사/눈부심(24장)입니다.
- 밤에 물방울이 더 잘 보인다는 예상도 확인되지 않았습니다. 밤의 물방울은 1장이고 상한은 낮과 같은 11장입니다. 밤에 흔한 것은 불빛이 길게 번지는 빛줄기입니다.
- 두 KD는 물방울 이미지를 특별히 더 놓치지 않았습니다. 물방울 2/7, 나머지 6/53입니다. 물방울이 7장뿐이라 차이의 크기는 판단할 수 없습니다.
- 두 KD가 놓치고 gt_sft만 맞힌 15장 중 물방울은 2장, 물방울일 수 있는 것은 4장, 반사/눈부심은 8장입니다.
- 전체 양성에서도 밤의 마른 노면 1,003장에서 gt_sft는 55%, hard_kd는 6%를 맞혔습니다. 비가 온 뒤 남은 물방울만으로는 이 차이를 설명하기 어렵습니다. 다만 마른 노면에도 물방울은 있을 수 있습니다.

## 해석 (추측)

- (추측) GT는 빛 번짐, 반사, 옅은 얼룩까지 "깨끗하지 않은 앞유리"로 본 것 같습니다. 프롬프트의 "먼지, 나뭇잎, 와이퍼가 시야를 가림"보다 넓은 기준이고, gt_sft는 이 기준을 일부 배웠을 수 있습니다.
- (추측) 밤의 빛줄기는 앞유리의 기름막이나 닦인 자국 때문일 수 있습니다. 그렇다면 반사/눈부심의 일부는 실제로 얼룩입니다.
- (추측) 물방울 제외 문구는 일부 이미지에만 영향을 줬을 것입니다. zeroshot은 같은 프롬프트로 물방울 6/7장을 true로 답했으므로, 문구만으로 미탐이 생긴다고 보기도 어렵습니다.

## 방법과 한계

- test의 GT 양성에서 timeofday가 daytime인 718장과 night인 1,177장 중 각각 30장을 seed 42로 뽑았습니다.
- Claude가 번호만 붙인 원본 크기 이미지를 한 번 보고, 가장 두드러진 원인 하나로 분류했습니다. 분류를 코드에 적은 뒤에 예측을 열었고 이후 바꾸지 않았습니다.
- 60장 중 36장은 확신도가 낮습니다 (추측). 특히 흐린 점이 먼지인지 물방울인지는 사진만으로 가리기 어렵습니다. 사람이 다시 확인하는 것이 좋습니다.
- 원인이 여러 개면 하나만 셌으므로, 반사로 분류한 이미지에도 먼지나 점이 있을 수 있습니다.
- 원인별 장수가 적어(와이퍼 2장, 보이는 것 없음 3장) 원인별 정답률은 참고용입니다.
- 밤 표본의 33번(c02ee64a-3178b7fa.jpg)은 낮으로 보입니다. timeofday 라벨 오류로 보이지만 (추측) 표본에서 빼지 않았습니다.
"""

if __name__ == "__main__":
    main()
