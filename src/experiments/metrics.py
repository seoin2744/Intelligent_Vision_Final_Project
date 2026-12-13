"""이진 분류 지표. 정의할 수 없으면 None."""


def prf(gt, pred):
    tp = sum(g and p for g, p in zip(gt, pred, strict=True))
    fp, fn = sum(pred) - tp, sum(gt) - tp
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None}


def average_precision(gt, score):
    """sum (R_n - R_{n-1}) P_n. 동점은 한 묶음으로 처리 (sklearn과 같은 정의)."""
    total = sum(gt)
    if not total:
        return None
    pairs = sorted(zip(score, gt, strict=True), key=lambda x: -x[0])
    ap = tp = prev = 0
    for i, (s, g) in enumerate(pairs, 1):
        tp += g
        if i == len(pairs) or pairs[i][0] != s:
            ap += (tp - prev) / total * tp / i
            prev = tp
    return ap
