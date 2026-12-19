"""후속 실험 2의 표본: 쓰지 않은 train 이미지에서 E1 평가 3,000장과 E2 학습 300장. 이미 있으면 같은지만 확인한다."""
import random

from common import load_config, read_gt, read_split, resolve

SEED, SIZES = 7, {"e1_eval3000": 3000, "gt_random300": 300}


def main():
    used = set().union(*(read_split(s) for s in ("dev", "rare_holdout", "train_pool_ordered", "test", "test_rare")))
    pool = sorted(r["name"] for r in read_gt("train") if r["name"] not in used)
    names = random.Random(SEED).sample(pool, sum(SIZES.values()))
    assert len(set(names)) == len(names) and not set(names) & used
    for split, n in SIZES.items():
        part, names = names[:n], names[n:]
        path = resolve(load_config("data")["splits_dir"]) / f"{split}.txt"
        if path.exists():
            assert path.read_text().split() == part, f"기존 목록과 다름: {path}"
        else:
            path.write_text("\n".join(part) + "\n")
        print(split, len(part), f"(남은 풀 {len(pool):,}장에서)")


if __name__ == "__main__":
    main()
