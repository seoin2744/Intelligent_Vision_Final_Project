"""configs/splits.yaml -> data/splits/*.txt (한 줄에 이미지 파일명 하나)"""
import math
import random

from common import load_config, read_gt, resolve


def positives(records, flag):
    return [n for n, r in records.items() if r["flags"][flag]]


def top_up(chosen, candidates, target, rng):
    """candidates 중 이미 뽑힌 것을 세고, target에 모자란 만큼 추가로 뽑는다."""
    rest = [n for n in candidates if n not in chosen]
    need = max(0, target - (len(candidates) - len(rest)))
    chosen.update(rng.sample(rest, min(need, len(rest))))


def ordered_pool(avail, flags, cfg, rng):
    """목표 곡선에 뒤처진 flag가 있으면 그 양성을, 없으면 무작위 이미지를 다음 순서에 놓는다."""
    names = list(avail)
    rng.shuffle(names)
    queues = {f: [n for n in names if avail[n]["flags"][f]] for f in flags}
    total = {f: len(q) for f, q in queues.items()}
    at = cfg["guarantee_at"]
    quota = {f: min(total[f], cfg["min_positives"]) for f in flags}
    lookahead = len(flags)  # 여러 flag가 동시에 밀려도 guarantee_at 전에 채워지도록

    def target(f, i):
        return min(total[f], math.ceil(quota[f] * (i + lookahead) / at))

    order, used, have = [], set(), dict.fromkeys(flags, 0)
    random_queue = iter(names)
    while len(order) < cfg["size"]:
        i = len(order) + 1
        behind = [f for f in flags if have[f] < target(f, i)]
        if behind:
            f = min(behind, key=lambda f: have[f] / target(f, i))
            n = next(n for n in queues[f] if n not in used)
        else:
            n = next(n for n in random_queue if n not in used)
        order.append(n)
        used.add(n)
        for f in flags:
            have[f] += avail[n]["flags"][f]
    for f in flags:
        got = sum(avail[n]["flags"][f] for n in order[:at])
        assert got >= quota[f], f"{f}: 앞 {at}장에 양성 {got} < {quota[f]}"
    return order


def main():
    cfg, flags = load_config("splits"), list(load_config("edge_cases")["flags"])
    rng = random.Random(cfg["seed"])
    train = {r["name"]: r for r in sorted(read_gt("train"), key=lambda r: r["name"])}
    val = {r["name"]: r for r in sorted(read_gt("val"), key=lambda r: r["name"])}
    by_rarity = lambda fs, recs: sorted(fs, key=lambda f: len(positives(recs, f)))

    # 희귀한 flag부터 채운다. 이미 채운 flag의 양성은 더 뽑지 않아 flag별로 정확히 fraction만큼 들어간다.
    rare = cfg["rare_holdout"]
    holdout, done = set(), []
    for f in by_rarity(rare["flags"], train):
        p = positives(train, f)
        target = int(len(p) * rare["fraction"])
        allowed = [n for n in p if n in holdout or not any(train[n]["flags"][d] for d in done)]
        top_up(holdout, allowed, target, rng)
        done.append(f)
    for f in rare["flags"]:
        p = positives(train, f)
        assert len(holdout & set(p)) == int(len(p) * rare["fraction"]), f"rare_holdout {f} 비율 불일치"

    avail = {n: r for n, r in train.items() if n not in holdout}
    dev = set()
    for f in by_rarity(flags, avail):
        key = "min_positives_rare" if f in rare["flags"] else "min_positives_per_flag"
        top_up(dev, positives(avail, f), cfg["dev"][key], rng)
    assert len(dev) <= cfg["dev"]["size"]
    top_up(dev, list(avail), cfg["dev"]["size"], rng)

    avail = {n: r for n, r in avail.items() if n not in dev}
    pool = ordered_pool(avail, flags, cfg["train_pool_ordered"], rng)

    val_rare = [n for n, r in val.items() if any(r["flags"][f] for f in rare["flags"])]
    splits = {"test": list(val), "rare_holdout": sorted(holdout), "test_rare": sorted(holdout) + val_rare,
              "dev": sorted(dev), "train_pool_ordered": pool}

    for name, items in splits.items():
        assert len(items) == len(set(items)), f"{name}: 중복"
    assert len(pool) == cfg["train_pool_ordered"]["size"] and len(dev) == cfg["dev"]["size"]
    assert not set(pool) & dev and not set(pool) & holdout and not dev & holdout, "학습용 분할끼리 겹침"
    assert not (set(pool) | dev | holdout) & set(val), "val 이미지가 학습용 분할에 있음"

    out = resolve(load_config("data")["splits_dir"])
    out.mkdir(parents=True, exist_ok=True)
    for name, items in splits.items():
        (out / f"{name}.txt").write_text("\n".join(items) + "\n")
        print(name, len(items))


if __name__ == "__main__":
    main()
