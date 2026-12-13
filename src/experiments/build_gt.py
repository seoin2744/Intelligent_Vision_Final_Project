"""Context 라벨 + configs/edge_cases.yaml 규칙 -> data/gt_{train,val}.jsonl"""
import json

from common import load_config, resolve

CONTEXT_ATTRS = ["time_of_day", "sky", "illumination", "precipitation", "infrastructure", "road", "tunnel",
                 "construction_site", "clear_windshield", "light_exposure", "reflections"]


def flag_value(when, ctx, undefined):
    if any(ctx.get(a, undefined) == undefined for a in when):
        return False
    return all(ctx[a] in allowed for a, allowed in when.items())


def main():
    data, rules = load_config("data"), load_config("edge_cases")
    flags, cats, undefined = rules["flags"], rules["categories"], rules["undefined_value"]
    assert sorted(f for c in cats.values() for f in c["flags"]) == sorted(flags), "대분류와 flag 목록 불일치"
    for split in ("train", "val"):
        records = json.loads(resolve(data["labels"][split]).read_text())
        image_dir = resolve(data["images"][split])
        out = resolve(data["gt"][split])
        seen = set()
        with open(out, "w", encoding="utf-8") as f:
            for r in records:
                assert r["name"] not in seen, f"중복 이미지: {r['name']}"
                seen.add(r["name"])
                ctx = {a: r["attributes"][a] for a in CONTEXT_ATTRS}
                fl = {k: flag_value(v["when"], ctx, undefined) for k, v in flags.items()}
                f.write(json.dumps({
                    "name": r["name"],
                    "image": str(image_dir / r["name"]),
                    "flags": fl,
                    "categories": {k: any(fl[x] for x in c["flags"]) for k, c in cats.items()},
                    "time_of_day": ctx["time_of_day"],
                    "context": ctx,
                }, ensure_ascii=False) + "\n")
        print(f"{out}: {len(seen)}")


if __name__ == "__main__":
    main()
