import json, sys
r=json.load(open(sys.argv[1])); print(r["guided"]["text"]); print("same tokens:", r["replay"]["same_tokens"])
for g,q in zip(r["guided"]["logprobs"], r["replay"]["logprobs"]):
    f=lambda x:[(t["token"], round(t["logprob"],3)) for t in x["top"]]
    ch=lambda x:next(round(t["logprob"],4) for t in x["top"] if t["id"]==x["chosen_id"])
    print("chosen guided/replay", ch(g), ch(q), "\n   G", f(g), "\n   R", f(q))
