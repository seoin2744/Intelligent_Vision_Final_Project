"""vLLM smoke test: python smoke_test.py --model PATH --tp N --out result.json"""
import argparse, json, subprocess, time
from PIL import Image
from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams

PROMPT = "이 장면의 날씨, 조명, 윈드실드 상태, 공사구간 여부를 JSON으로 답해"
IMAGE = "/home/seoin/ICRA_workshop/datasets/bdd100K/images/100k/val/b1c66a42-6f7d68ca.jpg"


SCHEMA = {
    "type": "object",
    "properties": {
        "weather": {"type": "string", "enum": ["clear", "cloudy", "rainy", "snowy", "foggy", "unknown"]},
        "lighting": {"type": "string", "enum": ["day", "dawn_dusk", "night", "unknown"]},
        "windshield": {"type": "string", "enum": ["clean", "dirty", "wet", "unknown"]},
        "construction_zone": {"type": "boolean"},
    },
    "required": ["weather", "lighting", "windshield", "construction_zone"],
    "additionalProperties": False,
}


def lp_list(c):
    return [{"chosen_id": tid, "top": [{"id": k, "token": v.decoded_token, "logprob": v.logprob, "rank": v.rank}
                                       for k, v in d.items()]}
            for tid, d in zip(c.token_ids, c.logprobs)]


def gpu_mem():
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader"],
        capture_output=True, text=True)
    return (r.stdout + r.stderr).strip().splitlines()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--image", default=IMAGE)
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--gpu-mem-util", type=float, default=0.9)
    p.add_argument("--kv-cache-dtype", default="bfloat16", help="auto follows the checkpoint and re-enables FP8 KV on the 27B")
    p.add_argument("--guided", action="store_true", help="also test JSON schema output and raw logprobs")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    res = {"args": vars(a), "gpu_before": gpu_mem()}
    t = time.perf_counter()
    llm = LLM(model=a.model, tensor_parallel_size=a.tp, max_model_len=a.max_model_len,
              gpu_memory_utilization=a.gpu_mem_util, limit_mm_per_prompt={"image": 1},
              kv_cache_dtype=a.kv_cache_dtype, enable_trace_replay=a.guided)
    res["load_s"] = time.perf_counter() - t
    res["gpu_loaded"] = gpu_mem()

    msgs = [{"role": "user", "content": [
        {"type": "image_pil", "image_pil": Image.open(a.image).convert("RGB")},
        {"type": "text", "text": PROMPT}]}]
    t = time.perf_counter()
    out = llm.chat(msgs, SamplingParams(temperature=0, max_tokens=512, logprobs=5),
                   chat_template_kwargs={"enable_thinking": False})[0]
    res["gen_s"] = time.perf_counter() - t
    res["gpu_after_gen"] = gpu_mem()
    c = out.outputs[0]
    res.update(prompt_tokens=len(out.prompt_token_ids), output_tokens=len(c.token_ids),
               finish_reason=c.finish_reason, text=c.text)
    res["logprobs"] = lp_list(c)
    if a.guided:
        kw = dict(chat_template_kwargs={"enable_thinking": False})
        g = llm.chat(msgs, SamplingParams(temperature=0, max_tokens=256, logprobs=5,
                     structured_outputs=StructuredOutputsParams(json=SCHEMA)), **kw)[0].outputs[0]
        # Replay the same tokens without the grammar: logprobs of the unconstrained distribution.
        r = llm.chat(msgs, SamplingParams(temperature=0, max_tokens=len(g.token_ids), logprobs=5,
                     trace_decode_token_ids=list(g.token_ids)), **kw)[0].outputs[0]
        res["guided"] = {"text": g.text, "finish_reason": g.finish_reason, "logprobs": lp_list(g)}
        res["replay"] = {"text": r.text, "same_tokens": list(r.token_ids) == list(g.token_ids),
                         "logprobs": lp_list(r)}
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in res.items() if k not in ("logprobs", "guided", "replay")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
