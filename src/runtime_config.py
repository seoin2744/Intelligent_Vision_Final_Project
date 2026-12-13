"""configs/runtime.yaml 로더. import하면 env 값이 적용되므로 vllm보다 먼저 import할 것.

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    import runtime_config as rc
    from vllm import LLM, SamplingParams

    llm = LLM(**rc.llm_kwargs("teacher_labeling"))
    sp = SamplingParams(**rc.sampling_kwargs("teacher_labeling"))
    llm.chat(msgs, sp, chat_template_kwargs=rc.CHAT_TEMPLATE_KWARGS)
"""
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "configs" / "runtime.yaml").read_text(encoding="utf-8"))
CHAT_TEMPLATE_KWARGS = CONFIG["chat_template_kwargs"]

os.environ.update({k: str(v) for k, v in CONFIG["env"].items()})


def llm_kwargs(task, model_path=None):
    """LLM(...) 인자: 모델 설정 + logprobs_mode. model_path는 학습된 체크포인트 평가용."""
    t = CONFIG["tasks"][task]
    kw = {**CONFIG["llm_common"], **CONFIG["models"][t["model"]]}
    kw["model"] = str(ROOT / (model_path or kw["path"]))
    del kw["path"]
    if "logprobs_mode" in t:
        kw["logprobs_mode"] = t["logprobs_mode"]
    return kw


def sampling_kwargs(task, schema=None):
    """SamplingParams(...) 인자. 스키마 강제 여부가 설정과 다르면 ValueError."""
    t = CONFIG["tasks"][task]
    forced = t["structured_outputs"] == "json_schema"
    if forced != (schema is not None):
        raise ValueError(f"{task}: 스키마가 {'필요함' if forced else '허용되지 않음'} (configs/runtime.yaml)")
    kw = {k: t[k] for k in ("temperature", "logprobs", "max_tokens") if k in t}
    if forced:
        from vllm.sampling_params import StructuredOutputsParams
        kw["structured_outputs"] = StructuredOutputsParams(json=schema)
    return kw
