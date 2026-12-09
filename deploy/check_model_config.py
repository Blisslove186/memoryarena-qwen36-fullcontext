"""Check the installed vLLM model configuration without creating a GPU engine."""
import json
from pathlib import Path

from vllm.config import ModelConfig
from vllm.sampling_params import SamplingParams

expected = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}
model = ModelConfig(model="/model", tokenizer="/model", dtype="bfloat16",
                    max_model_len=131072, generation_config="auto")
snapshot = json.loads(Path("/model/generation_config.json").read_bytes())
settings = model.get_diff_sampling_param()
fallback = SamplingParams()
actual = {key: settings.get(key, getattr(fallback, key)) for key in expected}
if not (model.max_model_len == 131072 and actual == expected
        and all(snapshot.get(key) == value for key, value in expected.items())):
    raise RuntimeError(f"Unexpected model defaults or context window: {actual}, {model.max_model_len}")
print(json.dumps({"max_model_len": model.max_model_len, "effective_defaults": actual}))
