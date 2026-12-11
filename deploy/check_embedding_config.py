"""Check the fixed local embedding model and its TP1/TP2 layouts on CPU."""

import json
from pathlib import Path

from safetensors import safe_open
import torch
from transformers import AutoTokenizer
from vllm.config import ModelConfig


def main():
    root = Path("/study")
    model = root / "assets/mage-embedding"
    spec = json.loads((root / "deploy/assets/mage-embedding.json").read_bytes())
    if torch.cuda.is_available():
        raise RuntimeError("Run this preflight in the CPU preparation container")
    if not torch.distributed.is_nccl_available():
        raise RuntimeError("The installed PyTorch build lacks NCCL for tensor parallelism")
    if spec["revision"] != "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af":
        raise ValueError("Unexpected embedding snapshot")
    index = json.loads((model / "model.safetensors.index.json").read_bytes())["weight_map"]
    shards = set(index.values())
    if len(shards) != 4 or shards != {p.name for p in model.glob("*.safetensors")}:
        raise ValueError("Embedding shards differ from the pinned index")
    for shard in sorted(shards):
        with safe_open(str(model / shard), framework="pt", device="cpu") as reader:
            if set(reader.keys()) != {k for k, v in index.items() if v == shard}:
                raise ValueError(f"Unexpected tensors in {shard}")
    cfg = ModelConfig(model=str(model), tokenizer=str(model), max_model_len=40960)
    hf = cfg.hf_config
    modes = json.loads((model / "1_Pooling/config.json").read_bytes())
    modules = json.loads((model / "modules.json").read_bytes())
    if (cfg.runner_type != "pooling" or cfg.max_model_len != 40960 or cfg.dtype != torch.bfloat16
            or hf.hidden_size != 4096 or (hf.num_attention_heads, hf.num_key_value_heads) != (32, 8)
            or not modes["pooling_mode_lasttoken"] or not modules[-1]["type"].endswith(".Normalize")):
        raise ValueError("Unexpected vLLM embedding model or pooling configuration")
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
    if not tokenizer.encode("Instruct: Retrieve relevant passages\nQuery: local check"):
        raise ValueError("Embedding tokenizer returned no tokens")
    receipt = {
        "revision": spec["revision"], "runner": cfg.runner_type, "dtype": "bfloat16",
        "dimensions": hf.hidden_size,
        "max_model_len": cfg.max_model_len, "pooling": "last-token", "normalize": True,
        "shards": sorted(shards), "tensors": len(index), "nccl_available": True, "gpu_engine_started": False,
    }
    for tp, name in ((1, "embedding-config-tp1-probe.json"), (2, "embedding-config-probe.json")):
        layout = dict(receipt, tensor_parallel_size=tp, attention_heads_per_rank=hf.num_attention_heads // tp,
                      kv_heads_per_rank=hf.num_key_value_heads // tp)
        target = root / "logs" / name
        pending = target.with_suffix(".pending")
        pending.write_text(json.dumps(layout, indent=2) + "\n", encoding="utf8")
        pending.replace(target)


if __name__ == "__main__":
    main()
