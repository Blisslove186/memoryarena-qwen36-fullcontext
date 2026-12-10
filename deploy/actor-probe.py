"""Inspect real installed CLI option schemas without constructing a GPU engine on CPU."""
from dataclasses import fields
from importlib import metadata
import json,torch,sys
from vllm.engine.arg_utils import EngineArgs
from vllm.entrypoints.openai.cli_args import FrontendArgs
from vllm.reasoning import ReasoningParserManager
required={'served_model_name','host','port','dtype','tensor_parallel_size','data_parallel_size','gpu_memory_utilization','max_model_len','reasoning_parser','language_model_only','enable_prefix_caching','generation_config'}
names={f.name for t in (EngineArgs,FrontendArgs) for f in fields(t)}
assert not required-names,sorted(required-names)
assert ReasoningParserManager.get_reasoning_parser('qwen3')
assert metadata.version('vllm')=='0.20.0+cu129'
assert metadata.version('torch')=='2.11.0+cu129'
assert torch.version.cuda=='12.9' and sys.version_info[:2]==(3,12)
print(json.dumps({'vllm':metadata.version('vllm'),'torch':metadata.version('torch'),'cuda':torch.version.cuda,'cpu_verified_cli_fields':sorted(required),'reasoning_parser':'qwen3','gpu_engine_started':False}))
