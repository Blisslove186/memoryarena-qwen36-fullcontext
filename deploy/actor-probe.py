"""Inspect real installed CLI option schemas without constructing a GPU engine on CPU."""
from dataclasses import fields
from importlib import metadata
from pathlib import Path
import json,torch,sys
from vllm.engine.arg_utils import EngineArgs
from vllm.entrypoints.openai.cli_args import FrontendArgs
from vllm.tool_parsers import ToolParserManager
from vllm.reasoning import ReasoningParserManager
required={'served_model_name','host','port','dtype','tensor_parallel_size','data_parallel_size','gpu_memory_utilization','max_model_len','reasoning_parser','language_model_only','enable_prefix_caching','enable_auto_tool_choice','tool_call_parser','generation_config'}
names={f.name for t in (EngineArgs,FrontendArgs) for f in fields(t)}
assert not required-names,sorted(required-names)
assert ToolParserManager.get_tool_parser('qwen3_coder')
assert ReasoningParserManager.get_reasoning_parser('qwen3')
assert metadata.version('vllm')=='0.20.0+cu129'
assert metadata.version('torch')=='2.11.0+cu129'
assert torch.version.cuda=='12.9' and sys.version_info[:2]==(3,12)
print(json.dumps({'vllm':metadata.version('vllm'),'torch':metadata.version('torch'),'cuda':torch.version.cuda,'cpu_verified_cli_fields':sorted(required),'tool_parser':'qwen3_coder','reasoning_parser':'qwen3','gpu_engine_started':False}))
