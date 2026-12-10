# MemoryArena Full Context with Qwen3.6-27B

ReAct evaluation on a frozen 40% sample of MemoryArena, with the MAGE authors' Full Context reference implementation for WebShop.

本仓库公开验证实验的运行器、环境适配器、评分器、依赖配置、测试和冻结名单。当前 `main` 采用 MAGE 作者 2026 年 12 月 8 日发布的 WebShop 参考实现。上一版的原生 MemoryArena WebShop 配置可从 `v1-memoryarena-native` 标签完整检出。[实验设置、版本差异与复现边界](docs/experiment-settings.md) · [作者发布的参考实现](https://github.com/Komorebi660/MAGE/issues/1#issuecomment-7511917985) · [v1 完整快照](https://github.com/Blisslove186/memoryarena-qwen36-fullcontext/tree/v1-memoryarena-native)

## 固定抽样

| 子域 | 全量链 | 冒烟链 | 验证链 | 正式链 | 正式子任务 | 单子任务最多 actor 步数 |
|---|---:|---:|---:|---:|---:|---:|
| Shopping | 150 | 1 | 2 | 60 | 360 | 60 |
| Travel | 270 | 1 | 2 | 108 | 739 | 40 |
| Search | 221 | 1 | 2 | 88 | 658 | 30 |
| Math | 40 | 1 | 2 | 16 | 132 | 30 |
| Physics | 20 | 1 | 2 | 8 | 36 | 30 |
| **合计** | **701** | **5** | **10** | **280** | **1,925** | |

各域以 `20261207:<domain>` 为种子，按数值排序的官方任务 ID 抽样。40% 扩样保留初版 70 条正式链和 15 条工程链，从各域剩余链中均匀、无放回地补足四舍五入后的配额。分域顺序为 Shopping、Travel、Search、Math、Physics。正式样本每条运行一次（`@1`）。冒烟使用 1 个 worker，工程验证和正式评测均使用 8 个。两个工程阶段均需通过评分覆盖率和跨子任务历史回填检查。 [冻结名单](protocol/manifest.json) · [名单生成器](full_context/manifest.py)

## 模型、上下文与评分

| 项目 | 固定设置 |
|---|---|
| Actor | Qwen3.6-27B，revision `6a9e13bd6fc8f0983b9b99948120bc37f49c13e9`，BF16 |
| 推理 | Python 3.12、vLLM `0.20.0+cu129`、TP=2、显存利用率上限 `0.94`、prefix caching |
| 窗口 | 131,072 tokens 总窗口。每轮最多生成 65,536 tokens，实际取这个上限和剩余窗口中的较小值 |
| Actor 采样 | 请求沿用固定权重的默认生成设置，temperature `1.0`、top_p `0.95`、top_k `20`。启动时从 vLLM 加载结果中核对 |
| Thinking 与工具 | 每轮开启 thinking，后续请求回填可见动作与观察。使用 `qwen3` reasoning parser 和 `qwen3_coder` tool parser。WebShop 由 MAGE 解析文本动作 |
| 本地 Qwen judge | 同一份固定权重，temperature `0`、top_p `1`、seed `2026` |

同一链的可见指令、已提交答案、动作和环境反馈跨子任务保留，换链时清空。运行器保存并比对服务端生成前的实际 token IDs。总窗口耗尽时保留已完成结果，当前和剩余子任务计零。模型答错和达到步数上限均保留原结果。基础设施中断保留失败尝试，已保存的原始提交可直接重评。[请求实现](full_context/actor_client.py) · [运行入口](full_context/runner.py)

- **Shopping** 使用作者片段、固定 MAGE `BaseAgent`、19 步购物示例和 MAGE WebShop 服务。每轮构造一条包含前序子任务轨迹与当前动作观察的 user prompt。使用真实结账 reward 判分，PS 按子任务微平均。[Shopping 适配器](full_context/adapters/shopping_reference.py)
- **Travel** 使用官方约束评分，按旅客取整组提交中最后一次出现的具名行程。超窗旅客保留空计划记录。
- **Search** 使用本地 SQLite FTS5 BM25，返回前 10 篇文档，片段上限为 512 个 tokenizer tokens。最终题以原 BrowseComp 标答交给本地 Qwen 按对应提示评分，中间题用任务包标答。`mage-match` 对同一批提交以任务包短标答复评。`#Search` 统计最终子任务发出的调用，包含参数无效的调用。
- **Math、Physics** 使用 MAGE 的分域判分提示。缺少有效 verdict 时，记录未评分状态和覆盖率。

Shopping 和 Travel 以整链所有子任务通过判定 SR。其他三个域以最终子任务判定 SR。Search 对照报告同时记录按链平均和按子任务平均的 PS。 [评分与聚合](full_context/scoring.py) · [双评分对照](full_context/search_comparison.py)

## 依赖与启动

需要 Linux x86-64、Docker 与 NVIDIA Container Toolkit，以及两张通过主机可用性检查的 GPU。容器基于 NVIDIA PyTorch `25.04-py3` 的固定镜像摘要。Actor 和 worker 使用 Python 3.12，MAGE WebShop 服务采用 Python 3.8.13、Java 11 与 Pyserini 0.17.0。`deploy/versions/` 保存 v1 实测版本快照，v2 准备流程另记录实际安装版本。[NVIDIA 容器](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/pytorch) · [v1 版本快照](deploy/versions)

下载固定 Qwen 权重并为 v2 指定独立空目录。准备步骤下载公开的上游资源，核对作者代码块的 SHA-256，构建 Search BM25 和 MAGE WebShop 索引，校验冻结名单，并执行 CPU 检查。正式启动的卡号按实际获准使用的 GPU 选择。若服务器提供统一的协作式 GPU 锁目录，可设置 `GPU_LOCK_DIR`。

```bash
export STUDY_ROOT="$PWD/.study-v2"
export MODEL_DIR="/absolute/path/to/Qwen3.6-27B-6a9e13b"
hf download Qwen/Qwen3.6-27B --revision 6a9e13bd6fc8f0983b9b99948120bc37f49c13e9 --local-dir "$MODEL_DIR"
bash deploy/prepare.sh
python3 deploy/launch.py 0,3
```

## 结果文件

结果写入 `$STUDY_ROOT/runs/mage-webshop-full-context-v2/`。冒烟、工程验证和正式结果分别在 `smoke/`、`validation/`、`formal/`。每条链保存 `submissions.json`、`result.json`，尝试目录保留完整的 `trace.jsonl.gz` 和用于行为分析的 `step-evidence.jsonl.gz`。正式 Search 额外保存以下文件。

| 文件 | 内容 |
|---|---|
| `formal/result-metrics.json` | 分域指标及 Search 的 Qwen 主分数 |
| `formal/search-mage-match-metrics.json` | 同一批 Search 提交的 MAGE 匹配分数 |
| `formal/search-comparison.json` | 原始提交、两种分数、标答来源、覆盖率和轨迹定位 |
| `formal/search-disagreements.tsv` | 两种判定不同的题和人工核查字段 |

## 上游来源

任务数据固定在 `ZexueHe/memoryarena@da1a37c`。MemoryArena 环境固定在 `6cd9de1`，MAGE 评分参考固定在 `868e36b`。第三方仓库和资源由准备脚本按其对应版本获取。公开仓库中的数据清单记录下载位置和校验值。 [任务数据](https://huggingface.co/datasets/ZexueHe/memoryarena/tree/da1a37c8b19280e18627ca01cf368195a5e1d92e) · [MemoryArena 源码](https://github.com/ZexueHe/MemoryArena/tree/6cd9de14b71915e39ac742a20dc33785e14b6aab) · [MAGE 源码](https://github.com/Komorebi660/MAGE/tree/868e36bd3bdb378250f2f7457af5960193c9598c) · [BrowseComp-Plus](https://github.com/texttron/BrowseComp-Plus)
