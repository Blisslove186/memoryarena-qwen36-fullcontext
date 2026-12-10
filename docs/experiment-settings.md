# MemoryArena Full Context 实验设置

本版采用 **Qwen3.6-27B + ReAct + 完整可见历史**，运行 MemoryArena 的五个评测子域。WebShop（Shopping）使用 MAGE 作者于 2026 年 12 月 8 日提供的 Full Context 参考实现。Travel、Search、Math 和 Physics 继续使用本项目已有实现。新版设定与论文表 3 可对照，但应分别标注样本、轮次和运行协议。[作者发布的 WebShop 参考实现](https://github.com/Komorebi660/MAGE/issues/1#issuecomment-7511917985) · [MAGE v2 实验设置与表 3](https://arxiv.org/html/2606.06090v2#S4)

## 1. 样本与执行流程

| 子域 | 全量任务链 | 冒烟 | 工程验证 | 正式任务链 | 正式子任务 | 每子任务步数上限 |
|---|---:|---:|---:|---:|---:|---:|
| WebShop | 150 | 1 | 2 | 60 | 360 | 60 |
| Travel | 270 | 1 | 2 | 108 | 739 | 40 |
| Search | 221 | 1 | 2 | 88 | 658 | 30 |
| Math | 40 | 1 | 2 | 16 | 132 | 30 |
| Physics | 20 | 1 | 2 | 8 | 36 | 30 |
| 合计 | **701** | **5** | **10** | **280** | **1,925** | |

冻结名单与 v1 相同。各域按数值排序官方任务 ID，使用 `20261207:<domain>` 派生种子，无放回抽样。40% 扩样保留早先抽中的 70 条正式链和 15 条工程链，再从剩余 ID 中补足各域配额。依次运行 5 条冒烟、10 条工程验证和 280 条正式链。冒烟 1 worker，后两阶段 8 workers，各域串行。任务失败时保留原任务 ID，工程阶段验收判分覆盖率及跨子任务的真实请求历史。[冻结名单](../protocol/manifest.json) · [抽样代码](../full_context/manifest.py)

正式设置为 **`@1`**。模型答错、未购买、到达步数上限及超出窗口均保留原结果。基础设施中断允许一次整阶段恢复，已完成链从磁盘复用，已提交但缺少评分的链用原提交补判，缺少整链提交则按同一 ID 重新执行。仍未解决的基础设施故障体现在覆盖率和未评分记录中。WebShop 的参考实现本身每个子任务执行一次，完整表 3 的 Full Context 专用 `@3` 外层重试协议仍待作者提供。[运行与恢复代码](../full_context/runner.py) · [作者说明的表 3 报告轮次](https://github.com/Komorebi660/MAGE/issues/1#issuecomment-7372820052)

## 2. 模型与运行环境

| 项目 | 设置 |
|---|---|
| Actor | `Qwen/Qwen3.6-27B`，固定 revision `6a9e13bd6fc8f0983b9b99948120bc37f49c13e9`，BF16 |
| 服务 | Python 3.12，vLLM `0.20.0+cu129`，双卡 `TP=2`，显存利用率上限 `0.94`，prefix caching，`qwen3` reasoning parser，`qwen3_coder` tool parser |
| Actor 采样 | 请求省略 `temperature`、`top_p`、`top_k` 和 `seed`。vLLM 使用 `generation-config=auto`，所选权重默认 `temperature=1.0`、`top_p=0.95`、`top_k=20`，启动时核对实际值 |
| Thinking | 每轮开启。服务返回的内部 reasoning 存在原始响应中，后续输入由该域可见历史构成。WebShop 的显式 `Think` 动作属于可见历史 |
| 上下文上限 | 总窗口 131,072 tokens。每轮最大生成量取 65,536 和窗口剩余空间的较小值，thinking 与动作共用该预算。用服务端渲染后的实际 token 校验长度 |
| 窗口耗尽 | 保留已完成子任务的结果，当前与剩余子任务计零并结束该链。历史不做截断、摘要或检索压缩 |
| 本地 Qwen judge | Search、Math 和 Physics 使用同版本权重，`temperature=0`、`top_p=1`、`seed=2026`。WebShop 使用环境规则评分 |
| 容器 | NVIDIA PyTorch `25.04-py3` 固定镜像摘要。WebShop 的 MAGE 应用使用独立 Python 3.8.13、Java 11 和 Pyserini 0.17.0 环境，启用上游的属性页和日志选项 |

资源固定在 MemoryArena 任务数据 `da1a37c8b19280e18627ca01cf368195a5e1d92e`、MemoryArena 源码 `6cd9de14b71915e39ac742a20dc33785e14b6aab`、MAGE 源码 `868e36bd3bdb378250f2f7457af5960193c9598c` 和 WebShop 商品源 `ce990fff5aee388db2706f07820c578ab68e0453`。购物服务按固定 MAGE WebShop 的转换和索引配方从商品文件构建 Pyserini 索引。运行从本地索引和本地模型读取，无需额外的付费评分或 embedding API。[任务数据](https://huggingface.co/datasets/ZexueHe/memoryarena/tree/da1a37c8b19280e18627ca01cf368195a5e1d92e) · [MAGE 固定源码](https://github.com/Komorebi660/MAGE/tree/868e36bd3bdb378250f2f7457af5960193c9598c) · [WebShop 固定商品源](https://huggingface.co/datasets/YWZBrandon/webshop-data/tree/ce990fff5aee388db2706f07820c578ab68e0453)

## 3. WebShop 的参考实现

1. **提示与示例。** 准备时从作者的 GitHub 评论获取 Python 代码块，固定 SHA-256 `15fe22a3991908182fb1b3cd7937fcf39448cbaa24a5422c567fc6ee140d610a`。运行调用该片段中的 evaluator 和 `FullContextShoppingAgent`，并复用固定版本的 `BaseAgent`、动作解析器、提示渲染和 WebShop 环境。每个子题使用作者的固定角色提示、该条任务的全局购物规则，以及同一条 19 步鼠标购物示例。[评论源码](https://github.com/Komorebi660/MAGE/issues/1#issuecomment-7511917985)
2. **交互与历史。** 一条 bundle 内为每个商品子任务重置独立网页会话并新建 agent。动作包括 `search`、`click`、`Think`、`Finish`。每次调用送两条消息，分别是固定 system 和重建的完整 user prompt。后者包含角色、规则、例子、先前子任务的商品目标及已格式化动作观察、当前目标和当前动作观察。浏览、翻页、购买及显式 `Think` 经过同一动作循环。`Buy Now` 返回购物完成的观察，`Finish` 结束 agent 循环，最多执行 60 个动作。[BaseAgent](https://github.com/Komorebi660/MAGE/blob/868e36bd3bdb378250f2f7457af5960193c9598c/agentcore/agents/BaseAgent.py) · [WebShop 动作](https://github.com/Komorebi660/MAGE/blob/868e36bd3bdb378250f2f7457af5960193c9598c/benchmark/webshop/webshop_actions.py)
3. **购买评分。** 读取参考 evaluator 的会话 `reward`，`reward >= 1` 记通过。固定版网站对完成购买的商品 ASIN 与目标 ASIN 作精确比较。仅浏览正确商品不能得分。原始 reward、目标及实际 ASIN 作为评分与诊断材料保存。标准购买动作向模型返回购物完成文本，后续动作继续沿用原环境的页面反馈。整链全部子任务通过才计 SR，PS 用通过子任务总数除以应评子任务总数。token 指标累加各轮 prompt 与 completion，再按任务链平均。[环境评分](https://github.com/Komorebi660/MAGE/blob/868e36bd3bdb378250f2f7457af5960193c9598c/benchmark/webshop/WebShopEnv/web_agent_site/engine/goal.py#L344-L350) · [MAGE 评分汇总](https://github.com/Komorebi660/MAGE/blob/868e36bd3bdb378250f2f7457af5960193c9598c/benchmark/evaluate.py#L48-L71)

## 4. 其他四个子域

| 子域 | 环境、历史与评分 |
|---|---|
| Travel | MemoryArena 原生旅客顺序与工具协议。按旅客取整组提交中最后一次具名计划，使用官方约束评分。超窗旅客保留空计划占位。整链成功要求全部旅客通过，并报告 sPS |
| Search | 本地 SQLite FTS5 BM25 top 10，文档读取片段最多 512 个 tokenizer tokens。Qwen 语义评分为主。同批 `@1` 提交使用 MAGE 的归一化 `mage-match` 复评，保存分歧清单。最终子任务决定链准确率，`#Search` 包含最终子任务发出的无效参数调用 |
| Math、Physics | 按冻结依赖顺序传递背景和可见动作，使用固定 MAGE 分域 judge 提示。最终子任务决定链 SR，PS 按链平均，缺少 verdict 记未评分 |

各域保留真实模型请求、响应和环境观察。Search 的 BM25 面向任务文档库，链内历史直接传入 actor。Search 与 Math、Physics 的评分在提交后执行，离线裁判输出不进入 actor 历史。[Search 同轨迹比较](../full_context/search_comparison.py) · [分域指标计算](../full_context/scoring.py)

## 5. 与 v1 的差别

| 项目 | v1 原生 MemoryArena WebShop | v2 MAGE 参考 WebShop |
|---|---|---|
| 环境与页面 | MemoryArena WebshopPlus 独立子题 API，使用原生页面观察和购买回执 | 固定 MAGE 的 WebShop 客户端、Flask 页面环境与 Pyserini 索引，使用 MAGE 观察和会话 reward |
| 提示与历史 | MemoryArena 自带的 ReAct 提示和多角色对话，逐轮追加消息 | 作者购物提示和 19 步 few-shot，用 MAGE BaseAgent 每轮重建一条 user prompt，完整纳入前序子任务轨迹 |
| 动作与结束 | MemoryArena 的原生解析，购买完成即结束子任务 | MAGE 的四种动作。`Think` 与 `Finish` 计步，`Finish` 或步数耗尽结束循环 |
| 评分 | 官方 MemoryArena 属性、偏好与兼容性离线评分，PS 按子题位置聚合 | MAGE WebShop 结账 reward，PS 按子任务微平均。即使两个版本在六步等长样本上聚合权重相同，评分对象仍有差异 |
| 产物与追溯 | `runs/primary`，完整代码和配置见 `v1-memoryarena-native` | `runs/mage-webshop-full-context-v2`，保留版本协议、参考源码哈希和新轨迹 |

同一任务 ID 可以比较两版。新版的提示、页面观察及终止条件会改变生成的动作，因此新版结果需要重新执行 WebShop，单独对 v1 轨迹复评无法得到新版策略的结果。[v1 源码与设置](https://github.com/Blisslove186/memoryarena-qwen36-fullcontext/tree/v1-memoryarena-native)

## 6. 与作者参考工作仍有的差别和不确定性

| 项目 | 当前证据与处理 |
|---|---|
| 样本规模 | 本版正式 WebShop 为 60 条链、360 个子任务，表 3 的任务总体为 150 条链、900 个子任务。其 Full Context 外部参照为 SR 33.33%、PS 75.78%、平均 1,528K tokens/链 |
| `@1` 与 `@3` | 本版采用新片段可执行的单次循环。作者称表 3 WebShop 按 `@3` 报告，但未给出 Full Context 专用外层重试、选择或回填规则。公开 MAGE 方法的基于标答回溯不移入 Full Context |
| 历史实际请求 | 共享后端默认 thinking 开启、可省略采样项，本版按此设置。历史评测请求、模型快照 revision、实际采样覆盖、随机种子与并发记录未提供。论文披露 A100、Python 3.12、vLLM 0.20.0，公开服务脚本示例为 TP4。本版默认 TP2，硬件以运行记录为准 |
| 预算和故障恢复 | 新片段未定义窗口超限及整阶段故障恢复。本版保留窗口预检、输出预算缩减、窗口耗尽处理及一次基础设施恢复，并保存 token ID 和原始轨迹。共享后端示例中的请求级重试策略与本项目的传输实现有差异 |
| 商品索引与依赖 | 商品文件固定，使用公开代码重建索引。作者论文运行时的索引快照、完整依赖锁及部署环境未公开，检索次序和结果复现度须经实际运行检验 |
| 覆盖范围 | 今次发布的 Full Context 片段只有 WebShop。其他四域仍使用本项目的重建协议，尤其 Search 的本地 BM25 与本地双评分不能当成 MAGE 表 3 的同协议结果 |

[MAGE v2 §4、表 3 与附录 B](https://arxiv.org/html/2606.06090v2#S4) · [公开启动脚本](https://github.com/Komorebi660/MAGE/blob/868e36bd3bdb378250f2f7457af5960193c9598c/agentcore/llm/serve_llm.sh) · [共享 LLM 后端](https://github.com/Komorebi660/MAGE/blob/868e36bd3bdb378250f2f7457af5960193c9598c/agentcore/llm/LLMBackend.py)
