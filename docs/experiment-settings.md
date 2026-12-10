# MemoryArena Full Context 实验设置与论文差异

本实验用 **Qwen3.6-27B、文本 ReAct 和链内完整可见历史**评测五个子域。主结果采用 MAGE 的分域判定和汇总程序。本实验保留每域约 10% 的固定样本，每条正式链运行一次（@1），同机四卡分别运行 27B actor／裁判（两卡 TP=2）和 8B embedding（两卡 TP=2）。表 3 是外部参照；下表中的论文数字是已发表结果，本页没有新增跑分。[MAGE 论文 §4.1 与表 3](https://arxiv.org/html/2606.06090v2#S4.T3) · [冻结名单](../protocol/manifest.json)

作者确认表 3、表 4 的代码版本为 `868e36b`，并说明各基线共用 BaseAgent、任务角色、全局约束与 ReAct 示例。作者公开的 **WebShop Full Context** 代码给出了逐题交互和完整历史传递的直接依据。Travel、Search、Math、Physics 的独立 Full Context 入口、历史请求与逐链原始记录仍未公开。这四域以同一 BaseAgent 和作者发布的分域工具、示例及评分器重建。[作者对提交版本的说明](https://github.com/Komorebi660/MAGE/issues/1#issuecomment-7252567183) · [作者的 WebShop Full Context 实现](https://github.com/Komorebi660/MAGE/issues/1#issuecomment-7511917985)

## 任务、预算和参照值

| 域 | 全量链 | 正式链 | 正式子题 | 每子题动作上限 | 论文报告轮次 | 表 3 Full Context 的 SR / PS |
|---|---:|---:|---:|---:|---:|---:|
| Bundled Web Shopping | 150 | 15 | 90 | 60 | @3 | 33.33% / 75.78% |
| Group Travel Planning | 270 | 27 | 180 | 40 | @1 | 5.19% / 40.70% |
| Progressive Web Search | 221 | 22 | 164 | 30 | @1 | 48.42% / 28.03% |
| Formal Reasoning — Math | 40 | 4 | 36 | 30 | @3 | 40.00% / 41.24% |
| Formal Reasoning — Physics | 20 | 2 | 8 | 30 | @2 | 65.00% / 69.77% |
| **合计** | **701** | **70** | **478** | | | |

在每域将原始链 ID 按数字升序排列，以 Python `Random("20261207:<domain>")` 等概率无放回抽取 `round(域内链数 × 0.10)` 条。随后从剩余链抽 1 条冒烟、2 条工程验证，合计另有 5 链 32 子题和 10 链 58 子题。正式链保留全部子题和原始顺序。冒烟 1 worker，验证和正式 8 workers，各域顺序执行；这些是独立链的并发数。公开 `run.sh` 使用各域全量、8 workers。Math 每条正式链对应 25 个 SR 百分点，Physics 每条对应 50 个百分点，解读差异时应同时给出成功条数。[抽样程序](../full_context/manifest.py) · [公开预算与并发设置](https://github.com/Komorebi660/MAGE/blob/868e36b/benchmark/run.sh#L29-L70) · [作者对报告轮次的说明](https://github.com/Komorebi660/MAGE/issues/1#issuecomment-7372820052)

## 模型服务和真实请求

| 项目 | 本实验 | 对齐依据和边界 |
|---|---|---|
| Actor | `Qwen/Qwen3.6-27B`，BF16，权重固定为 `6a9e13bd6fc8f0983b9b99948120bc37f49c13e9`，无适配器 | 论文确认模型名；历史权重、tokenizer、chat template 与生成配置的精确快照未披露 |
| Actor 服务 | Python 3.12、vLLM 0.20.0（本地构建标识 `+cu129`）、TP=2、DP=1、总窗口 131,072、显存利用率 0.94、`qwen3` reasoning parser、prefix caching、language-model-only | 论文使用 A100、Python 3.12、vLLM 0.20.0；公开服务脚本示例 TP=4。本次 actor 使用两张 NVIDIA GeForce RTX 4090，实际分配以启动回执为准 |
| Actor 采样 | 不发 `temperature`、`top_p`、`top_k`、请求级 seed。服务使用 `generation-config=auto`，启动时校验固定权重的默认 1.0 / 0.95 / 20 | 与公开后端省略未指定字段一致。解码有随机性，历史每个请求的生效采样值未单独核实 |
| 输入与输出 | system 消息为 `You are a helpful assistant.`，user 消息为 BaseAgent 渲染的完整文本。工具通过文本动作执行。每次请求固定 `max_completion_tokens=65536`，含本轮模型思考和可见输出 | 复用共享后端的请求上限。模板输入超过 65,536 tokens 时，请求的输入和输出预算之和可能超过 131,072；保留服务器返回，不删旧记录、不自行缩小预算 |
| Thinking | 五域每次动作请求均开启 `enable_thinking=true`。包括 Search 在内，开启时遵循上游客户端逻辑，省略 `stop` 字段。下一轮只回填可见动作（含显式 `Think`、`Finish`）及环境观察；内部 reasoning 单独存档，不参与后续提示 | Search 每轮开启是本实验的选择。公开的 `SearchMAGEAgent` 为方法组动作显式设为 `False`，表 3 的 Search Full Context 开关未披露。客户端优先读取服务分离的 reasoning，必要时沿用上游内联思考块处理 |
| 推理裁判 | Math、Physics 离线裁判使用相同模型和该域 rubric，thinking 开启，`temperature=0`、`top_p=1`、`seed=2026` | 作者确认两个推理域执行和判分使用同一模型，公开 `evaluate_reasoning` 给出裁判采样字段。裁判输出独立于 actor 历史 |

模型服务脚本、请求参数和固定权重的生成配置可分别逐项核验。[论文实验配置](https://arxiv.org/html/2606.06090v2#S4.SS1) · [公开服务脚本](https://github.com/Komorebi660/MAGE/blob/868e36b/agentcore/llm/serve_llm.sh) · [公开请求后端](https://github.com/Komorebi660/MAGE/blob/868e36b/agentcore/llm/LLMBackend.py#L98-L159) · [Search 方法组的动作开关](https://github.com/Komorebi660/MAGE/blob/868e36b/benchmark/websearch/search_mage_agent.py#L289) · [权重默认参数](https://huggingface.co/Qwen/Qwen3.6-27B/blob/6a9e13bd6fc8f0983b9b99948120bc37f49c13e9/generation_config.json) · [本地客户端](../full_context/actor_client.py)

### @1、窗口与故障

@1 指每个正式任务保留一次模型作答。无法解析的动作、未知动作、无效参数和没有给出可用动作的响应，都属于当次模型行为。保存原始输出、解析状态与观察，占用一个动作步数；模型能在剩余步数内自行纠正。用尽步数按各域既有规则提交和计分。收到正常响应的 `finish_reason=length` 也留在该次记录。论文报告的 @2、@3 属于另外的尝试预算。[作者轮次说明](https://github.com/Komorebi660/MAGE/issues/1#issuecomment-7372820052)

自动重试须有可核实的临时故障证据，例如连接被拒绝或重置、传输超时、HTTP 408、429、502、503、504。模型请求沿用上游每次最多三次、间隔 30 秒的传输重试。重试用尽后，如仍是已确认的临时故障且整链提交尚未保存，调度器会将同一任务 ID 重新排队，保留每次轨迹。已有整链 `submissions.json` 时只对原提交评分。Math／Physics 的裁判对已确认的服务不可用仍可触发上游字符串回退，并逐题注明来源。超窗 HTTP 400、原因未明的 HTTP 500、配置错误、缺少原因的中断和未解释的评分缺失均保留为待核查，`attempt-status.json` 记录状态；单个题被标记后同阶段其他题仍可继续，覆盖不齐则暂停进入下一阶段。这收紧了上游 runner 对链级异常的重排范围。[故障分类](../full_context/failures.py) · [本地调度](../full_context/runner.py) · [上游异常恢复](https://github.com/Komorebi660/MAGE/blob/868e36b/benchmark/evaluate.py#L300-L350)

## 五域交互与判分

**WebShop。** 实际调用作者贴出的 Full Context 评测循环。每条购物链共用环境，每个产品目标使用独立会话和一个新 BaseAgent。提示包含当前商品、全局规则、探索多个候选和翻页比较的购物示例；静态示例共 19 对动作与观察。可见动作为 `Think`、`search`、`click`、`Finish`。此前产品目标和实际动作链按顺序回填。购买和 Finish 是两个事件。下单成功与否按环境会话 reward 判定，购买商品与目标 ASIN 匹配得 1。仅浏览正确 ASIN 不会产生购买分。引入本地服务端口、每链状态隔离和日志钩子，按固定商品库和 MAGE 全库索引配方构建索引；作者未公布生产索引的逐文件哈希。[作者参考代码](https://github.com/Komorebi660/MAGE/issues/1#issuecomment-7511917985) · [购物评分](https://github.com/Komorebi660/MAGE/blob/868e36b/benchmark/webshop/WebShopEnv/web_agent_site/engine/goal.py#L344-L350) · [本地适配](../full_context/adapters/shopping_reference.py)

**WebShop 购买判定的实际暴露。** 按作者实现原样展示终态页。离线从购物会话的实际购买和后续点击追溯到环境返回的 `Result: [Success]` 或 `Result: [False]`，再核对随后 actor 请求中可见的动作与观察，以及该请求的已验证响应。普通购买回执 `shopping is finished.` 只表示购买操作结束。报告分别统计原子题与后续子题的暴露，同一来源可同时计入这两类；区分只有环境生成、请求未验证、实际已送达模型。模型复述、静态示例和仅供离线评分的 reward 均不构成来源。阶段汇总使用已保存且轨迹可核验的 actor 尝试，列出覆盖量；其他执行尝试另列。逐链报告可追到来源步骤、目标请求与原始轨迹行号。这项观察不改变作者的页面、提示或 SR／PS。[离线核验实现](../full_context/webshop_exposure.py)

**Travel。** 用原始任务 ID 按公开映射匹配 `train.csv`，每位旅客绑定独立会话，当前任务显式给出基础旅客的需求和固定行程。此前旅客的需求、搜索、候选、选择及回执通过历史传回。工具为 `RestaurantSearch`、`AccommodationSearch`、`SelectRestaurant`、`SelectHotel`、`CurrentCost`，另有 `Think`、`Finish`。动作真实写入环境，口头声明不改变行程。保留旅行角色、比较规则、示例中可执行的步骤，去掉要求使用 Store、Backtrace 和压缩记忆的提示。每位旅客按 MAGE `score_travelers` 对实际状态判分，只检查相对基础行程发生变化的交通、早餐、午餐、晚餐和住宿槽，并作规范化精确比较。有实际选择的未完成计划可按上游保留；没有改动约束时依上游直接通过。历史 Full Context 的提示排版未公开。作者说明 Travel 公开前曾重构并修复错误，当前公开代码的得分可能高于论文。[公开旅行任务与动作](https://github.com/Komorebi660/MAGE/blob/868e36b/benchmark/travelplan/travelplan_mage_agent.py#L448-L487) · [实际评分](https://github.com/Komorebi660/MAGE/blob/868e36b/benchmark/travelplan/TravelPlanEnv/scoring.py#L77-L195) · [本地适配](../full_context/adapters/travel_mage.py)

**Search。** 从第一道子题开始给出最终主问题，后续子题按序出现。当前提示只随任务位置给出主问题、当前要解的题和固定作答要求。此前子题的题目、动作、工具观察、`Finish` 答案及随答案提交的文档 ID，只随完整可见历史回填。当前提示不另列已答子题、答案、引用，也不依据历史提交点名某个候选或指示模型专门核验它。公开角色和约束要求查找语料、阅读证据、通过 `Finish` 提交简答与文档 ID。使用公开的 `search`、`get_document`、`Think`、`Finish`，示例剔除 Store／Backtrace 动作及其观察。本实验对上游固定提示做了最小改写，删除角色中要求调用 `Store` 记笔记的一行，以及三个可见 `Think` 示例中相应的指示。失败后换查询词、阅读多份文档、依据证据作答等策略照常呈现。模型实际生成的可见动作和检索正文按原协议回填。记录早先实际提交的答案与文档；运行中不进行方法组的树回溯、对早期空答的末题回填或 Finish 后强制语义验证。检索使用 `BrowseCompPlusEnv` 的 hybrid 模式：Lucene BM25 和 Qwen3-Embedding-8B／CPU FAISS 各取 6 个候选，先列 BM25 结果再按文档 ID 去重，最多 12 个。摘要名义预算是 512 **字符**，读取正文超过 10,000 字符时截断；完整保留当时可见的返回。判分对每道题从任务包提取短答案，经上游 `extract_exact_answer`、`answer_matches` 处理别名、正规化、双向整词匹配。引用记录用于复查，分数取决于提交答案。中间子题的包内短标答可能与问题字面要求不一致，因此 PS 的含义是与该评分规则一致。资料未披露 Full Context 独立提示、每轮检索结果或文档索引快照。[任务构造和角色](https://github.com/Komorebi660/MAGE/blob/868e36b/benchmark/websearch/search_mage_agent.py#L262-L392) · [检索与匹配](https://github.com/Komorebi660/MAGE/blob/868e36b/benchmark/websearch/search_env.py) · [本地适配](../full_context/adapters/search_mage.py)

**Math 和 Physics。** 分别使用数学、物理的角色、约束及示例，保留 `Think`、`SymbolicReasoning`、`CodeExecutor`、`Finish`，移除树管理步骤。提示要求先推导再给简洁最终答案，Physics 还要求在适当时检查单位或极限。actor 从当前子题的 `backgrounds[i]` 读取背景，并按上游实现清理 LaTeX 导言。该步有背景就随题呈现，清理后为空则省略背景块。早先展示的背景与原题、可见动作、观察及提交一起按原顺序回填。若数据集在两个步骤明示相同背景，两次都保留。离线裁判仍接收截至被评分子题的累计去重背景。普通 BaseAgent 接受 Finish，未加入方法组的推理步强制门、用金标判断的中间验证或重做。符号动作使用固定版本的 MAGE 实现；Python 在单独的限资源、无网络 CPU 容器中执行，只把工具结果交还模型。隔离属于本地执行条件，长时、超内存或依赖宿主环境的代码可能得到不同反馈。两域分别直接调用 `MathEnvironment.judge_answer` 和 `PhysEnvironment.judge_answer`，走上游提示、判词解析、缓存和异常回退。已尝试但提交空串的题仍送裁判；基础设施导致缺失的提交保留未评分。服务故障触发的字符串匹配在逐题记录单独标记。论文未公开 Full Context 各轮是否有额外检查。[数学提示与动作](https://github.com/Komorebi660/MAGE/blob/868e36b/benchmark/math/math_mage_agent.py) · [物理提示](https://github.com/Komorebi660/MAGE/blob/868e36b/benchmark/phys/phys_mage_agent.py) · [公开裁判调用](https://github.com/Komorebi660/MAGE/blob/868e36b/benchmark/evaluate.py#L150-L199) · [本地适配](../full_context/adapters/reasoning_mage.py)

## 指标、可比性和产物

整链 SR 采用上游定义：Shopping 和 Travel 要求所有子题成功，Search、Math 和 Physics 取末题。PS 将各域所有子题的判定放在一起，按通过数除以子题总数计算。正式出口直接调用上游 `finish_task`，按其结果格式保存每链的逐题 0/1、整链判定与参考／提交答案对，并调用固定版本 `benchmark/parse_results.py` 汇总。各域使用单一主评分口径；Window 或网络错误造成的缺失独立报告覆盖情况。旧原生交互版的属性分、六槽计划分以及自定义严格判词，属于旧协议结果。[上游任务级判定](https://github.com/Komorebi660/MAGE/blob/868e36b/benchmark/evaluate.py#L39-L72) · [上游汇总](https://github.com/Komorebi660/MAGE/blob/868e36b/benchmark/parse_results.py#L46-L105)

每链 token 消耗累计该链各轮真实 actor 输入与输出，包含每次重新送入模型的历史和服务计入生成的 reasoning。一次请求占用的窗口、累计消耗和离线裁判用量是三个不同量。论文表 3 的 Shopping、Travel、Search Full Context 分别报告每链 1,528K、3,211K、6,045K tokens，Math/Physics 合列为 1,782K。作者明确解释的是 MAGE 方法行的 1,195K 为两个域各自每链均值之和；把 1,782K 解释为同列同口径是基于表结构的推断；Full Context 两域的原始分项未发布。不同报告轮次时，上游统计器会累计对应尝试的 token。[表 3 与指标定义](https://arxiv.org/html/2606.06090v2#S4.T3) · [作者的 token 说明](https://github.com/Komorebi660/MAGE/issues/1#issuecomment-7372820052)

正式结果在 `$STUDY_ROOT/runs/mage-full-context-reference-v5-embedtp2/formal/<domain>/mage-metrics/results.csv`（按上游 TSV 格式）和同目录 `task_<id>_token_usage.json`。阶段目录下的 `result-metrics.json`、`result-summary.json` 分别供查看指标明细与汇总。每个域另保留任务 ID、原始模型请求／响应、当轮渲染提示、token 用量、动作与工具观察、逐题提交、终止事件及离线评分。完整历史采用作者示例中的**解析后动作与环境观察**；原始模型输出另存。静态 few-shot、任务给定背景、模型自己在本条链看过的工具结果应分开辨认。分析“已看到却违反”的决策时，请从真实输入定位相关观察，并与当步候选、实际选择或引用对照；仅看到目标编号、整链失败或分数为零，均不能独立证明记忆利用失败。[历史渲染](../full_context/adapters/mage_react.py) · [轨迹与输入验证](../full_context/verification.py)

`mage-full-context-reference-v5` 使用独立的结果目录。阶段级购物暴露报告位于 `<stage>/shopping/webshop-exposure.json`，逐链明细位于 `<stage>/shopping/<id>/webshop-exposure.json`。新旧数据可根据协议回执区分。[v4 完整代码](https://github.com/Blisslove186/memoryarena-qwen36-fullcontext/tree/bc097f4af62471d8d65f3df8260c6e9dbc2a6af1)

`mage-full-context-reference-v4` 相对 `v3` 调整了 Math／Physics 的 actor 背景呈现和 Search 的固定提示。两版使用同一份冻结名单和评分规则，各自的结果写入相应版本目录。[v3 完整代码](https://github.com/Blisslove186/memoryarena-qwen36-fullcontext/tree/9321ebd45c2301ea82e6585a50bedc9745792b44)

`mage-full-context-reference-v3` 使用独立结果目录。相对于 `v2`，仅 Search 动作请求从关闭 thinking、发送 `"\nObservation: "` 停止序列，改为开启 thinking、依上游逻辑省略 `stop`。同一题的历史内容仍取实际可见动作、观察和提交，隐藏推理留在原轮日志。`v2` 的代码固定于 `5a95be10bd8cb2401bd0ec5dad47af0cfe583db3`，结果保存在 `$STUDY_ROOT/runs/mage-full-context-reference-v2/`。两版使用同一抽样名单、主问题展示时机、动作预算、检索、评分及其他四域协议。[v2 完整代码](https://github.com/Blisslove186/memoryarena-qwen36-fullcontext/tree/5a95be10bd8cb2401bd0ec5dad47af0cfe583db3) · [上游停止序列逻辑](https://github.com/Komorebi660/MAGE/blob/868e36b/agentcore/llm/LLMBackend.py#L106-L117)

更早的 `mage-full-context-reference-v1` 对应提交 `fa11c41` 和目录 `$STUDY_ROOT/runs/mage-full-context-reference-v1/`。该版 Search 会在完整历史之外列出已答子题、模型答案和文档 ID，并在满足条件时点名候选。自 `v2` 起，此前的提交仅在完整历史中出现。[v1 代码](https://github.com/Blisslove186/memoryarena-qwen36-fullcontext/tree/fa11c418773ca48ac94d3c1494bb57c3bae18eca)

## 可复核的版本和工程边界

- MAGE 固定 `868e36bd3bdb378250f2f7457af5960193c9598c`，MemoryArena 固定 `6cd9de14b71915e39ac742a20dc33785e14b6aab`，五域任务包固定 `da1a37c8b19280e18627ca01cf368195a5e1d92e`。网页评论单独校验来源代码哈希。商品、旅行数据、检索模型、索引分别校验。公开论文尚未提供其当时使用的全部数据、索引、依赖和编译产物校验值。[源码清单](../deploy/repos.sh) · [任务来源](../deploy/assets/tasks.json) · [购物来源校验](../full_context/adapters/mage_webshop_source.py)
- Search 使用固定检索模型 `1d8ad4ca9b3dd8059ad90a75d4983776a23d44af` 和索引 `b3f37f70c33829eb09d04784a54277a31871fd63`。本次将 8B embedding 部署在 actor 同机的另两张卡（TP=2），同一条查询由两张卡共同计算。保留 40,960-token 窗口、显存利用率 0.92、末 token 池化、归一化和 4,096 维输出。相对上游单卡 embedding 服务，这项改动改变了浮点计算的并行方式，不能保证逐位相同。启动后用真实查询核验向量和混合检索，文档向量继续使用固定 FAISS 索引。每次启动保存服务回执和物理卡分配。[检索模型清单](../deploy/assets/mage-embedding.json) · [索引清单](../deploy/assets/mage-search-index.json) · [启动配置](../deploy/launch.py)
- 组内以固定摘要的 Docker 基础镜像运行，actor、任务 worker、WebShop 服务使用独立依赖环境。WebShop 服务采用兼容其历史依赖的 Python 3.8.13，actor 使用 Python 3.12；Java、Pyserini、SymPy、FAISS 与其他包版本可在对应锁文件及准备回执核验。HTTP 端口、GPU UUID 分配、请求日志、沙盒和工程验证题均属本地部署差异。完整实现、运行日志及历史权重未披露的部分，不能通过这份设置单独证明与原表逐请求相同。[依赖清单](../deploy/versions/) · [镜像标识](../deploy/base-image.txt) · [代码执行隔离](../deploy/formal_sandbox.py)

### 哪些依赖会进入正式执行

下表按会影响模型生成、候选排序或判分的实际进程列出版本。MAGE 的总依赖表、WebShop 子项目和 MemoryArena 的历史环境文件分属不同安装目标。未在作者清单锁定的包，只能比较约束和本地冻结值。[MAGE 总依赖](https://github.com/Komorebi660/MAGE/blob/868e36b/requirements.txt) · [WebShop 依赖](https://github.com/Komorebi660/MAGE/blob/868e36b/benchmark/webshop/WebShopEnv/requirements.txt) · [逐依赖核对脚本](../deploy/audit_dependencies.py)

| 实际进程 | 对齐或差异及其影响 |
|---|---|
| Actor 与裁判模型服务 | Python 3.12、vLLM 0.20.0 满足论文明确版本。具体构建为 vLLM 0.20.0+cu129、torch 2.11.0+cu129、Transformers 4.57.6、tokenizers 0.22.2。公开论文未锁定对应的 torch/CUDA、词表处理库与数值内核。不同硬件、并行度及内核可能改变采样轨迹。 |
| 普通评测 worker / 正式代码工具 | Python 3.12，OpenAI SDK 2.41.0、requests 2.32.5、SymPy 1.14.0、ANTLR 4.11.1 均满足 MAGE 的固定值或范围。worker 使用 torch 2.8.0+cpu。MemoryArena 原始 Formal 环境另列 OpenAI SDK 2.15.0、torch 2.10.0，两者与本次取值不同。实际符号解释使用 MAGE 的 SymPy 路径，Python 工具按 1 个 CPU、1 GiB 内存执行。 |
| Search 检索 worker | Python 3.12、FAISS CPU 1.14.3、NumPy 2.2.6 满足 MAGE 的 FAISS 精确值和 NumPy ≥2.0。Pyserini 1.2.0、Pyjnius 1.7.0、Java 21、datasets 4.4.1 为本地具体选择。MAGE 仅列 Pyserini/datasets 包名，未披露确切构建或同分时的原始候选次序。 |
| WebShop 服务与客户端 | 检索服务使用 Python 3.8.13、Java 11、Pyserini 0.17.0、NumPy 1.22.4、spaCy 3.4.4、Transformers 4.19.2、torch 1.11.0+cpu，匹配 MAGE WebShop 服务的核心依赖。服务用 Pydantic 1.10.13、requests 2.27.1；MemoryArena 原 Shopping 列出的相应值为 2.5.3、2.31.0，spaCy 为 3.3.0。Shopping 评测客户端单独使用现代 Python 环境。五域输入包与 WebShop 全商品库内容均已核对，具体 Lucene 索引、排序与依赖应结合本次回执解释。 |
| Travel 数据与评分 | 直接走 MAGE 逐行读取 CSV、原旅客编号映射、改动槽比较。固定 CSV 和实际环境提交决定金标对齐，worker 中 pandas 2.2.3 / NumPy 2.2.6 满足 MemoryArena Travel 的最低约束。 |

四个实际环境的包清单分别保存在 actor、worker、shopping-service 和 shopping-worker 冻结文件。Search 另选 Java 21，WebShop 继续使用 Java 11。[服务冻结](../deploy/versions/actor.txt) · [worker 冻结](../deploy/versions/worker.txt) · [购物服务冻结](../deploy/versions/shopping-service.txt) · [购物客户端冻结](../deploy/versions/shopping-worker.txt) · [Search 补充依赖](../deploy/worker-env.sh) · [原 embedding 启动脚本](https://github.com/Komorebi660/MAGE/blob/868e36b/agentcore/llm/serve_embedding.sh)
