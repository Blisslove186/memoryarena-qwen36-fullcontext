# MemoryArena Full Context 实验设置

本版使用 **Qwen3.6-27B、MAGE BaseAgent 文本 ReAct、完整可见历史**。WebShop 使用作者公布的直接实现。其他四域按作者关于基线共享角色提示、任务约束和少样本示例的说明，从固定公开代码适配。Search 以复现论文表 3 的 Search Full Context 协议为目标，公开可核实的组件直接复用。[作者的 Full Context 说明及代码](https://github.com/Komorebi660/MAGE/issues/1#issuecomment-7511917985)

## 样本、模型和运行

- **正式名单。** Shopping 15 链 90 子题、Travel 27 链 180 子题、Search 22 链 164 子题、Math 4 链 36 子题、Physics 2 链 8 子题。每域按原始数字 ID 排序，再以固定种子 `20261207:<domain>` 等概率、无放回抽取四舍五入到整条链的 10%。工程题从剩余 ID 抽取。5 条冒烟链使用 1 个 worker，10 条工程验证链和 70 条正式链使用 8 个 workers。各域依次执行。[冻结配置](../protocol/manifest.json)
- **模型服务。** Qwen3.6-27B，固定 `6a9e13bd6fc8f0983b9b99948120bc37f49c13e9`，BF16，Python 3.12，vLLM 0.20.0，默认 TP=2，显存利用率 0.94，prefix caching。Actor 请求省略 `temperature`、`top_p`、`top_k` 和 seed，采用权重快照的生成默认值。Search 动作生成采用公开方法组的 `enable_thinking=false`。其余四域采用共享默认开启。显式 `Think` 属于可见动作，模型内部 reasoning 单独记录。
- **历史和预算。** 各子任务新建 ReAct 代理，跨子任务回填此前的问题、已解析动作、真实观察和提交。窗口 131,072，每次生成上限 65,536，实际受剩余窗口限制。各域每个子题步数上限依次为 60、40、30、30、30。窗口耗尽时结束该链，当前与之后未完成子题计零，保留已完成结果。公开 MAGE 源码固定在 `868e36b`，任务数据固定在 `da1a37c`。[公共运行入口](../full_context/runner.py) · [模型客户端](../full_context/actor_client.py)
- **尝试与落盘。** 各域正式 `@1`，答错、未完成和预算耗尽保留原结果。基础设施失败允许一次阶段恢复，已经原样落盘的提交只补判。主报告采用固定分母，保留覆盖率、逐题原始提交及每次尝试的轨迹。工程阶段核对实际请求中完整的历史与实际使用的 prompt token。

## 与 v2 的变化

| 域 | v2 | 当前版 |
|---|---|---|
| WebShop | 作者发布的参考实现 | 同一参考片段、角色、购物工具、商品与结账 reward |
| Travel | 原生 JSON 工具查询，靠文本行程评分 | MAGE 旅行工具和真实选择状态，从当前旅客实际状态评分。MAGE 短名单槽位口径作主评分，旧六槽位规则和 sPS 作对照 |
| Search | SQLite FTS5 BM25，逐题揭露，Qwen 语义主评，88 链 | MAGE Lucene 和本地 Qwen3-Embedding-8B/FAISS，主问题从第一步可见，文本 `Finish`，`mage-match` 主评，22 条正式链 |
| Math | 原生工具再次调用模型，直接文本作答 | MAGE 数学提示和实际 `Think`、`SymbolicReasoning`、`CodeExecutor`、`Finish` |
| Physics | 与 Math 共用原生 actor 协议，判分使用物理 rubric | MAGE 物理角色与约束、实际计算工具、原物理裁判提示 |

### Travel

以原始 ID 映射 MAGE 的 `train.csv`，按旅客绑定环境会话。基准行程和先前旅客的真实动作回执进入链内历史。候选由 `RestaurantSearch` 和 `AccommodationSearch` 获取，`SelectRestaurant` 与 `SelectHotel` 落入环境，`CurrentCost` 查询已有安排。MAGE 评分对照基础旅客与标准行程，按规范化后的值比较发生变化的交通、餐饮和住宿槽位。已有实际选择的部分计划可以保留，供评分检查。另保存同结构化计划的 MemoryArena 旧规则结果和 sPS。[运行环境](https://github.com/Komorebi660/MAGE/blob/868e36b/benchmark/travelplan/travelplan_env.py) · [评分器](https://github.com/Komorebi660/MAGE/blob/868e36b/benchmark/travelplan/TravelPlanEnv/scoring.py)

### Search

1. 使用原生 `BrowseCompPlusEnv`、Lucene BM25 和本地 `Qwen/Qwen3-Embedding-8B` 服务。查询按原前缀编码，CPU FAISS 从固定文档向量分片取近邻。名义 `k=10`，默认两路各 6 条，BM25 结果在前，按 ID 去重，最多 12 条。摘要以 512 字符为预算，`get_document` 在 10,000 字符后截断。完全保留当时工具实际返回的内容。[混合检索实现](https://github.com/Komorebi660/MAGE/blob/868e36b/benchmark/websearch/search_env.py) · [固定索引](https://huggingface.co/datasets/Tevatron/browsecomp-plus-indexes/tree/b3f37f70c33829eb09d04784a54277a31871fd63)
2. 采用原动作 `search`、`get_document`、`Think`、`Finish`。第一子题就可见最终主问题，其他子题顺序揭示。 `Finish` 提供短答案与文档 ID。保留 ID 首次被检索、首次真正读取的子题，便于从同一轨迹追查模型用了哪一段证据。[公开提示和任务构造](https://github.com/Komorebi660/MAGE/blob/868e36b/benchmark/websearch/search_mage_agent.py)
3. 主结果使用公开 `extract_exact_answer` 与 `answer_matches` 匹配任务包标答。SR 由末题决定，PS 是全部子题微平均。文档引用用于轨迹分析，匹配列由短答案决定。本地 Qwen 可对同一提交补评，末题使用原 BrowseComp 参考答案。论文表 3 报 SR、PS 和每链累计 tokens。本工程额外记录搜索调用数。[评测源码](https://github.com/Komorebi660/MAGE/blob/868e36b/benchmark/evaluate.py#L118-L147) · [本仓库 Search 适配器](../full_context/adapters/search_mage.py)

### Math 与 Physics

采用各自的 MAGE 角色、约束与示例，使用 `SymbolicReasoning` 和 `CodeExecutor` 输出真实计算观察。生成代码在隔离的 CPU Docker 容器执行。每题判分使用原 MAGE 分域 rubric 和累计已公开背景，本地 Qwen 裁判参数为 temperature 0、top_p 1、seed 2026。主结果对无效 verdict 保留未评分状态，另存按 MAGE 关键词和异常回退得到的对照。PS 主表改为子题微平均，链宏平均另列。记录 Math、Physics 各自每链平均 actor tokens 及两者之和。裁判的输入、输出和 tokens 单独落盘。[数学工具](https://github.com/Komorebi660/MAGE/blob/868e36b/benchmark/math/math_actions.py) · [MAGE 评测入口](https://github.com/Komorebi660/MAGE/blob/868e36b/benchmark/evaluate.py#L149-L198)

## 与表 3 比较时的边界

Search Full Context 外部参照是 **SR 48.42%、PS 28.03%、6,045K tokens/链**。本版 Search 分数基于 221 条任务链中的 22 条固定样本。运行使用原生混合检索、短答案匹配和 `@1`，按公开 Search 方法组关闭动作生成 thinking。作者发布的可运行 Full Context 片段覆盖 WebShop。历史 Search Full Context 的逐步请求、提示精确拼法、thinking 开关与内部验证细节没有单独披露。公开 Search **方法组**在 `@1` 下仍可验证、回退和更新较早答案。本版完整历史保存每次原提交，禁用这些方法机制。历史权重和索引快照的精确校验值亦待确认。[论文表 3](https://arxiv.org/html/2606.06090v2#S4.T3) · [作者的 WebShop 参考与基线说明](https://github.com/Komorebi660/MAGE/issues/1#issuecomment-7511917985)

作者说明论文 WebShop、Math 最终报告 `@3`，Physics 报 `@2`，Travel、Search 报 `@1`。本版五域统一用约 10% 的任务链进行 `@1` 验证。公开 Travel 实现修复过错误，作者指出分数可以变化。论文披露 A100，公开 actor 脚本示例 TP=4。本实验默认 TP=2。窗口预检、故障保留和 Search embedding 请求的连接／读取超时（5／180 秒）属于本项目运行协议。[作者对报告轮次及 Travel 修正的说明](https://github.com/Komorebi660/MAGE/issues/1#issuecomment-7372820052) · [公开模型启动脚本](https://github.com/Komorebi660/MAGE/blob/868e36b/agentcore/llm/serve_llm.sh)
