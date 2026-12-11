# MemoryArena Full Context with Qwen3.6-27B

使用 MAGE 公开交互协议评测完整可见历史。WebShop 执行作者给出的 Full Context 参考实现。Travel、Search、Math、Physics 依据作者说明与公开代码重建纯 ReAct。Search 从首题起展示主问题。此前子题的提交仅在完整交互历史中出现，当前题的提示不再单列已答清单或点名应核验的候选。本实验在 Search 的每次动作请求中开启模型内部 thinking，按上游客户端省略 `stop`。下一轮只继承可见动作、环境观察及 `Finish` 提交，内部推理单独存档。MAGE 方法组的 Search 动作关闭 thinking，论文未披露表 3 的 Search Full Context 开关。Search 的固定角色和示例已清理要求调用 `Store` 的措辞。检索和判分仍采用 MAGE 的混合检索与短答案匹配。Math 和 Physics 每道子题只展示该步数据提供的背景，旧背景随对应子题的轨迹传入。[实验设置与历史差异](docs/experiment-settings.md) · [作者说明及参考实现](https://github.com/Komorebi660/MAGE/issues/1#issuecomment-7511917985)

| 子域 | 正式链 | 正式子任务 | 单子任务步数上限 |
|---|---:|---:|---:|
| Shopping | 15 | 90 | 60 |
| Travel | 27 | 180 | 40 |
| Search | 22 | 164 | 30 |
| Math | 4 | 36 | 30 |
| Physics | 2 | 8 | 30 |
| **合计** | **70** | **478** | |

五个域按任务链各等概率、无放回抽取约 10% 的正式样本，共 70/701 条链。使用固定种子 `20261207:<domain>`，所有正式链采用 `@1`。先运行与正式样本互不重叠的五条冒烟链和十条工程验证链。步数可计入显式 `Think`、`Finish` 和无效动作。[名单生成器](full_context/manifest.py) · [冻结名单](protocol/manifest.json)

## 在 Docker 中准备和启动

本次在同一台服务器使用三张 GPU。3、4 号卡运行 Qwen3.6-27B actor 和裁判（TP=2），6 号卡运行 Qwen3-Embedding-8B（TP=1）。Search 通过本机回环端口调用 embedding 服务。Docker 准备阶段只用 CPU，使用已校验的固定权重和索引。

```bash
export STUDY_ROOT="$PWD/.study-v3"
export MODEL_DIR="/absolute/path/to/Qwen3.6-27B-6a9e13b"
hf download Qwen/Qwen3.6-27B --revision 6a9e13bd6fc8f0983b9b99948120bc37f49c13e9 --local-dir "$MODEL_DIR"
bash deploy/prepare.sh
python3 "$STUDY_ROOT/deploy/launch.py" 3,4 --embedding-gpus 6
```

上例是这三张卡已释放时的直接启动入口。前序作业仍在运行时使用服务器交接程序。两者均应指定组内共用的 `GPU_LOCK_DIR`。启动器按物理 UUID 复核占用和加锁，检索服务在本机生成查询向量，Lucene 和 FAISS 在 CPU 上检索。

等待 AppWorld full585 结束时，交接程序同时接收 `--actor-gpus 3,4 --embedding-gpus 6`、前序作业身份和三张卡的物理 UUID，使用 `--detach` 在服务器后台运行。它核对前序作业的计划和容器身份、585 题的评分与原始轨迹、作业释放状态与三张卡的 UUID。当前阶段写入 `$STUDY_ROOT/logs/appworld-full585-handoff/status.json`。完成交接后的输出写入下方的独立目录。[交接程序](deploy/handoff_appworld.py)

等待期间，交接进程会在 CPU 上预先核验运行文件。启动前复查文件身份、大小和时间戳，校验依据失效时重新核验。AppWorld 收齐结果并退出后，启动器按物理 UUID 确认设备空闲并持有协作锁，在容器启动前再次检查。两组本地 vLLM 服务并行加载，评测仍需通过实际检索、模型和购物服务检查。协作锁只对使用相同锁文件的作业有效。

从已有等待队列切换卡号时，先核实旧等待进程已退出且没有启动记录，再使用 `--replace-waiting-config`。交接器在自己的锁内保存旧配置和状态，再登记新的三卡配置。

准备脚本按分段下载大文件，断点恢复时复用已下载片段。8B embedding 权重可从固定的 ModelScope 镜像获取，合并后仍按 Hugging Face 固定快照的 SHA-256 校验。Search 使用 MAGE 任务包中的短答案评分。Search 的 Pyserini 使用完整 OpenJDK 21 和 `jdk.incubator.vector` 模块。[权重文件清单](deploy/assets/mage-embedding.json) · [OpenJDK 文件清单](deploy/assets/mage-jdk.json)

## 结果文件

本次同机三卡配置的结果目录为 `$STUDY_ROOT/runs/mage-full-context-reference-v5-embedtp1/`。每条链的 `submissions.json` 保存模型提交，`result.json` 保存判定及来源，`attempt-*/trace.jsonl.gz` 和 `step-evidence.jsonl.gz` 保存请求、响应、动作和观察。每个域的 `mage-metrics/results.csv` 和 `task_<id>_token_usage.json` 可交给 MAGE 原版 `benchmark/parse_results.py`。正式汇总在 `formal/result-metrics.json` 与 `formal/result-summary.json`。正式结果只使用发布的分域评分规则。

每次正式生成固定请求 65,536 个输出 token。模型动作解析失败或参数格式错误消耗当前一步，原始响应和环境反馈随该次尝试保存。自动重试仅限有明确证据的临时服务故障；超窗拒绝或原因未明的异常会记录到 `attempt-status.json`，在汇总中反映覆盖缺失。WebShop 另写 `formal/shopping/webshop-exposure.json`，统计真实请求中同一子题和后续子题看到购买对错的情况。[实验设置与标记口径](docs/experiment-settings.md)

## 历史版本

- 先前四卡配置使用 actor TP=2、embedding TP=2，独立结果目录为 `mage-full-context-reference-v5-embedtp2`。[四卡版源码](https://github.com/Blisslove186/memoryarena-qwen36-fullcontext/tree/a4cbf93da645b81fa4a0285836a7c31ded102658)

- `mage-full-context-reference-v4` 按子题呈现 Math／Physics 背景并清理了 Search 的外部笔记指示。该版会对链级异常重新排队。[v4 源码](https://github.com/Blisslove186/memoryarena-qwen36-fullcontext/tree/bc097f4af62471d8d65f3df8260c6e9dbc2a6af1)
- `mage-full-context-reference-v3` 的 Math／Physics 会在当前子题重列累计背景，Search 的固定提示会要求记笔记。对应结果目录为 `$STUDY_ROOT/runs/mage-full-context-reference-v3/`。[v3 源码](https://github.com/Blisslove186/memoryarena-qwen36-fullcontext/tree/9321ebd45c2301ea82e6585a50bedc9745792b44)
- `mage-full-context-reference-v2` 的 Search 动作关闭 thinking，并使用 `"\nObservation: "` 停止序列。完整版本固定于 `5a95be10bd8cb2401bd0ec5dad47af0cfe583db3`，旧结果位于 `$STUDY_ROOT/runs/mage-full-context-reference-v2/`。[v2 源码](https://github.com/Blisslove186/memoryarena-qwen36-fullcontext/tree/5a95be10bd8cb2401bd0ec5dad47af0cfe583db3)
- `mage-full-context-reference-v1` 对应提交 `fa11c41`。Search 曾在当前题中列出此前答案与引用，并依据既有提交给出候选提示。历史运行目录为 `$STUDY_ROOT/runs/mage-full-context-reference-v1/`。[旧协议代码](https://github.com/Blisslove186/memoryarena-qwen36-fullcontext/tree/fa11c418773ca48ac94d3c1494bb57c3bae18eca)
- [更早的 10% 实验](https://github.com/Blisslove186/memoryarena-qwen36-fullcontext/tree/512b47add116aee49a16d51c02aabd4af8bb5f74) 保留旧版窗口处理、评分与客户端实现。

- [v3 扩展名单](https://github.com/Blisslove186/memoryarena-qwen36-fullcontext/tree/dc6c5bc1b9f6fe3731e950783ce5f00f7a7abb1e) 使用 Search 全量和其余四域约 40% 的样本，共 413 条正式链。
- [v2 MAGE WebShop 参考版](https://github.com/Blisslove186/memoryarena-qwen36-fullcontext/tree/v2-mage-webshop-full-context) 固定在 `1fd9f27`，含 WebShop 作者实现和旧四域协议。
- [v1 MemoryArena 原生版](https://github.com/Blisslove186/memoryarena-qwen36-fullcontext/tree/v1-memoryarena-native) 固定在 `1594b75`。
