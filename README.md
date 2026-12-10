# MemoryArena Full Context with Qwen3.6-27B

使用 MAGE 公开交互协议评测完整可见历史。WebShop 执行作者给出的 Full Context 参考实现。Travel、Search、Math、Physics 依据作者说明与公开代码重建纯 ReAct。Search 使用 MAGE 原生混合检索和短答案匹配。[实验设置与历史差异](docs/experiment-settings.md) · [作者说明及参考实现](https://github.com/Komorebi660/MAGE/issues/1#issuecomment-7511917985)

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

需要 Linux x86-64、Docker、NVIDIA Container Toolkit、固定版本的 Qwen3.6-27B 权重和单独的个人数据目录。CPU 准备从固定来源取得 MAGE、任务、商品、旅行和检索资源。正式推理使用两张已确认可用的 actor GPU，并接入一个可用的同型号 embedding 服务，或显式分配一张独立空闲卡用于 embedding。示例中的卡号按实际分配替换。

```bash
export STUDY_ROOT="$PWD/.study-v3"
export MODEL_DIR="/absolute/path/to/Qwen3.6-27B-6a9e13b"
hf download Qwen/Qwen3.6-27B --revision 6a9e13bd6fc8f0983b9b99948120bc37f49c13e9 --local-dir "$MODEL_DIR"
bash deploy/prepare.sh
python3 deploy/launch.py 0,3 --embedding-gpu 4
```

使用同一主机上已获准的 embedding 服务时，启动参数改为 `--embedding-url http://127.0.0.1:8001/v1/embeddings`。如服务器设有统一的协作 GPU 锁目录，使用 `GPU_LOCK_DIR` 指定该目录。

准备脚本按分段下载大文件，断点恢复时复用已下载片段。8B embedding 权重可从固定的 ModelScope 镜像获取，合并后仍按 Hugging Face 固定快照的 SHA-256 校验。已有同一 SHA-256 的 221 条 BrowseComp 标答时，准备阶段直接复用这些标答。Search 的 Pyserini 使用完整 OpenJDK 21 和 `jdk.incubator.vector` 模块。[权重文件清单](deploy/assets/mage-embedding.json) · [OpenJDK 文件清单](deploy/assets/mage-jdk.json)

## 结果文件

默认结果目录为 `$STUDY_ROOT/runs/mage-full-context-v3/`。每条链的 `submissions.json` 记录当时的提交，`result.json` 记录判定和评分来源，`attempt-*/trace.jsonl.gz` 和 `step-evidence.jsonl.gz` 保存原始请求、响应、动作和观察。工程阶段另存 `history-gate.json`。正式汇总在 `formal/result-metrics.json` 与 `formal/result-summary.json`。如需要二次评分，启动时加 `--qwen-rescore`，评测完成后在同一批已保存的 Search 提交上生成本地 Qwen 评分、对照 JSON 和人工核查 TSV。

## 历史版本

- [v3 扩展名单](https://github.com/Blisslove186/memoryarena-qwen36-fullcontext/tree/dc6c5bc1b9f6fe3731e950783ce5f00f7a7abb1e) 使用 Search 全量和其余四域约 40% 的样本，共 413 条正式链。
- [v2 MAGE WebShop 参考版](https://github.com/Blisslove186/memoryarena-qwen36-fullcontext/tree/v2-mage-webshop-full-context) 固定在 `1fd9f27`，含 WebShop 作者实现和旧四域协议。
- [v1 MemoryArena 原生版](https://github.com/Blisslove186/memoryarena-qwen36-fullcontext/tree/v1-memoryarena-native) 固定在 `1594b75`。
