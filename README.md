# KG Reasoning Lab：知识图谱多跳推理综述与可解释原型

一个**零第三方依赖、可离线复现**的课程论文配套系统。它把知识图谱多跳推理拆成“查询理解 → 混合路径搜索 → 特征重排 → 小样本校准 → 风险门控”五个模块，并提供中文单页前端、命令行实验与完整测试。

**GitHub 仓库**：<https://github.com/wade-123/kg-multihop-reasoning-demo>

**配套论文**：[课程论文 Word 版](docs/paper.docx)

**项目运行视频**：[`demo.mp4`](docs/demo.mp4)（47.7 秒，MP4）

**下载说明与校验值**：[`docs/README.md`](docs/README.md)

> 这是教学原型，不是 SOTA 模型。默认语义层是确定性的 TF-IDF/字符 n-gram 代理，不调用真实大模型；配套论文中已明确说明这一边界。

![系统界面](screenshots/demo.png)

## 项目运行视频

[▶ 点击播放 / 下载项目运行视频](docs/demo.mp4)（47.7 秒）

> **下载提示**：在 GitHub 文件页请点击右上角的 **Download raw file**（下载原始文件）按钮。不要使用“网页另存为”，否则保存下来的是 HTML 页面，Word/播放器会提示文件损坏。文件名已提供英文副本：`docs/paper.docx` 与 `docs/demo.mp4`；完整说明见 [`docs/README.md`](docs/README.md)。

## 功能

- **四种基础搜索**：贪心、集束搜索（Beam）、加权 A*（类型距离启发式）、蒙特卡洛树搜索（MCTS）。
- **候选集成与遗传算法重排**：GA 在开发集上进化 5 维路径特征权重，不接触测试集。
- **小样本校准**：Platt scaling 在候选级样本上拟合，门限在查询级开发样本上选择。
- **风险门控**：无证据、低置信度、弱对比边界、关系顺序不一致时拒答。
- **可视化前端**：证据路径图、解释文本、候选排序、置信度、对比实验面板。
- **可复现评测**：固定种子合成 73 节点 / 166 边知识图谱、120 条可答 + 36 条不可答问题。

## 快速开始

要求 Python 3.10+，无需 `pip install`：

**Windows 最简方式：双击 `start_demo.bat`，等待浏览器自动打开。**

```bash
python scripts/generate_data.py      # 可选：重新生成 data/kg.json 与 benchmark.json
python scripts/run_experiments.py    # 拟合 dev，生成 results/metrics.json 等
python app.py                        # http://127.0.0.1:8765
```

运行测试：

```bash
python -m unittest discover -s tests -v
```

Windows 如 `python` 不在 PATH，可替换为你的解释器完整路径。端口可用环境变量 `KG_PORT` 修改。

## 这个系统怎样回答一个问题

例如：“陈静的导师获得了什么奖项？”

1. 查询理解：链接实体“陈静”，推断目标类型为 `award`，核心关系线索为“导师 / 获得奖项”。
2. 路径搜索：从“陈静”出发，找到 `陈静 —导师→ 张伟 —获得奖项→ 南粤青年科技奖`。
3. 特征重排：综合语义相似度、关系线索覆盖、最难负例对比边界、关系顺序一致性与长度先验。
4. 校准与门控：输出校准置信度；若证据不足或关系错序，则拒答而不是猜测。
5. 结果展示：返回答案、逐边证据、候选排序与搜索轨迹。

## 固定测试集结果

测试集共 128 条查询：96 条可答、32 条不可答。所有数值来自 `results/metrics.json`，可用 `scripts/run_experiments.py` 在本机复现。

| 方法 | Hit@1 | MRR | 不可答拒答率 | 已作答错误率 | 选择性准确率 |
|---|---:|---:|---:|---:|---:|
| 贪心搜索 | 0.771 | 0.771 | 0.656 | 0.282 | 0.742 |
| 集束搜索 | 0.917 | 0.917 | 0.656 | 0.178 | 0.852 |
| 加权 A* | 0.917 | 0.917 | 0.656 | 0.178 | 0.852 |
| MCTS | 0.917 | 0.917 | 0.656 | 0.178 | 0.852 |
| A*/MCTS/Beam 集成 | 0.917 | 0.958 | 0.656 | 0.178 | 0.852 |
| 集成 + GA 权重 | 1.000 | 1.000 | 0.656 | 0.103 | 0.914 |
| 完整重排 + 校准（无门控） | 1.000 | 1.000 | 0.656 | 0.103 | 0.914 |
| **完整混合推理（含门控）** | **1.000** | **1.000** | **1.000** | **0.000** | **1.000** |

**重要限制**：该基准是模板生成的小型合成数据；满分只说明代码按设计工作，不能外推到 WebQSP、MetaQA、ComplexWebQuestions 等真实数据。合成数据没有覆盖开放世界长尾、多答案歧义、多语言、多模态与知识时效。

## 项目结构

```text
.
├── app.py                    # 标准库 HTTP 服务 + JSON API
├── kgrag/
│   ├── graph.py              # 知识图谱、邻接表、类型距离
│   ├── semantic.py           # 查询理解、离线语义代理、顺序一致性
│   ├── search.py             # 贪心 / Beam / A* / MCTS / 特征打分
│   ├── genetic.py            # 实数编码遗传算法
│   ├── calibration.py        # Platt 校准与门限选择
│   ├── pipeline.py           # 端到端推理与风险门控
│   └── benchmark.py          # 指标计算与结果导出
├── scripts/
│   ├── generate_data.py      # 固定种子合成数据
│   └── run_experiments.py    # 训练 dev、测试 test
├── web/                      # 原生 HTML / CSS / JavaScript
├── tests/test_kgrag.py       # unittest
├── data/                     # 知识图谱与基准
└── results/                  # 模型参数、指标、逐题 CSV
```

## API

- `GET /api/stats`：图统计、示例问题、模式列表、已拟合参数。
- `GET /api/benchmark`：测试集指标与模式标签。
- `GET /api/graph`：完整图谱 JSON。
- `POST /api/search`：`{"query": "陈静的导师获得了什么奖项？", "mode": "hybrid"}`。

模式：`greedy`、`beam`、`astar`、`mcts`、`ensemble`、`ensemble_ga`、`hybrid_nogate`、`hybrid`。

## 算法要点

### 路径特征

每条候选路径由 5 维特征表示：

1. `semantic`：路径关系描述与问题核心的 TF-IDF 余弦相似度。
2. `coverage`：关系线索被问题覆盖的比例。
3. `contrastive`：相对“最难负例关系”的对比边界。
4. `order`：关系在路径中的顺序与问题线索顺序的一致性。
5. `length`：长度先验 `exp(-0.35 * (L - 1))`。

GA 在 24 条可答开发查询的候选池上最大化 `MRR + 0.30 * Hit@1 - 0.02 * drift`，种群 24、迭代 18 代、锦标赛选择、算术交叉、高斯变异、精英保留。

### A*

边代价 `g = 0.75 * (1 - relation_similarity) + 0.25`；类型图反向 BFS 得到到目标类型的最少跳数 `d`，取 `h = 0.25 * d`。每步最小代价为 0.25，故该启发式是可采纳的。

### MCTS

采用 UCB1 选择、未访问边扩展、语义偏置 rollout 与回传；每次模拟最多 3 跳，记录所有到达目标类型的路径，以路径特征打分作为 reward。

### 风险门控

以下任一条件成立即拒答：

- 没有完整证据路径；
- 校准置信度低于开发集选择的门限（`max(0.5, τ)`）；
- 对比边界特征 `< 0.45`；
- 关系顺序一致性 `< 0.50`。

## 如何接入真实 LLM

`kgrag/semantic.py` 的语义层被刻意隔离。实际项目可将 `SemanticProxy` 替换为：

1. 用 OpenAI 兼容接口对候选路径做列表重排（listwise rerank）；
2. 让模型只输出结构化子问题与关系线索，不直接生成答案；
3. 对模型输出执行同样的证据覆盖、顺序一致性与置信度门控；
4. 将真实图谱换成 Neo4j / NetworkX / 向量数据库，并保留可回滚的版本。

本仓库为离线可复现，未绑定任何 API Key。

## 许可

MIT License。数据与论文文字仅用于课程学习；引用文献请以论文参考文献为准。
