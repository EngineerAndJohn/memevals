# Agent Memory Evaluation Framework — 竞品调研 Brief

> 给 Kimi 的调研指令：逐个 repo 深挖，每个回答 4 个固定问题。最后给出 gap analysis。

---

## 调研目标

确定"Agent 长期记忆评估框架"这个赛道上有谁、做得好不好、空位在哪。

关键区分：我要找的是**评估框架/评估方法论**，不是"记忆系统实现"。前者是"怎么测"，后者是"怎么存"。

---

## 一、必查项目（按优先级排序）

### 1. MELT — shisa-ai/MELT
**为什么重要**：最直接的竞品，自称"Memory Evaluation for Lifecycle Testing"

- [ ] 它的 12 维度具体是怎么定义的？和 agent memory 的真实痛点对齐吗？
- [ ] JSONL-over-stdio SUT adapter contract 的接入成本到底多大？有没有人吐槽？
- [ ] 它是纯 benchmark 还是 framework？用户能自定义 scenario 吗？还是只能跑它预设的题？
- [ ] GitHub stars / 最近 commit / 社区活跃度？有没有人在 issue 里提痛点？

### 2. LongMemEval — xiaowu0162/longmemeval
**为什么重要**：ICLR 2025，行业标准基准。所有人都拿它跑分。

- [ ] 它的 harness 长什么样？用户需要写多少代码才能接入自己的 memory strategy？
- [ ] 5 项能力（信息提取/多session推理/知识更新/时序推理/拒答）的覆盖面够不够？缺了什么？
- [ ] 它是不是只支持英文？有没有中文 benchmark？
- [ ] 局限性：有没人指出它的 benchmark 有什么系统性缺陷？（比如题目太简单、泄露到训练集、不具备时间演化特性）

### 3. agentmemory — rohitg00/agentmemory
**为什么重要**：LongMemEval 世界纪录 96.2%，但不是评估框架。

- [ ] 它的 benchmark/ 目录下有没有独立的评估工具？还是评估逻辑写死在系统里？
- [ ] 它的 COMPARISON.md 对评估方法论的贡献是什么？是系统对比还是方法对比？
- [ ] 核心痛点：它的 96.2% 是不是 overfit 到 LongMemEval 了？

### 4. MemoryAgentBench — HUST-AI-HYZ/MemoryAgentBench
**为什么重要**：ICLR 2026，最新学术成果。

- [ ] 它的"增量多轮注入"设计有什么是 LongMemEval 做不到的？
- [ ] 4 项能力（Accurate Retrieval / Test-Time Learning / Long-Range Understanding / Conflict Resolution）的评估代码是否可复用？是否对外开放了 eval harness？
- [ ] 有没人指出它在评估方法论上的创新点和局限性？

### 5. MemBench (arxiv:2506.21605)
**为什么重要**：首次提出 Observer mode + Reflective memory + 延迟指标。

- [ ] 它的代码开源了吗？在哪个 repo？
- [ ] "read/write latency" 和 "capacity cliffs" 这些工程指标是怎么测量的？是否可复用？
- [ ] Observation mode（被动记录）和 Participation mode（主动交互）的评估有什么本质不同？

---

## 二、补充调查

### 6. SubtleMemory — Yummytanmo/SubtleMemory
- [ ] 关系记忆（complementary / nuanced / contradictory）的评估方法能否推广到通用记忆场景？
- [ ] "stage-level failure diagnosis" — 它是怎么定位"错在写入/检索/生成/判断哪一步"的？

### 7. Evo-Memory (arxiv:2511.20857)
- [ ] "streaming experience reuse" 的评估指标（progress / step efficiency / robustness）有没有公开代码？
- [ ] 对比了哪些 memory module？评估结论是什么？

### 8. Letta/MemGPT 的评估方法
- [ ] 他们的 benchmark blog (letta.com/blog/benchmarking-ai-agent-memory) 提出了什么评估方法？
- [ ] 为什么他们用 LoCoMo 而不用 LongMemEval？是方法论偏好还是分数不好看？

### 9. Mem0
- [ ] Mem0 有独立的评估工具吗？还是依赖外部 benchmark？
- [ ] 社区有没人吐槽它的评估不透明？

---

## 三、横评维度

每个项目按以下维度打分（1-5），最后汇总：

| 维度 | 说明 |
|------|------|
| **自定义场景能力** | 用户能不能创建自己的 scenario？还是只能跑预设题目？ |
| **策略可插拔性** | 接入一个新的 memory strategy 需要改多少代码？ |
| **评估指标完备性** | 事实召回率、时序精度、多跳推理、延迟、成本——覆盖了哪些？ |
| **离线可用性** | 不依赖外部 API 能不能跑核心评估？ |
| **中文/多语言支持** | 有没有中文 benchmark 或中文 judge？ |
| **接入成本** | 从 0 到跑出第一份报告需要多久？ |
| **可观测性** | 有没有 tracing / logging / metrics？ |
| **社区活跃度** | stars / contributors / 最近更新 / issue 响应 |

---

## 四、最终要回答的问题

调研结束后，请用以下格式输出结论：

```
1. 赛道上最好的 3 个项目是谁？各有什么硬伤？
2. 有没有一个项目同时做到：(a)自定义场景 (b)即插即用策略 (c)零依赖离线可用？
   → 如果没有，这是 memevals 的位子。
3. memevals 应该优先对齐哪个项目的什么能力？
4. memevals 的差异化应该押注在哪个点上？
5. 是否建议放弃自建评估框架，改为给 MELT/LongMemEval 贡献代码？为什么？
```
