# memevals

**Benchmark framework for evaluating long-term memory in AI agents.**

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-20%2F20%20passed-brightgreen)](.)

---

## Why?

AI agents that claim to be "memory assistants" (Bee, Limitless, Plaud, Friend, etc.) all face the same fundamental question:

> **How do you know the memory is actually working?**

Current agent frameworks (LangChain, LangGraph, CrewAI) give you tools to *build* memory, but nothing to *evaluate* it. You ship a memory system and cross your fingers.

**memevals** fills this gap. It provides:

1. **Deterministic scenarios** with injected ground-truth facts — no manual annotation needed
2. **Pluggable memory strategies** — swap in your own, compare against baselines
3. **Automated evaluation** — fact-level recall scoring across temporal distances and difficulty levels
4. **Observability built-in** — traces, metrics, and cost tracking from the start

---

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/memevals.git
cd memevals
pip install -e ".[dev]"
```

No external services required. For LLM-based judging or embedding-based retrieval, set your OpenAI-compatible API:

```bash
export OPENAI_API_KEY=sk-...
export OPENAI_BASE_URL=https://api.openai.com/v1  # or your provider
```

---

## Quickstart (30 seconds)

```bash
# Run the baseline comparison
python experiments/baseline.py

# Run all tests
pytest tests/ -v
```

This runs 5 memory strategies against a 5-day workplace scenario and prints a comparison table.

### What you'll see

```
======================================================================
COMPARATIVE SUMMARY
======================================================================
Strategy                      Overall     Easy      Med     Hard  MultiHop  Lat(ms)
----------------------------------------------------------------------
sliding-window-10              33.3%    0.0%   41.7%   35.7%    40.0%       0
sliding-window-30              65.8%    0.0%   75.0%   76.8%    77.5%       0
summary-chain-L0-10            40.0%    0.0%   41.7%   50.0%    50.0%       0
retrieval-aug-K5                3.3%    0.0%    0.0%    7.1%     0.0%       0
retrieval-aug-K10               3.3%    0.0%    0.0%    7.1%     0.0%       0
```

Key takeaways from these baselines:
- **Sliding window (K=30)** wins when all turns fit in context — but doesn't scale to weeks of conversation
- **Summary chain** trades recall (40%) for compression — the right tradeoff for long-running agents
- **Keyword retrieval** fails hard (3.3%) — you need embeddings for semantic search in Chinese conversation
- **Easy queries** score 0% because "easy" queries are asked on Day 1, *before most turns are ingested*

---

## Architecture

```
memevals/
├── src/memevals/
│   ├── scenarios/         # Deterministic multi-day conversation timelines
│   │   ├── base.py        #   Scenario, Fact, Query, ConversationTurn
│   │   └── workday.py     #   5-day workplace simulation (22 facts, 15 queries)
│   ├── memory/            # Pluggable memory strategies
│   │   ├── base.py        #   Abstract interface: update() + recall()
│   │   ├── sliding_window.py   #   Baseline: keep last N turns
│   │   ├── summary_chain.py    #   Progressive 3-tier summarization
│   │   └── retrieval.py        #   RAG-style semantic retrieval
│   ├── harness.py         # Agent runtime: replays scenarios, routes queries
│   ├── tracing.py         # Observability: Span, Trace, Metrics
│   └── eval/
│       ├── metrics.py     #   MemoryEvaluator, EvalResult, recall scoring
│       ├── judge.py       #   KeywordJudge (fast) + LLMJudge (accurate)
│       └── report.py      #   Markdown / Console / JSON report generation
├── experiments/
│   └── baseline.py        # Run all strategies against the workday scenario
└── tests/
    ├── test_scenarios.py  # Scenario integrity checks (10 tests)
    └── test_memory.py     # Memory strategy unit tests (10 tests)
```

---

## Core Concepts

### Scenario

A scenario is a self-contained "world" with a timeline of conversations. Every conversation turn can carry **injected facts** — ground truth that we know is present. This eliminates the annotation bottleneck.

```python
from memevals.scenarios.workday import build_workday_scenario

scenario = build_workday_scenario()
# 5 days, 29 turns, 22 facts (names, dates, numbers, commitments, preferences)
# 15 test queries at varying temporal distances
```

### Memory Strategy

Implement two methods — the framework handles everything else:

```python
from memevals.memory.base import BaseMemoryStrategy
from memevals.scenarios.base import ConversationTurn

class MyMemory(BaseMemoryStrategy):
    def update(self, turn: ConversationTurn) -> None:
        """Ingest one conversation turn."""
        ...

    def recall(self, query: str) -> str:
        """Answer a query from memory."""
        ...
```

Three reference implementations are included:
| Strategy | Strengths | Weaknesses |
|----------|-----------|------------|
| `SlidingWindowMemory(window_size=N)` | Zero loss within window, no API cost | Catastrophic forgetting beyond N |
| `SummaryChainMemory(l0_size=N)` | Retains info indefinitely, cost-efficient | Summarization is lossy |
| `RetrievalAugmentedMemory(top_k=K)` | Semantic search across all history | Embedding cost, retrieval quality varies |

### Evaluation

Every query is judged at the **fact level** — did the answer contain each expected ground-truth fact?

```python
from memevals.harness import AgentHarness
from memevals.eval.metrics import MemoryEvaluator
from memevals.eval.judge import KeywordJudge

harness = AgentHarness()
evaluator = MemoryEvaluator(judge=KeywordJudge())

result = harness.run(scenario, strategy)
report = evaluator.evaluate(scenario, result.query_results, strategy.name)

print(f"Overall recall: {report.overall_recall:.1%}")
print(f"Hard queries:   {report.hard_recall:.1%}")
print(f"Multi-hop:      {report.multi_hop_recall:.1%}")
```

---

## Contributing a New Memory Strategy

1. Subclass `BaseMemoryStrategy` in `src/memevals/memory/`
2. Implement `update()` and `recall()`
3. Add it to `experiments/baseline.py`
4. Run `python experiments/baseline.py` and compare

The best strategy contributions are ones that **don't just score higher** — they reveal something about the memory problem. Examples of high-signal contributions:

- A strategy that uses **temporal decay** (older facts weighted lower)
- A strategy with **contradiction detection** (when a fact is updated, old version is marked stale)
- A strategy that does **proactive consolidation** (summarize at night, not at overflow)
- A hybrid: raw turns for recent + embeddings for old + summaries for very old

---

## Writing a New Scenario

```python
from memevals.scenarios.base import Scenario, ConversationTurn, Fact, Query, FactType

scenario = Scenario(
    name="my-scenario",
    description="Custom evaluation scenario",
    num_days=3,
)

# Inject facts
scenario.facts.append(Fact(
    fact_id="F1", content="The budget is $50,000",
    fact_type=FactType.NUMBER, day_injected=1, turn_injected=0,
))

# Add conversation turns
scenario.turns.append(ConversationTurn(
    day=1, turn_index=0, speaker="user",
    text="Our budget for Q3 is $50,000.",
    facts_injected=[scenario.facts[0]],
))

# Add test queries
scenario.queries.append(Query(
    query_id="Q1", query_text="What is the Q3 budget?",
    expected_fact_ids=["F1"], day_asked=3, difficulty="hard",
))
```

---

## Roadmap

- [ ] Embedding-based retrieval (add `sentence-transformers` integration)
- [ ] LLM-based judge with structured output for more accurate fact verification
- [ ] Streaming ingestion mode (simulate real-time conversation flow)
- [ ] Multi-user scenarios (agent must track who said what)
- [ ] More scenarios: medical, legal, personal assistant
- [ ] OpenTelemetry exporter for production observability
- [ ] Web UI for visual comparison of strategy performance

---

## Design Principles

1. **Ground truth by injection, not annotation.** Every scenario knows exactly which facts it contains. No manual labeling needed.

2. **Strategies are isolated.** A memory strategy only sees turns via `update()`. It doesn't know about the evaluation. This prevents overfitting.

3. **Judges are pluggable.** Keyword judge for fast iteration; LLM judge for accuracy. Swap without changing evaluation logic.

4. **Tracing is not an afterthought.** Every operation produces spans. Debugging "why did recall drop on day 5?" should take seconds, not hours.

5. **Zero external dependencies for core eval.** The keyword judge and all data structures work without API keys. You can iterate on scenario design and strategy logic entirely offline.

---

## FAQ

**Q: Does this need a real LLM?**
A: No, the core evaluation loop works without any API. LLM integration is optional — useful for LLM-based judging and embedding retrieval, but not required to run experiments.

**Q: How is this different from RAGAS?**
A: RAGAS evaluates document QA (static corpus → question → answer). memevals evaluates **temporal memory** (conversation timeline → agent state → delayed query). The key difference is the time dimension — facts injected on day 1 must survive compression and be recallable on day 5.

**Q: How is this different from LangSmith?**
A: LangSmith is a general-purpose LLM observability platform (closed-source SaaS). memevals is an open-source evaluation framework **specifically for agent memory** — it provides the benchmark scenarios and metrics that LangSmith doesn't.

**Q: Can I use this for my own agent product?**
A: Yes. Write a scenario that matches your use case, implement your memory strategy as a `BaseMemoryStrategy` subclass, and run the evaluation. The framework is MIT-licensed and dependency-light.

---

## License

MIT — use it, fork it, ship it.

---

## Citation

```bibtex
@software{memevals2026,
  author = {memevals contributors},
  title = {memevals: Benchmark Framework for Agent Long-Term Memory Evaluation},
  year = {2026},
  url = {https://github.com/YOUR_USERNAME/memevals},
}
```
