Here is a clean, concise, ready-to-paste `README.md` for **`surge-rag`**:

```markdown
# surge-rag

**Spike-resilient async hybrid RAG orchestrator** built for latency-sensitive agentic workflows during acute traffic and data surges.

`surge-rag` decouples volatile real-time data from heavy historical vector indexes, enforces strict p99 latency budgets, and automatically degrades retrieval depth rather than stalling your agent loop.

---

## Why `surge-rag`?

During market shocks or sudden traffic spikes, standard vector-only RAG pipelines suffer from index write contention, p99 latency spikes, and cascading agent timeouts. `surge-rag` addresses this with three mechanisms:

* **Hot / Cold Tier Separation:** Queries an in-memory lexical/metadata hot store (recent minutes) in parallel with a quantized historical hybrid store (BM25 + dense vectors fused via Reciprocal Rank Fusion).
* **Adaptive Degradation Ladder:** Monitors rolling p99 latency and dynamically steps down retrieval fidelity (`LEVEL_0_NORMAL` → `LEVEL_3_SEVERE_SURGE`)—shedding cross-encoder reranking, narrowing `efSearch`, or circuit-breaking cold vector search under overload.
* **Surge Collapse Caching:** Deduplicates bursty, identical queries via a short-TTL cache keyed by query, filters, and current degradation state.

---

## Degradation Policy

| Level | Trigger (`p99`) | Behavior | Trade-off |
| :--- | :--- | :--- | :--- |
| **`LEVEL_0_NORMAL`** | `< 60ms` | Hot lexical + Cold hybrid (`efSearch=128`) + Cross-encoder rerank | Maximum semantic & lexical precision |
| **`LEVEL_1_ELEVATED`** | `60–100ms` | Skip cross-encoder rerank; use RRF scores directly | Saves 30–60ms compute; minor rank shift |
| **`LEVEL_2_HIGH_SPIKE`** | `100–150ms` | Narrow `efSearch=32`, tighten `top_k`, enforce `40ms` cold timeout | Lower historical recall; zero timeouts |
| **`LEVEL_3_SEVERE_SURGE`** | `> 150ms` | Circuit-break cold vector search; serve Hot Tier + cache only | Historical archive paused; live context stays online |

---

## Quickstart

### 1. Implement Storage Adapters

Implement the `HotTierStore` and `ColdTierStore` protocols (and optionally `CrossEncoderReranker`) for your backends:

```python
from surge_rag import (
    AdaptiveHybridOrchestrator,
    DegradationLevel,
    RetrievalChunk,
    RetrievalFilters,
)


class MyHotStore:
    async def search_lexical(
        self, query: str, filters: RetrievalFilters, top_k: int
    ) -> list[RetrievalChunk]:
        # Query your in-memory / low-latency recent index
        ...


class MyColdStore:
    async def search_hybrid(
        self, query: str, filters: RetrievalFilters, top_k: int, ef_search: int
    ) -> list[RetrievalChunk]:
        # Query your historical vector + BM25 store with metadata pre-filtering
        ...

```

### 2. Run Adaptive Retrieval

```python
import asyncio

async def main() -> None:
    orchestrator = AdaptiveHybridOrchestrator(
        hot_store=MyHotStore(),
        cold_store=MyColdStore(),
        reranker=None,           # Optional CrossEncoderReranker
        total_budget_ms=120.0,   # Hard end-to-end retrieval budget
        cache_ttl_seconds=15.0,  # Short-TTL burst deduplication
    )

    filters = RetrievalFilters(
        tickers=("NVDA",),
        doc_types=("halt_notice", "8-K", "10-K"),
        window_minutes=60,
    )

    response = await orchestrator.retrieve(
        query="Why is NVDA trading halted?",
        filters=filters,
        final_top_k=5,
        needs_rerank=True,
    )

    print(f"Level: {response.degradation_level.name} | Latency: {response.latency_ms}ms")
    for chunk in response.chunks:
        print(f"[{chunk.source_tier}] {chunk.text}")

asyncio.run(main())

```

---

## Project Structure

```text
surge-rag/
├── src/
│   └── surge_rag/
│       ├── __init__.py
│       ├── orchestrator.py   # AdaptiveHybridOrchestrator, LatencyTracker, RRF
│       ├── models.py         # RetrievalFilters, RetrievalChunk, DegradationLevel
│       └── protocols.py      # HotTierStore, ColdTierStore, CrossEncoderReranker
├── tests/
│   └── test_orchestrator.py
├── pyproject.toml
└── README.md

```

---

## License

MIT

```

<ElicitationsGroup message="To finish setting up the repository:">
  <Elicitation label="Generate pyproject.toml and package files" query="Create the pyproject.toml and __init__.py files to package surge-rag cleanly for Python 3.11+."/>
  <Elicitation label="Write async pytest suite for surge-rag" query="Write a pytest-asyncio test suite for surge-rag covering normal retrieval, cold timeouts, Level 3 circuit breaking, and TTL caching."/>
</ElicitationsGroup>

```
