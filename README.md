# surge-rag

**Spike-resilient async hybrid RAG orchestrator** built for low-latency retrieval in financial and agentic workflows during acute market surges.

To survive extreme market surges without starving the agentic retrieval loop, `surge-rag` decouples ingestion from query execution and isolates volatile real-time data from massive historical archives—enforcing strict per-tier and end-to-end latency budgets while degrading retrieval depth with anti-flapping guardrails.

---

## Architecture Overview

```text
                    [ Real-Time Market & News Firehose ]
                                     │
                                     ▼
                       ┌───────────────────────────┐
                       │   Durable Message Bus     │ (Kafka / Redpanda)
                       │ (Partitioned by Ticker)   │
                       └─────────────┬─────────────┘
                    ┌────────────────┴────────────────┐
                    ▼ (Fast Path)                     ▼ (Async Batch Path)
     ┌─────────────────────────────┐   ┌─────────────────────────────┐
     │         HOT TIER            │   │       COLD / WARM TIER      │
     │  In-Memory Lexical + Meta   │   │  Disk/NVMe Vector + Lexical │
     │  (Last 15–60 mins of data)  │   │  (Historical Filings/News)  │
     │  - Zero heavy ANN rebuilds  │   │  - Quantized HNSW + BM25    │
     │  - Exact ticker/time index  │   │  - Micro-batched ingestion  │
     └──────────────┬──────────────┘   └──────────────┬──────────────┘
                    │                                 │
                    └────────────────┬────────────────┘
                                     ▼
                    ┌─────────────────────────────────┐
                    │    Adaptive Query Orchestrator  │
                    │  - Latency Budgets & Timeouts   │
                    │  - Hysteresis & Cooldown State  │
                    └────────────────┬────────────────┘
                                     ▼
                       [ Agentic Reasoning Loop ]

```

---

## Core Design Principles

* **Decoupled Ingestion & Storage Tiers:** Message volume can jump 10x–50x during market shocks. Buffering events via a ticker-partitioned log (e.g., Kafka/Redpanda) with micro-batched embeddings avoids synchronous HNSW write contention. Real-time data (last 15–60 minutes) stays in a fast lexical/metadata **Hot Tier**, while historical filings and news live in a quantized **Cold/Warm Tier** (BM25 + SQ8/PQ vectors) with metadata pre-filtering (`tickers`, `doc_types`, `window_minutes`).
* **Concurrent Fan-Out & Conditional Reranking:** `AdaptiveHybridOrchestrator` fans out hot lexical and cold hybrid searches concurrently under independent timeouts, fuses rankings via Reciprocal Rank Fusion (`RRF`), and runs optional cross-encoder reranking only when enabled, within budget, and not shed by degradation level.
* **Anti-Flapping Hysteresis & Cooldown:** Escalates immediately when rolling `p99` latency (`LatencyTracker`) crosses a threshold, but requires both a drop below the hysteresis margin (`hysteresis_ms`, default `15.0ms`) and a cooldown window (`recovery_cooldown_seconds`, default `10.0s`) before recovering—stepping up at most one level per cooldown interval.
* **Surge Collapse Cache & Staleness Metadata:** Collapses bursty queries via an in-memory TTL cache (`ShortTTLCache`) keyed by normalized query, `RetrievalFilters`, `final_top_k`, and `DegradationLevel`, and tags each `RetrievalChunk` with `source_tier` and `degradation_level` so downstream agents know whether historical vector context was included or circuit-broken.

---

## Degradation Policy

| Level | Escalation `p99` | Recovery Gate (`p99` + Cooldown) | Behavior | Trade-Off |
| --- | --- | --- | --- | --- |
| **`LEVEL_0_NORMAL`** | `<= 60ms` | Recovered from `LEVEL_1` | Hot lexical + Cold hybrid (`efSearch=128`) + optional cross-encoder rerank | Full semantic and lexical precision |
| **`LEVEL_1_ELEVATED`** | `> 60ms` | `<= 45ms` after cooldown | Skip cross-encoder rerank; return RRF-ranked chunks directly | Saves reranker latency; minor rank shift |
| **`LEVEL_2_HIGH_SPIKE`** | `> 100ms` | `<= 85ms` after cooldown | Narrow `efSearch=32`, cap `top_k`, enforce `40ms` cold timeout | Lower historical recall; avoids cold timeouts |
| **`LEVEL_3_SEVERE_SURGE`** | `> 150ms` | `<= 135ms` after cooldown | Circuit-break cold vector store; serve Hot Tier + short-TTL cache only | Historical deep search paused; live tier active |

---

## Quickstart

### 1. Install & Run Checks

```bash
cd ~/surge_hybrid_rag
pip install --no-build-isolation -e ".[dev]"
ruff check .
ruff format --check .
pytest -v
python -m build

```

### 2. Implement Protocols & Run Retrieval

Implement `HotTierStore` and `ColdTierStore` (and optionally `CrossEncoderReranker`):

```python
import asyncio

from orchestrator import (
    AdaptiveHybridOrchestrator,
    RetrievalChunk,
    RetrievalFilters,
)


class MyHotStore:
    async def search_lexical(
        self, query: str, filters: RetrievalFilters, top_k: int
    ) -> list[RetrievalChunk]:
        # Query your low-latency lexical/metadata hot store (e.g., last 15-60 mins)
        ...


class MyColdStore:
    async def search_hybrid(
        self, query: str, filters: RetrievalFilters, top_k: int, ef_search: int
    ) -> list[RetrievalChunk]:
        # Query your historical hybrid/vector store with metadata filters & ef_search
        ...


async def main() -> None:
    orchestrator = AdaptiveHybridOrchestrator(
        hot_store=MyHotStore(),
        cold_store=MyColdStore(),
        reranker=None,
        total_budget_ms=120.0,
        cache_ttl_seconds=15.0,
        recovery_cooldown_seconds=10.0,
        hysteresis_ms=15.0,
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

    print(
        f"Level: {response.degradation_level.name} | "
        f"Latency: {response.latency_ms}ms | "
        f"Warnings: {response.warnings}"
    )
    for chunk in response.chunks:
        print(
            f"[{chunk.source_tier} | {chunk.degradation_level.name}] {chunk.text}"
        )


if __name__ == "__main__":
    asyncio.run(main())

```

---

## Project Structure

```text
surge_hybrid_rag/
├── .github/
│   └── workflows/
│       └── ci_cd.yaml          # Ruff lint/format, pytest matrix (3.10-3.12), and build
├── tests/
│   └── test_orchestrator.py    # Async tests for degradation, timeouts, RRF, TTL cache & hysteresis
├── .gitignore
├── orchestrator.py             # AdaptiveHybridOrchestrator, LatencyTracker, ShortTTLCache, RRF
├── pyproject.toml              # Setuptools packaging, pytest-asyncio, and Ruff configuration
└── README.md

```

---

## License

MIT

