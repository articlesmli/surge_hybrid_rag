import asyncio
from unittest.mock import patch
from orchestrator import LatencyTracker

import pytest

from orchestrator import (
    AdaptiveHybridOrchestrator,
    DegradationLevel,
    RetrievalChunk,
    RetrievalFilters,
    reciprocal_rank_fusion,
)


def make_chunk(
    chunk_id: str,
    tier: str = "hot_lexical",
    score: float = 0.9,
    level: DegradationLevel = DegradationLevel.LEVEL_0_NORMAL,
) -> RetrievalChunk:
    return RetrievalChunk(
        chunk_id=chunk_id,
        text=f"Text for {chunk_id}",
        score=score,
        source_tier=tier,
        degradation_level=level,
        metadata={"ticker": "NVDA"},
    )


class FakeHotStore:
    def __init__(self, delay_s: float = 0.005, chunks: list[RetrievalChunk] | None = None) -> None:
        self.delay_s = delay_s
        self.chunks = chunks if chunks is not None else [make_chunk("hot-1", "hot_lexical", 0.95)]
        self.calls = 0

    async def search_lexical(
        self, query: str, filters: RetrievalFilters, top_k: int
    ) -> list[RetrievalChunk]:
        self.calls += 1
        if self.delay_s > 0:
            await asyncio.sleep(self.delay_s)
        return self.chunks[:top_k]


class FakeColdStore:
    def __init__(self, delay_s: float = 0.010, chunks: list[RetrievalChunk] | None = None) -> None:
        self.delay_s = delay_s
        self.chunks = chunks if chunks is not None else [make_chunk("cold-1", "cold_hybrid", 0.85)]
        self.calls = 0
        self.last_ef_search: int | None = None

    async def search_hybrid(
        self, query: str, filters: RetrievalFilters, top_k: int, ef_search: int
    ) -> list[RetrievalChunk]:
        self.calls += 1
        self.last_ef_search = ef_search
        if self.delay_s > 0:
            await asyncio.sleep(self.delay_s)
        return self.chunks[:top_k]


class FakeReranker:
    def __init__(self, delay_s: float = 0.005) -> None:
        self.delay_s = delay_s
        self.calls = 0

    async def rerank(
        self, query: str, chunks: list[RetrievalChunk], top_k: int
    ) -> list[RetrievalChunk]:
        self.calls += 1
        if self.delay_s > 0:
            await asyncio.sleep(self.delay_s)
        return chunks[:top_k]


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


async def seed_p99(orchestrator: AdaptiveHybridOrchestrator, p99_ms: float) -> None:
    """Fills the latency tracker so p99_ms() returns the target value."""
    for _ in range(100):
        await orchestrator._latency_tracker.record(p99_ms)


# --- 1. Degradation Levels LEVEL_0 through LEVEL_3 ---


@pytest.mark.parametrize(
    ("recorded_p99", "expected_level", "expect_cold_call", "expect_rerank_call", "expected_ef"),
    [
        (25.0, DegradationLevel.LEVEL_0_NORMAL, True, True, 128),
        (75.0, DegradationLevel.LEVEL_1_ELEVATED, True, False, 96),
        (120.0, DegradationLevel.LEVEL_2_HIGH_SPIKE, True, False, 32),
        (185.0, DegradationLevel.LEVEL_3_SEVERE_SURGE, False, False, None),
    ],
)
async def test_degradation_levels_from_level_0_to_level_3(
    recorded_p99: float,
    expected_level: DegradationLevel,
    expect_cold_call: bool,
    expect_rerank_call: bool,
    expected_ef: int | None,
) -> None:
    hot = FakeHotStore(delay_s=0.002)
    cold = FakeColdStore(delay_s=0.002)
    reranker = FakeReranker(delay_s=0.002)
    orch = AdaptiveHybridOrchestrator(
        hot_store=hot,
        cold_store=cold,
        reranker=reranker,
        total_budget_ms=200.0,
    )
    await seed_p99(orch, recorded_p99)

    resp = await orch.retrieve("Why is NVDA halting?", RetrievalFilters(tickers=("NVDA",)))

    assert resp.degradation_level == expected_level
    assert hot.calls == 1
    assert (cold.calls == 1) is expect_cold_call
    assert (reranker.calls == 1) is expect_rerank_call
    assert cold.last_ef_search == expected_ef
    assert all(chunk.degradation_level == expected_level for chunk in resp.chunks)

    if expected_level == DegradationLevel.LEVEL_3_SEVERE_SURGE:
        assert any("circuit-broken" in w.lower() for w in resp.warnings)


# --- 2. Timeouts (Hot Tier, Cold Tier, and Reranker) ---


async def test_cold_tier_timeout_returns_hot_chunks_with_warning() -> None:
    hot = FakeHotStore(delay_s=0.005, chunks=[make_chunk("hot-only", "hot_lexical", 0.9)])
    # LEVEL_2_HIGH_SPIKE sets cold_timeout_s = 0.040s; sleep 0.15s to force timeout
    cold = FakeColdStore(delay_s=0.150, chunks=[make_chunk("cold-slow", "cold_hybrid", 0.8)])
    orch = AdaptiveHybridOrchestrator(hot_store=hot, cold_store=cold, total_budget_ms=150.0)
    await seed_p99(orch, 120.0)

    resp = await orch.retrieve("NVDA halt news", RetrievalFilters(tickers=("NVDA",)))

    assert resp.degradation_level == DegradationLevel.LEVEL_2_HIGH_SPIKE
    assert [c.chunk_id for c in resp.chunks] == ["hot-only"]
    assert any("cold tier hybrid search timed out" in w.lower() for w in resp.warnings)


async def test_hot_tier_timeout_returns_cold_chunks_with_warning() -> None:
    # Hot timeout is min(0.045, total_budget_s * 0.5) -> 0.045s here
    hot = FakeHotStore(delay_s=0.120, chunks=[make_chunk("hot-slow", "hot_lexical", 0.9)])
    cold = FakeColdStore(delay_s=0.010, chunks=[make_chunk("cold-fast", "cold_hybrid", 0.8)])
    orch = AdaptiveHybridOrchestrator(hot_store=hot, cold_store=cold, total_budget_ms=200.0)

    resp = await orch.retrieve("NVDA halt news", RetrievalFilters(tickers=("NVDA",)))

    assert [c.chunk_id for c in resp.chunks] == ["cold-fast"]
    assert any("hot tier lexical search timed out" in w.lower() for w in resp.warnings)


async def test_reranker_timeout_falls_back_to_rrf_chunks() -> None:
    hot = FakeHotStore(delay_s=0.002, chunks=[make_chunk("c1", "hot_lexical", 0.9)])
    cold = FakeColdStore(delay_s=0.002, chunks=[make_chunk("c2", "cold_hybrid", 0.8)])
    # total_budget_ms=70 -> remaining_s is ~0.066s, rerank timeout is remaining_s * 0.8 (~0.052s)
    reranker = FakeReranker(delay_s=0.120)
    orch = AdaptiveHybridOrchestrator(
        hot_store=hot,
        cold_store=cold,
        reranker=reranker,
        total_budget_ms=70.0,
    )

    resp = await orch.retrieve("NVDA filing", RetrievalFilters(tickers=("NVDA",)), needs_rerank=True)

    assert reranker.calls == 1
    assert len(resp.chunks) == 2
    assert any("reranker skipped" in w.lower() for w in resp.warnings)


# --- 3. Reciprocal Rank Fusion (RRF) ---


def test_reciprocal_rank_fusion_merges_ranks_and_deduplicates() -> None:
    shared = make_chunk("shared", "hot_lexical", 0.5)
    hot_only = make_chunk("hot-only", "hot_lexical", 0.9)
    cold_only = make_chunk("cold-only", "cold_hybrid", 0.8)

    fused = reciprocal_rank_fusion(
        ranked_lists=[[hot_only, shared], [shared, cold_only]],
        k=60,
        top_n=3,
    )

    assert [c.chunk_id for c in fused] == ["shared", "hot-only", "cold-only"]
    expected_shared_score = round(1 / 62 + 1 / 61, 6)
    assert fused[0].score == expected_shared_score


# --- 4. Cache TTL Expiry ---


async def test_short_ttl_cache_hits_then_expires() -> None:
    clock = FakeClock(start=1000.0)
    hot = FakeHotStore(delay_s=0.0, chunks=[make_chunk("v1", "hot_lexical", 0.9)])
    cold = FakeColdStore(delay_s=0.0, chunks=[make_chunk("c1", "cold_hybrid", 0.8)])
    orch = AdaptiveHybridOrchestrator(
        hot_store=hot,
        cold_store=cold,
        total_budget_ms=200.0,
        cache_ttl_seconds=10.0,
    )
    filters = RetrievalFilters(tickers=("NVDA",))

    with patch("orchestrator.time.monotonic", side_effect=clock):
        first = await orch.retrieve("NVDA price", filters, needs_rerank=False)
        assert hot.calls == 1
        assert cold.calls == 1
        assert first.chunks[0].source_tier == "hot_lexical"

        clock.advance(5.0)
        second = await orch.retrieve("NVDA price", filters, needs_rerank=False)
        assert hot.calls == 1
        assert cold.calls == 1
        assert all(c.source_tier == "cache" for c in second.chunks)

        clock.advance(6.0)
        third = await orch.retrieve("NVDA price", filters, needs_rerank=False)
        assert hot.calls == 2
        assert cold.calls == 2
        assert third.chunks[0].source_tier == "hot_lexical"


async def replace_p99(orchestrator: AdaptiveHybridOrchestrator, p99_ms: float) -> None:
    """Replaces rolling latency samples so p99_ms() reflects the new reading."""
    orchestrator._latency_tracker = LatencyTracker()
    for _ in range(100):
        await orchestrator._latency_tracker.record(p99_ms)


async def test_hysteresis_threshold_blocks_recovery_until_below_band() -> None:
    clock = FakeClock(start=2000.0)
    orch = AdaptiveHybridOrchestrator(
        hot_store=FakeHotStore(delay_s=0.001),
        cold_store=FakeColdStore(delay_s=0.001),
        total_budget_ms=200.0,
        recovery_cooldown_seconds=10.0,
        hysteresis_ms=15.0,  # Escalate > 150ms; must drop <= 135ms to recover from L3
    )

    with patch("orchestrator.time.monotonic", side_effect=clock):
        # Trip into LEVEL_3 at t=2000.0
        await replace_p99(orch, 180.0)
        assert await orch.current_degradation_level() == DegradationLevel.LEVEL_3_SEVERE_SURGE

        # Advance past cooldown, but p99=142ms is still inside the 135..150ms hysteresis band
        clock.advance(15.0)
        await replace_p99(orch, 142.0)
        assert await orch.current_degradation_level() == DegradationLevel.LEVEL_3_SEVERE_SURGE

        # Drop below 135ms threshold (130ms) after cooldown -> steps down to LEVEL_2
        clock.advance(11.0)
        await replace_p99(orch, 130.0)
        assert await orch.current_degradation_level() == DegradationLevel.LEVEL_2_HIGH_SPIKE


async def test_recovery_cooldown_holds_level_until_elapsed() -> None:
    clock = FakeClock(start=3000.0)
    orch = AdaptiveHybridOrchestrator(
        hot_store=FakeHotStore(delay_s=0.001),
        cold_store=FakeColdStore(delay_s=0.001),
        total_budget_ms=200.0,
        recovery_cooldown_seconds=10.0,
        hysteresis_ms=15.0,
    )

    with patch("orchestrator.time.monotonic", side_effect=clock):
        # Escalate to LEVEL_3 at t=3000.0
        await replace_p99(orch, 190.0)
        assert await orch.current_degradation_level() == DegradationLevel.LEVEL_3_SEVERE_SURGE

        # Latency improves to 20ms at t=3005.0 (only 5s elapsed < 10s cooldown) -> still LEVEL_3
        clock.advance(5.0)
        await replace_p99(orch, 20.0)
        assert await orch.current_degradation_level() == DegradationLevel.LEVEL_3_SEVERE_SURGE

        # At t=3010.0 (10s elapsed >= 10s cooldown) -> recovers one step to LEVEL_2
        clock.advance(5.0)
        assert await orch.current_degradation_level() == DegradationLevel.LEVEL_2_HIGH_SPIKE


async def test_single_step_recovery_across_cooldown_windows() -> None:
    clock = FakeClock(start=4000.0)
    orch = AdaptiveHybridOrchestrator(
        hot_store=FakeHotStore(delay_s=0.001),
        cold_store=FakeColdStore(delay_s=0.001),
        total_budget_ms=200.0,
        recovery_cooldown_seconds=10.0,
        hysteresis_ms=15.0,
    )

    with patch("orchestrator.time.monotonic", side_effect=clock):
        # Enter LEVEL_3 at t=4000.0
        await replace_p99(orch, 185.0)
        assert await orch.current_degradation_level() == DegradationLevel.LEVEL_3_SEVERE_SURGE

        # Even with very low latency (10ms), each cooldown window steps up by only 1 level
        await replace_p99(orch, 10.0)

        clock.advance(10.0)  # t=4010.0 -> LEVEL_2
        assert await orch.current_degradation_level() == DegradationLevel.LEVEL_2_HIGH_SPIKE

        clock.advance(10.0)  # t=4020.0 -> LEVEL_1
        assert await orch.current_degradation_level() == DegradationLevel.LEVEL_1_ELEVATED

        clock.advance(10.0)  # t=4030.0 -> LEVEL_0
        assert await orch.current_degradation_level() == DegradationLevel.LEVEL_0_NORMAL