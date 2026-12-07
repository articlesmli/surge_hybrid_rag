import asyncio
import time
from collections import deque
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Protocol


class DegradationLevel(IntEnum):
    LEVEL_0_NORMAL = 0        # Full hybrid + cross-encoder rerank
    LEVEL_1_ELEVATED = 1      # Skip cross-encoder rerank; use RRF scores
    LEVEL_2_HIGH_SPIKE = 2    # Narrow efSearch/top_k + tight cold timeout
    LEVEL_3_SEVERE_SURGE = 3  # Circuit-break cold vector; hot + cached only


@dataclass(frozen=True)
class RetrievalFilters:
    tickers: tuple[str, ...] = ()
    doc_types: tuple[str, ...] = ()
    window_minutes: int | None = None


@dataclass(frozen=True)
class RetrievalChunk:
    chunk_id: str
    text: str
    score: float
    source_tier: str          # "hot_lexical", "cold_hybrid", "cache"
    degradation_level: DegradationLevel
    metadata: dict[str, str | int | float] = field(default_factory=dict)


@dataclass(frozen=True)
class RetrievalResponse:
    query: str
    degradation_level: DegradationLevel
    latency_ms: float
    chunks: list[RetrievalChunk]
    warnings: list[str] = field(default_factory=list)


class HotTierStore(Protocol):
    async def search_lexical(
        self,
        query: str,
        filters: RetrievalFilters,
        top_k: int,
    ) -> list[RetrievalChunk]: ...


class ColdTierStore(Protocol):
    async def search_hybrid(
        self,
        query: str,
        filters: RetrievalFilters,
        top_k: int,
        ef_search: int,
    ) -> list[RetrievalChunk]: ...


class CrossEncoderReranker(Protocol):
    async def rerank(
        self,
        query: str,
        chunks: list[RetrievalChunk],
        top_k: int,
    ) -> list[RetrievalChunk]: ...


class LatencyTracker:
    """Tracks recent retrieval latencies in ms to compute p95/p99."""

    def __init__(self, max_samples: int = 500) -> None:
        self._samples: deque[float] = deque(maxlen=max_samples)
        self._lock = asyncio.Lock()

    async def record(self, latency_ms: float) -> None:
        async with self._lock:
            self._samples.append(latency_ms)

    async def p99_ms(self) -> float:
        async with self._lock:
            if not self._samples:
                return 0.0
            ordered = sorted(self._samples)
            idx = min(len(ordered) - 1, int(0.99 * (len(ordered) - 1)))
            return ordered[idx]


class ShortTTLCache:
    """In-memory TTL cache to collapse duplicate surge queries."""

    def __init__(self, ttl_seconds: float = 15.0, max_entries: int = 2048) -> None:
        self._ttl = ttl_seconds
        self._max_entries = max_entries
        self._entries: dict[tuple, tuple[float, list[RetrievalChunk]]] = {}
        self._lock = asyncio.Lock()

    async def get(self, key: tuple) -> list[RetrievalChunk] | None:
        now = time.monotonic()
        async with self._lock:
            item = self._entries.get(key)
            if item is None:
                return None
            expires_at, chunks = item
            if now > expires_at:
                del self._entries[key]
                return None
            return chunks

    async def set(self, key: tuple, chunks: list[RetrievalChunk]) -> None:
        now = time.monotonic()
        async with self._lock:
            if len(self._entries) >= self._max_entries:
                oldest_key = next(iter(self._entries))
                del self._entries[oldest_key]
            self._entries[key] = (now + self._ttl, chunks)


def reciprocal_rank_fusion(
    ranked_lists: list[list[RetrievalChunk]],
    k: int = 60,
    top_n: int = 10,
) -> list[RetrievalChunk]:
    """Combines ranked candidate lists using Reciprocal Rank Fusion (RRF)."""
    scores: dict[str, float] = {}
    by_id: dict[str, RetrievalChunk] = {}

    for results in ranked_lists:
        for rank, chunk in enumerate(results, start=1):
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (k + rank)
            if chunk.chunk_id not in by_id:
                by_id[chunk.chunk_id] = chunk

    fused = sorted(by_id.values(), key=lambda c: scores[c.chunk_id], reverse=True)[:top_n]
    return [
        RetrievalChunk(
            chunk_id=c.chunk_id,
            text=c.text,
            score=round(scores[c.chunk_id], 6),
            source_tier=c.source_tier,
            degradation_level=c.degradation_level,
            metadata=c.metadata,
        )
        for c in fused
    ]


class AdaptiveHybridOrchestrator:
    """Coordinates hot/cold tier fan-out, timeouts, caching, and load shedding."""

    # Escalation thresholds (p99 in ms) when stepping into higher degradation
    _ESCALATE_L1_MS = 60.0
    _ESCALATE_L2_MS = 100.0
    _ESCALATE_L3_MS = 150.0

    def __init__(
        self,
        hot_store: HotTierStore,
        cold_store: ColdTierStore,
        reranker: CrossEncoderReranker | None = None,
        total_budget_ms: float = 120.0,
        cache_ttl_seconds: float = 15.0,
        recovery_cooldown_seconds: float = 10.0,
        hysteresis_ms: float = 15.0,
    ) -> None:
        self._hot_store = hot_store
        self._cold_store = cold_store
        self._reranker = reranker
        self._total_budget_s = total_budget_ms / 1000.0
        self._recovery_cooldown_s = recovery_cooldown_seconds
        self._hysteresis_ms = hysteresis_ms
        self._latency_tracker = LatencyTracker()
        self._cache = ShortTTLCache(ttl_seconds=cache_ttl_seconds)

        self._level = DegradationLevel.LEVEL_0_NORMAL
        self._last_level_change_at: float | None = None
        self._state_lock = asyncio.Lock()

    def _target_level_for_p99(self, p99: float) -> DegradationLevel:
        """Maps p99 latency to a level using hysteresis when recovering downward."""
        # Step-down (recovery) thresholds include a hysteresis margin below escalation limits
        recover_from_l3_max_ms = self._ESCALATE_L3_MS - self._hysteresis_ms
        recover_from_l2_max_ms = self._ESCALATE_L2_MS - self._hysteresis_ms
        recover_from_l1_max_ms = self._ESCALATE_L1_MS - self._hysteresis_ms

        if self._level == DegradationLevel.LEVEL_3_SEVERE_SURGE:
            if p99 > self._ESCALATE_L3_MS:
                return DegradationLevel.LEVEL_3_SEVERE_SURGE
            if p99 <= recover_from_l3_max_ms:
                return DegradationLevel.LEVEL_2_HIGH_SPIKE
            return DegradationLevel.LEVEL_3_SEVERE_SURGE

        if self._level == DegradationLevel.LEVEL_2_HIGH_SPIKE:
            if p99 > self._ESCALATE_L3_MS:
                return DegradationLevel.LEVEL_3_SEVERE_SURGE
            if p99 > self._ESCALATE_L2_MS:
                return DegradationLevel.LEVEL_2_HIGH_SPIKE
            if p99 <= recover_from_l2_max_ms:
                return DegradationLevel.LEVEL_1_ELEVATED
            return DegradationLevel.LEVEL_2_HIGH_SPIKE

        if self._level == DegradationLevel.LEVEL_1_ELEVATED:
            if p99 > self._ESCALATE_L3_MS:
                return DegradationLevel.LEVEL_3_SEVERE_SURGE
            if p99 > self._ESCALATE_L2_MS:
                return DegradationLevel.LEVEL_2_HIGH_SPIKE
            if p99 > self._ESCALATE_L1_MS:
                return DegradationLevel.LEVEL_1_ELEVATED
            if p99 <= recover_from_l1_max_ms:
                return DegradationLevel.LEVEL_0_NORMAL
            return DegradationLevel.LEVEL_1_ELEVATED

        # LEVEL_0_NORMAL
        if p99 > self._ESCALATE_L3_MS:
            return DegradationLevel.LEVEL_3_SEVERE_SURGE
        if p99 > self._ESCALATE_L2_MS:
            return DegradationLevel.LEVEL_2_HIGH_SPIKE
        if p99 > self._ESCALATE_L1_MS:
            return DegradationLevel.LEVEL_1_ELEVATED
        return DegradationLevel.LEVEL_0_NORMAL

    async def current_degradation_level(self) -> DegradationLevel:
        p99 = await self._latency_tracker.p99_ms()
        now = time.monotonic()

        async with self._state_lock:
            candidate = self._target_level_for_p99(p99)

            # Escalating (higher enum value = more degraded) happens immediately
            if candidate > self._level:
                self._level = candidate
                self._last_level_change_at = now
                return self._level

            # Recovering (lower enum value) requires cooldown since last transition
            if candidate < self._level:
                elapsed = (
                    float("inf")
                    if self._last_level_change_at is None
                    else now - self._last_level_change_at
                )
                if elapsed >= self._recovery_cooldown_s:
                    # Step up by at most one level at a time for gradual recovery
                    next_step = DegradationLevel(self._level - 1)
                    self._level = min(next_step, candidate) if candidate < next_step else next_step
                    self._last_level_change_at = now

            return self._level

    async def retrieve(
        self,
        query: str,
        filters: RetrievalFilters,
        final_top_k: int = 5,
        needs_rerank: bool = True,
    ) -> RetrievalResponse:
        start = time.monotonic()
        warnings: list[str] = []
        level = await self.current_degradation_level()

        cache_key = (query.strip().lower(), filters, final_top_k, level)
        cached = await self._cache.get(cache_key)
        if cached is not None:
            latency_ms = (time.monotonic() - start) * 1000.0
            tagged = [
                RetrievalChunk(
                    chunk_id=c.chunk_id,
                    text=c.text,
                    score=c.score,
                    source_tier="cache",
                    degradation_level=level,
                    metadata=c.metadata,
                )
                for c in cached
            ]
            return RetrievalResponse(
                query=query,
                degradation_level=level,
                latency_ms=round(latency_ms, 2),
                chunks=tagged,
                warnings=["Served from short-TTL surge cache"],
            )

        hot_top_k, cold_top_k, ef_search, cold_timeout_s, use_rerank = self._policy_for_level(
            level=level,
            final_top_k=final_top_k,
            needs_rerank=needs_rerank,
        )

        hot_task = asyncio.create_task(
            asyncio.wait_for(
                self._hot_store.search_lexical(query=query, filters=filters, top_k=hot_top_k),
                timeout=min(0.045, self._total_budget_s * 0.5),
            )
        )

        cold_task: asyncio.Task[list[RetrievalChunk]] | None = None
        if level < DegradationLevel.LEVEL_3_SEVERE_SURGE:
            cold_task = asyncio.create_task(
                asyncio.wait_for(
                    self._cold_store.search_hybrid(
                        query=query,
                        filters=filters,
                        top_k=cold_top_k,
                        ef_search=ef_search,
                    ),
                    timeout=cold_timeout_s,
                )
            )
        else:
            warnings.append("Cold vector search circuit-broken due to severe latency spike")

        hot_chunks: list[RetrievalChunk] = []
        cold_chunks: list[RetrievalChunk] = []

        try:
            hot_chunks = await hot_task
        except (asyncio.TimeoutError, TimeoutError):
            warnings.append("Hot tier lexical search timed out")
        except Exception as exc:
            warnings.append(f"Hot tier error: {type(exc).__name__}")

        if cold_task is not None:
            try:
                cold_chunks = await cold_task
            except (asyncio.TimeoutError, TimeoutError):
                warnings.append(f"Cold tier hybrid search timed out after {cold_timeout_s * 1000:.0f}ms")
            except Exception as exc:
                warnings.append(f"Cold tier error: {type(exc).__name__}")

        fused = reciprocal_rank_fusion(
            ranked_lists=[hot_chunks, cold_chunks],
            top_n=max(final_top_k * 2, 10),
        )
        tagged_fused = [
            RetrievalChunk(
                chunk_id=c.chunk_id,
                text=c.text,
                score=c.score,
                source_tier=c.source_tier,
                degradation_level=level,
                metadata=c.metadata,
            )
            for c in fused
        ]

        remaining_s = self._total_budget_s - (time.monotonic() - start)
        if use_rerank and self._reranker is not None and remaining_s > 0.025 and tagged_fused:
            try:
                final_chunks = await asyncio.wait_for(
                    self._reranker.rerank(query=query, chunks=tagged_fused, top_k=final_top_k),
                    timeout=remaining_s * 0.8,
                )
            except (asyncio.TimeoutError, TimeoutError):
                warnings.append("Cross-encoder reranker skipped due to remaining latency budget")
                final_chunks = tagged_fused[:final_top_k]
        else:
            if use_rerank and level >= DegradationLevel.LEVEL_1_ELEVATED:
                warnings.append("Cross-encoder reranker shed for latency protection")
            final_chunks = tagged_fused[:final_top_k]

        latency_ms = (time.monotonic() - start) * 1000.0
        await self._latency_tracker.record(latency_ms)

        if final_chunks:
            await self._cache.set(cache_key, final_chunks)

        return RetrievalResponse(
            query=query,
            degradation_level=level,
            latency_ms=round(latency_ms, 2),
            chunks=final_chunks,
            warnings=warnings,
        )

    @staticmethod
    def _policy_for_level(
        level: DegradationLevel,
        final_top_k: int,
        needs_rerank: bool,
    ) -> tuple[int, int, int, float, bool]:
        """Returns (hot_top_k, cold_top_k, ef_search, cold_timeout_s, use_rerank)."""
        if level == DegradationLevel.LEVEL_0_NORMAL:
            return final_top_k * 3, final_top_k * 4, 128, 0.080, needs_rerank
        if level == DegradationLevel.LEVEL_1_ELEVATED:
            return final_top_k * 3, final_top_k * 3, 96, 0.065, False
        if level == DegradationLevel.LEVEL_2_HIGH_SPIKE:
            return final_top_k * 2, max(final_top_k, 6), 32, 0.040, False
        # LEVEL_3_SEVERE_SURGE: cold tier is skipped entirely
        return final_top_k * 3, 0, 16, 0.0, False