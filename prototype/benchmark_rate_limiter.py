"""Benchmarks for rate_limiter.py. Run: python3 benchmark_rate_limiter.py

Honest scope: single-process Python numbers prove the algorithms are
cheap (O(1) per check); production 1.67M checks/s is reached by sharding
keys across nodes, each doing local checks — see OPTION3-rate-limiter.md.
"""

import time

from rate_limiter import (
    CentralLeaseStore,
    GCRALimiter,
    HierarchicalLimiter,
    KeyedGCRALimiter,
    LeasedNodeLimiter,
    SlidingWindowCounter,
    SlidingWindowLog,
    TokenBucket,
    simulate_distributed,
)

N = 1_000_000


def bench(name, fn, n=N):
    """Run one limiter benchmark and print throughput."""
    start = time.perf_counter()
    admitted = fn(n)
    elapsed = time.perf_counter() - start
    print(f"{name}: {n:,} checks in {elapsed:.2f}s "
          f"= {n / elapsed:,.0f} checks/s single-process, admitted={admitted:,}")
    return n / elapsed


def main():
    """Run the benchmark suite."""
    bucket = TokenBucket(rate_per_sec=10**9, burst=10**9)
    bench("token-bucket ", lambda n: sum(bucket.allow() for _ in range(n)))

    gcra = GCRALimiter(rate_per_sec=10**9, burst=10**9)
    bench("gcra         ", lambda n: sum(gcra.allow() for _ in range(n)))

    sliding = SlidingWindowCounter(limit=10**9, window_sec=60)
    bench("sliding-ctr  ", lambda n: sum(sliding.allow() for _ in range(n)))

    log = SlidingWindowLog(limit=10**6, window_sec=3600)
    bench("sliding-log  ", lambda n: sum(log.allow() for _ in range(n)),
          n=200_000)

    keyed = KeyedGCRALimiter(rate_per_sec=10**9, burst=10**9)
    keys = [f"client-{i}" for i in range(10_000)]
    bench("keyed-gcra   ",
          lambda n: sum(keyed.allow(keys[i % len(keys)])
                        for i in range(n)), n=200_000)

    hier = HierarchicalLimiter(
        TokenBucket(rate_per_sec=10**9, burst=10**9),
        KeyedGCRALimiter(rate_per_sec=10**9, burst=10**9))
    bench("hierarchical ",
          lambda n: sum(hier.allow(keys[i % len(keys)])
                        for i in range(n)), n=200_000)

    # Distributed simulation: 50 nodes, chunk=1000 leases.
    start = time.perf_counter()
    r = simulate_distributed(nodes=50, requests_per_node=20_000,
                             rate_per_sec=10**9, burst=10**9, chunk=1000)
    elapsed = time.perf_counter() - start
    total = 50 * 20_000
    print(f"leased x50   : {total:,} checks in {elapsed:.2f}s "
          f"= {total / elapsed:,.0f} checks/s, admitted={r.admitted:,}, "
          f"central lease calls={r.lease_calls:,} "
          f"(1 per {total // max(r.lease_calls,1):,} checks), "
          f"stranded={r.stranded:,}")

    # Rejection path: exhausted budget, 100k rejected requests must NOT
    # become 100k central calls (negative-cached retry hint).
    store = CentralLeaseStore(rate_per_sec=1, burst=10)
    node = LeasedNodeLimiter(store, chunk=10)
    sum(node.allow() for _ in range(10))
    calls_before = store.lease_calls
    rejected = sum(not node.allow() for _ in range(100_000))
    print(f"reject-path  : {rejected:,} rejections, central lease calls "
          f"during rejection={store.lease_calls - calls_before} "
          f"(negative-cached, not one per rejected request)")


if __name__ == "__main__":
    main()
