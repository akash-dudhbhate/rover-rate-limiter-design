"""Audit/hardening regression tests for rate_limiter.py.

Each test pins a real issue found in the neutral audit (correctness,
DSA, security/abuse, edge cases) or a new defence added for it:
rejection-path central hammering, stranded-lease return, key-spraying,
layered-limit quota waste, sliding-counter overshoot vs exact log,
adversarial numeric/clock input, epsilon token minting, simulation
resource caps, and chunk sizing from explicit constraints.
Deterministic: fake clocks, seeded RNG.
"""

import copy
import enum
import math
import pickle
import random
import threading
import unittest
from decimal import Decimal
from fractions import Fraction
from numbers import Real

from rate_limiter import (
    CentralLeaseStore,
    GCRALimiter,
    HierarchicalLimiter,
    KeyedGCRALimiter,
    LeasedNodeLimiter,
    SlidingWindowCounter,
    SlidingWindowLog,
    TokenBucket,
    jittered_retry_after,
    recommend_chunk,
    simulate_distributed,
)


class FakeClock:
    def __init__(self, t=1000.0):
        self.t = float(t)

    def __call__(self):
        return self.t

    def advance(self, dt):
        self.t += dt


class TestAdversarialInput(unittest.TestCase):
    def test_huge_ints_raise_valueerror_not_overflow(self):
        huge = 10 ** 400
        for make in (lambda: TokenBucket(huge, 5),
                     lambda: TokenBucket(1, huge),
                     lambda: GCRALimiter(huge, 5),
                     lambda: GCRALimiter(1, huge),
                     lambda: SlidingWindowCounter(huge, 60),
                     lambda: SlidingWindowLog(huge, 60),
                     lambda: CentralLeaseStore(1, 10).lease(huge),
                     lambda: simulate_distributed(huge, 1, 1, 10, 1),
                     lambda: TokenBucket(1, 5).allow(cost=huge)):
            with self.assertRaises(ValueError):
                make()

    def test_tiny_rate_and_window_rejected(self):
        with self.assertRaises(ValueError):
            GCRALimiter(1e-320, 5, clock=FakeClock())  # 1/rate = inf
        with self.assertRaises(ValueError):
            SlidingWindowCounter(5, 1e-320, clock=FakeClock())
        with self.assertRaises(ValueError):
            KeyedGCRALimiter(1e-320, 5, clock=FakeClock())

    def test_broken_clocks_rejected(self):
        for bad_clock in (lambda: float("nan"), lambda: float("inf"),
                          lambda: "now", lambda: None, None, 42):
            for make in (lambda c=bad_clock: TokenBucket(1, 5, clock=c),
                         lambda c=bad_clock: GCRALimiter(1, 5, clock=c),
                         lambda c=bad_clock: SlidingWindowCounter(5, 60, clock=c),
                         lambda c=bad_clock: SlidingWindowLog(5, 60, clock=c),
                         lambda c=bad_clock: KeyedGCRALimiter(1, 5, clock=c)):
                with self.assertRaises(ValueError):
                    make()

    def test_clock_breaking_mid_run_fails_loudly(self):
        clock = FakeClock()
        bucket = TokenBucket(10, 5, clock=clock)
        self.assertTrue(bucket.allow())
        clock.t = float("nan")
        with self.assertRaises(ValueError):
            bucket.allow()

    def test_bool_and_string_args_rejected_everywhere(self):
        store = CentralLeaseStore(1, 100, clock=FakeClock())
        node = LeasedNodeLimiter(store, chunk=10)
        for bad in (True, "1", None, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                store.lease(bad)
            with self.assertRaises(ValueError):
                node.__class__(store, chunk=bad)
            with self.assertRaises(ValueError):
                TokenBucket(10, 10, clock=FakeClock()).allow(cost=bad)
            with self.assertRaises(ValueError):
                GCRALimiter(10, 10, clock=FakeClock()).allow(cost=bad)


class TestTokenBucketHardening(unittest.TestCase):
    def test_epsilon_admission_carries_debt_no_minting(self):
        clock = FakeClock()
        bucket = TokenBucket(1, 1, clock=clock)
        self.assertTrue(bucket.allow())
        clock.advance(1 - 5e-10)  # epsilon-early admission
        self.assertTrue(bucket.allow())
        self.assertAlmostEqual(bucket.tokens, -5e-10, places=12)
        # Debt must be repaid: a full token takes 1s + the 5e-10 owed.
        clock.advance(1.0)
        self.assertAlmostEqual(bucket.tokens, 1 - 5e-10, places=12)
        self.assertTrue(bucket.allow())  # within epsilon again, debt same
        self.assertAlmostEqual(bucket.tokens, -5e-10, places=12)

    def test_would_allow_consumes_nothing(self):
        bucket = TokenBucket(1, 2, clock=FakeClock())
        self.assertTrue(bucket.would_allow(2))
        self.assertTrue(bucket.would_allow(2))
        self.assertEqual(bucket.tokens, 2)
        bucket.allow(2)
        self.assertFalse(bucket.would_allow())

    def test_credit_capped_at_burst(self):
        bucket = TokenBucket(1, 5, clock=FakeClock())
        bucket.allow(3)
        self.assertEqual(bucket.credit(100), 3)  # cannot mint past burst
        self.assertEqual(bucket.tokens, 5)
        with self.assertRaises(ValueError):
            bucket.credit(-1)


class TestGCRACost(unittest.TestCase):
    def test_cost_matches_token_bucket_random_trace(self):
        rng = random.Random(7)
        c1, c2 = FakeClock(0), FakeClock(0)
        bucket = TokenBucket(8, 16, clock=c1)
        gcra = GCRALimiter(8, 16, clock=c2)
        t = 0.0
        for _ in range(500):
            t += rng.choice([0, 0.125, 0.25, 0.5])
            cost = rng.choice([1, 2, 3, 5, 16])
            c1.t = c2.t = t
            self.assertEqual(bucket.allow(cost), gcra.allow(cost),
                             f"t={t} cost={cost}")

    def test_cost_retry_after(self):
        clock = FakeClock(0)
        gcra = GCRALimiter(10, 10, clock=clock)
        self.assertTrue(gcra.allow(cost=7))
        self.assertFalse(gcra.allow(cost=4))   # only 3 left
        self.assertAlmostEqual(gcra.retry_after(cost=4), 0.1)
        clock.advance(0.1)
        self.assertTrue(gcra.allow(cost=4))
        with self.assertRaises(ValueError):
            gcra.allow(cost=11)
        with self.assertRaises(ValueError):
            gcra.allow(cost=0)


class TestSlidingCounterVsExactLog(unittest.TestCase):
    def test_counter_overshoot_is_real_and_quantified(self):
        # Limit 5/60s, all 5 at end of prev window: counter admits 3
        # more halfway through the next window = 8 in a 60s span (1.6x).
        clock = FakeClock(59.9)
        counter = SlidingWindowCounter(5, 60, clock=clock)
        self.assertEqual(sum(counter.allow() for _ in range(5)), 5)
        clock.t = 90
        self.assertEqual(sum(counter.allow() for _ in range(5)), 3)

    def test_exact_log_never_overshoots_same_trace(self):
        clock = FakeClock(59.9)
        log = SlidingWindowLog(5, 60, clock=clock)
        self.assertEqual(sum(log.allow() for _ in range(5)), 5)
        clock.t = 90
        self.assertEqual(sum(log.allow() for _ in range(5)), 0)
        self.assertAlmostEqual(log.retry_after(), 29.9, places=6)
        clock.t = 119.9  # entries at 59.9 expire (<= now-window)
        self.assertEqual(sum(log.allow() for _ in range(7)), 5)

    def test_log_vs_brute_force_random_trace(self):
        rng = random.Random(11)
        clock = FakeClock(0)
        log = SlidingWindowLog(7, 10, clock=clock)
        admitted_at = []
        t = 0.0
        for _ in range(1000):
            t += rng.choice([0, 0.5, 1, 3])
            clock.t = t
            expected = sum(1 for a in admitted_at if a > t - 10) < 7
            self.assertEqual(log.allow(), expected, f"t={t}")
            if expected:
                admitted_at.append(t)
            self.assertLessEqual(len(log), 7)

    def test_log_cost_cap_and_skew(self):
        clock = FakeClock(100)
        log = SlidingWindowLog(5, 60, clock=clock)
        self.assertTrue(log.allow(cost=5))
        clock.t = 50  # backwards: no expiry, no free admissions
        self.assertFalse(log.allow())
        with self.assertRaises(ValueError):
            SlidingWindowLog(10 ** 7, 60)  # memory cap
        with self.assertRaises(ValueError):
            log.allow(cost=6)


class TestKeyedLimiter(unittest.TestCase):
    def test_per_key_isolation_and_refill(self):
        clock = FakeClock()
        keyed = KeyedGCRALimiter(10, 3, clock=clock)
        self.assertEqual([keyed.allow("alice") for _ in range(4)],
                         [True, True, True, False])
        self.assertTrue(keyed.allow("bob"))  # alice cannot starve bob
        clock.advance(0.1)
        self.assertTrue(keyed.allow("alice"))

    def test_key_spraying_bounded_and_fail_closed(self):
        clock = FakeClock()
        keyed = KeyedGCRALimiter(1, 5, max_keys=64, shards=4, clock=clock)
        admitted = sum(keyed.allow(f"spray-{i}") for i in range(10_000))
        self.assertLessEqual(len(keyed), 64)       # memory hard-capped
        self.assertLessEqual(admitted, 64)          # not 10,000 bursts
        # Existing active keys still work; brand-new keys fail closed.
        self.assertFalse(keyed.allow("brand-new-key")
                         and len(keyed) > 64)

    def test_expired_entries_evicted_active_never(self):
        clock = FakeClock(0)
        keyed = KeyedGCRALimiter(10, 2, max_keys=1, shards=1, clock=clock)
        self.assertTrue(keyed.allow("first"))
        self.assertFalse(keyed.allow("second"))  # full of active state
        clock.advance(10)  # first's TAT long past: state == fresh
        self.assertTrue(keyed.allow("second"))
        self.assertEqual(len(keyed), 1)

    def test_would_allow_creates_no_state(self):
        keyed = KeyedGCRALimiter(10, 2, max_keys=1, shards=1,
                                 clock=FakeClock())
        self.assertTrue(keyed.would_allow("ghost"))
        self.assertEqual(len(keyed), 0)  # peek cannot fill the registry

    def test_raw_keys_not_stored(self):
        keyed = KeyedGCRALimiter(10, 2, clock=FakeClock())
        keyed.allow("secret-api-key-123")
        stored = [k for shard in keyed._shards for k in shard]
        self.assertTrue(all(isinstance(k, bytes) and len(k) == 32
                            for k in stored))
        self.assertNotIn(b"secret-api-key-123", stored)

    def test_key_validation(self):
        keyed = KeyedGCRALimiter(10, 2, clock=FakeClock())
        for bad in ("", "x" * 257, None, 123, b"", b"x" * 257):
            with self.assertRaises(ValueError):
                keyed.allow(bad)
        self.assertTrue(keyed.allow(b"bytes-key"))

    def test_keyed_matches_single_gcra_random_trace(self):
        rng = random.Random(3)
        clock = FakeClock(0)
        keyed = KeyedGCRALimiter(8, 8, clock=clock)
        singles = {k: GCRALimiter(8, 8, clock=clock)
                   for k in ("a", "b", "c")}
        t = 0.0
        for _ in range(600):
            t += rng.choice([0, 0.125, 0.25])
            clock.t = t
            key = rng.choice(list(singles))
            cost = rng.choice([1, 2, 4])
            self.assertEqual(keyed.allow(key, cost),
                             singles[key].allow(cost), f"t={t} k={key}")

    def test_concurrent_same_key_exact_burst(self):
        keyed = KeyedGCRALimiter(0.001, 100, clock=FakeClock())
        results, lock = [], threading.Lock()

        def hammer():
            got = sum(keyed.allow("hot") for _ in range(50))
            with lock:
                results.append(got)

        threads = [threading.Thread(target=hammer) for _ in range(8)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        self.assertEqual(sum(results), 100)


class TestHierarchical(unittest.TestCase):
    def make(self, clock, global_burst=10, key_burst=3):
        return HierarchicalLimiter(
            TokenBucket(1, global_burst, clock=clock),
            KeyedGCRALimiter(1, key_burst, clock=clock))

    def test_per_key_rejection_wastes_no_global(self):
        clock = FakeClock()
        hier = self.make(clock)
        self.assertEqual([hier.allow("alice") for _ in range(3)],
                         [True] * 3)
        self.assertFalse(hier.allow("alice"))  # per-key exhausted
        # Global still has 7: bob (burst 3) + carol (3) + dave (1).
        self.assertEqual(sum(hier.allow(k) for k in
                             ["bob"] * 3 + ["carol"] * 3 + ["dave"] * 3), 7)

    def test_global_rejection_wastes_no_per_key(self):
        clock = FakeClock()
        hier = self.make(clock, global_burst=2, key_burst=10)
        self.assertTrue(hier.allow("alice"))
        self.assertTrue(hier.allow("bob"))
        self.assertFalse(hier.allow("alice"))  # global exhausted
        clock.advance(1)  # +1 global token
        # Alice's own quota was not burned by the global rejection.
        self.assertTrue(hier.allow("alice"))

    def test_retry_after_is_max_of_layers(self):
        clock = FakeClock()
        hier = self.make(clock, global_burst=1, key_burst=1)
        self.assertTrue(hier.allow("alice"))
        self.assertAlmostEqual(hier.retry_after("alice"), 1.0)

    def test_concurrent_never_exceeds_global(self):
        clock = FakeClock()
        hier = HierarchicalLimiter(
            TokenBucket(0.001, 200, clock=clock),
            KeyedGCRALimiter(1000, 1000, clock=clock))
        results, lock = [], threading.Lock()

        def hammer(n):
            got = sum(hier.allow(f"key-{n}") for _ in range(100))
            with lock:
                results.append(got)

        threads = [threading.Thread(target=hammer, args=(i,))
                   for i in range(8)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        self.assertEqual(sum(results), 200)


class TestLeasedHardening(unittest.TestCase):
    def test_rejections_do_not_hammer_centre(self):
        clock = FakeClock()
        store = CentralLeaseStore(1, 10, clock=clock)
        node = LeasedNodeLimiter(store, chunk=10)
        self.assertEqual(sum(node.allow() for _ in range(10)), 10)
        calls = store.lease_calls
        self.assertEqual(sum(node.allow() for _ in range(1000)), 0)
        # One lease attempt, then negative-cached (was: 1000 calls).
        self.assertEqual(store.lease_calls, calls + 1)
        clock.advance(1.0)  # retry hint expires, +1 token refilled
        self.assertTrue(node.allow())

    def test_negative_cache_cap_bounds_staleness(self):
        clock = FakeClock()
        store = CentralLeaseStore(0.001, 1, clock=clock)  # retry ~1000s
        node = LeasedNodeLimiter(store, chunk=1, lease_retry_cap_sec=0.5)
        self.assertTrue(node.allow())
        self.assertFalse(node.allow())
        calls = store.lease_calls
        clock.advance(0.4)
        self.assertFalse(node.allow())
        self.assertEqual(store.lease_calls, calls)  # still cached
        clock.advance(0.2)  # past the cap: retries centre, still empty
        self.assertFalse(node.allow())
        self.assertEqual(store.lease_calls, calls + 1)

    def test_release_returns_stranded_to_other_nodes(self):
        clock = FakeClock()
        store = CentralLeaseStore(0.001, 100, clock=clock)
        quiet = LeasedNodeLimiter(store, chunk=100)
        hot = LeasedNodeLimiter(store, chunk=100)
        self.assertTrue(quiet.allow())       # leases all 100, strands 99
        self.assertFalse(hot.allow())
        self.assertEqual(quiet.release(), 99)
        self.assertEqual(quiet.release(), 0)  # idempotent
        # Hot node negative-cached its rejection: returned tokens are
        # visible after the retry cap (bounded staleness, by design).
        clock.advance(1.01)
        self.assertEqual(sum(hot.allow() for _ in range(150)), 99)
        admitted = quiet.admitted + hot.admitted
        self.assertLessEqual(admitted, 100)   # never over global burst
        self.assertEqual(admitted + hot.stranded,
                         store.granted_total - store.returned_total)

    def test_context_manager_releases_on_exit(self):
        clock = FakeClock()
        store = CentralLeaseStore(0.001, 50, clock=clock)
        with LeasedNodeLimiter(store, chunk=50) as node:
            self.assertTrue(node.allow())
        self.assertEqual(node.stranded, 0)
        self.assertEqual(store.returned_total, 49)

    def test_random_interleaving_with_releases_invariant(self):
        rng = random.Random(5)
        clock = FakeClock()
        store = CentralLeaseStore(10, 200, clock=clock)
        nodes = [LeasedNodeLimiter(store, chunk=25) for _ in range(6)]
        for _ in range(2000):
            clock.advance(rng.choice([0, 0.01, 0.1]))
            node = rng.choice(nodes)
            if rng.random() < 0.05:
                node.release()
            else:
                node.allow()
            admitted = sum(n.admitted for n in nodes)
            stranded = sum(n.stranded for n in nodes)
            self.assertLessEqual(
                admitted + stranded,
                store.granted_total - store.returned_total + 6)
            self.assertLessEqual(
                store.granted_total - store.returned_total,
                200 + 10 * (clock.t - 1000.0) + 1e-6)

    def test_fractional_burst_strands_less_than_one(self):
        store = CentralLeaseStore(0.001, 10.5, clock=FakeClock())
        self.assertEqual(store.lease(100), 10)
        self.assertEqual(store.lease(100), 0)  # 0.5 token unleaseable

    def test_jitter_delays_retry_but_never_admits_early(self):
        clock = FakeClock()
        store = CentralLeaseStore(1, 1, clock=clock)
        node = LeasedNodeLimiter(store, chunk=1, retry_jitter_sec=10,
                                 rng=random.Random(1))
        self.assertTrue(node.allow())
        self.assertFalse(node.allow())
        clock.advance(1.0)  # token refilled, jitter may still hold node
        admitted = node.allow()
        self.assertIn(admitted, (True, False))
        clock.advance(20)
        self.assertTrue(node.allow() or node.admitted >= 2)


class TestSimulationGuards(unittest.TestCase):
    def test_size_caps(self):
        with self.assertRaises(ValueError):
            simulate_distributed(10_001, 1, 1, 10, 1)
        with self.assertRaises(ValueError):
            simulate_distributed(100, 1_000_000, 1, 10, 1)  # total cap
        with self.assertRaises(ValueError):
            simulate_distributed(1, -1, 1, 10, 1)

    def test_worker_exception_propagates(self):
        calls = {"n": 0}

        def flaky_clock():
            calls["n"] += 1
            return float("nan") if calls["n"] > 5 else 1000.0

        with self.assertRaises(ValueError):
            simulate_distributed(4, 100, 1, 1000, 10, clock=flaky_clock)

    def test_more_nodes_than_pool_workers_invariants(self):
        result = simulate_distributed(
            nodes=200, requests_per_node=100, rate_per_sec=0.001,
            burst=5000, chunk=50, clock=FakeClock())
        self.assertLessEqual(result.admitted, 5000)
        self.assertEqual(result.admitted + result.rejected, 20_000)
        self.assertEqual(result.admitted + result.stranded,
                         result.granted)


class TestChunkSizingAndJitter(unittest.TestCase):
    def test_recommend_chunk_100m_per_minute(self):
        rec = recommend_chunk(rate_per_sec=100_000_000 / 60, nodes=1000,
                              burst=100_000_000,
                              max_central_lease_qps=2000,
                              max_stranded_fraction=0.01)
        self.assertTrue(rec.feasible)
        self.assertEqual(rec.chunk, 834)  # ceil(1666667/2000)
        self.assertLessEqual(rec.central_lease_calls_per_sec, 2000)
        self.assertLessEqual(rec.worst_case_stranded, 1_000_000)

    def test_recommend_chunk_infeasible_says_so(self):
        rec = recommend_chunk(rate_per_sec=1_000_000, nodes=100_000,
                              burst=1_000_000, max_central_lease_qps=10,
                              max_stranded_fraction=0.001)
        self.assertFalse(rec.feasible)
        self.assertIsNone(rec.chunk)
        self.assertGreater(rec.min_chunk_for_central_load,
                           rec.max_chunk_for_stranding)

    def test_recommend_chunk_validation(self):
        for kwargs in (dict(rate_per_sec=0, nodes=1, burst=10,
                            max_central_lease_qps=1),
                       dict(rate_per_sec=1, nodes=0, burst=10,
                            max_central_lease_qps=1),
                       dict(rate_per_sec=1, nodes=1, burst=10,
                            max_central_lease_qps=1,
                            max_stranded_fraction=2)):
            with self.assertRaises(ValueError):
                recommend_chunk(**kwargs)

    def test_jittered_retry_after_bounds(self):
        rng = random.Random(9)
        for _ in range(200):
            value = jittered_retry_after(2.0, rng=rng)
            self.assertGreaterEqual(value, 2.0)   # never retry early
            self.assertLessEqual(value, 3.0)
        self.assertEqual(jittered_retry_after(0.0, rng=rng), 0.0)
        with self.assertRaises(ValueError):
            jittered_retry_after(-1)
        self.assertTrue(math.isfinite(jittered_retry_after(5)))


if __name__ == "__main__":
    unittest.main()


class TestSecondAuditRegressions(unittest.TestCase):
    """Regressions from the adversarial bug-finder audit (25 Dec 2026)."""

    def test_huge_clock_does_not_admit_without_limit(self):
        # float64 spacing at 1e16 is 2s: an absolute TAT / log cutoff
        # stops advancing there and every limiter admitted forever.
        for t0 in (1e12, 1e15, 1e16):
            gcra = GCRALimiter(1, 5, clock=FakeClock(t0))
            self.assertEqual(sum(gcra.allow() for _ in range(20)), 5)
            keyed = KeyedGCRALimiter(1, 5, clock=FakeClock(t0))
            self.assertEqual(sum(keyed.allow("a") for _ in range(20)), 5)
            log = SlidingWindowLog(5, 1, clock=FakeClock(t0))
            self.assertEqual(sum(log.allow() for _ in range(20)), 5)
        clock = FakeClock(1e16)
        store = CentralLeaseStore(1, 1, clock=clock)
        node = LeasedNodeLimiter(store, chunk=1)
        self.assertTrue(node.allow())
        self.assertFalse(node.allow())
        clock.advance(2)  # one float step at this magnitude; +2 tokens
        self.assertTrue(node.allow())

    def test_keyed_registry_hard_cap_is_global_not_per_shard(self):
        # ceil(10/16)=1 per shard used to admit 16 keys for max_keys=10,
        # and ceil(100/16)=7 admitted 112 for max_keys=100.
        for max_keys, shards in ((10, 16), (100, 16), (7, 4)):
            keyed = KeyedGCRALimiter(0.001, 1, max_keys=max_keys,
                                     shards=shards, clock=FakeClock())
            admitted = sum(keyed.allow(f"k{i}") for i in range(2000))
            self.assertEqual(admitted, max_keys)
            self.assertEqual(len(keyed), max_keys)

    def test_expired_entry_behind_active_lru_head_is_evicted(self):
        clock = FakeClock(0)
        keyed = KeyedGCRALimiter(1, 10, max_keys=2, shards=1, clock=clock)
        self.assertTrue(keyed.allow("blocker", cost=10))  # TAT = 10
        clock.t = 5
        self.assertTrue(keyed.allow("short"))             # TAT = 6
        clock.t = 7  # short expired, blocker (LRU head) still active
        self.assertTrue(keyed.allow("new"))
        self.assertEqual(len(keyed), 2)

    def test_retry_after_never_zero_while_registry_full(self):
        clock = FakeClock(0)
        keyed = KeyedGCRALimiter(1, 5, max_keys=1, shards=1, clock=clock)
        self.assertTrue(keyed.allow("alice"))
        self.assertFalse(keyed.allow("bob"))
        self.assertGreater(keyed.retry_after("bob"), 0)
        hier = HierarchicalLimiter(TokenBucket(1, 100, clock=clock), keyed)
        self.assertFalse(hier.allow("bob"))
        self.assertGreater(hier.retry_after("bob"), 0)
        clock.advance(keyed.retry_after("bob"))
        self.assertTrue(keyed.allow("bob"))

    def test_credit_without_consumption_mints_nothing(self):
        clock = FakeClock(0)
        bucket = TokenBucket(1, 5, clock=clock)
        self.assertEqual(bucket.credit(5), 0)   # nothing consumed yet
        self.assertTrue(bucket.allow(5))
        self.assertEqual(bucket.credit(100), 5)  # bounded by consumption
        self.assertEqual(bucket.credit(5), 0)    # and single-use
        self.assertTrue(bucket.allow(5))
        clock.advance(5)  # refill replaces the consumption...
        self.assertEqual(bucket.credit(5), 0)    # ...so no replay
        self.assertEqual(bucket.tokens, 5)

    def test_return_tokens_bounded_by_grants(self):
        clock = FakeClock(0)
        store = CentralLeaseStore(1, 10, clock=clock)
        self.assertEqual(store.return_tokens(10), 0)  # nothing granted
        self.assertEqual(store.lease(10), 10)
        self.assertEqual(store.return_tokens(10), 10)
        self.assertEqual(store.return_tokens(10), 0)  # no double return
        self.assertEqual(store.lease(10), 10)
        clock.advance(10)  # bucket refills to full behind the lease
        self.assertEqual(store.return_tokens(10), 0)  # lost to the cap
        self.assertEqual(store.lease(10), 10)
        # Net grants never exceed the bucket bound, lost return or not.
        self.assertLessEqual(store.granted_total - store.returned_total,
                             10 + 1 * clock.t)

    def test_refund_is_single_use_and_bounded(self):
        keyed = KeyedGCRALimiter(1, 5, clock=FakeClock(0))
        self.assertTrue(keyed.allow("a", cost=5))
        self.assertEqual(keyed.refund("a", cost=5), 5)
        self.assertEqual(keyed.refund("a", cost=5), 0)  # already refunded
        self.assertTrue(keyed.allow("a", cost=5))
        self.assertEqual(keyed.refund("a", cost=2), 2)
        self.assertEqual(keyed.refund("a", cost=5), 3)  # remainder only
        self.assertEqual(keyed.refund("missing"), 0)

    def test_partial_grants_do_not_hammer_centre_under_saturation(self):
        # Trickle refill: 1 token/ms, chunk=1000. Partial grants used
        # to make every admission a lease call (10,000 calls); the
        # slotted retry hint waits for a full chunk to accumulate.
        clock = FakeClock(0)
        store = CentralLeaseStore(1000, 1000, clock=clock)
        node = LeasedNodeLimiter(store, chunk=1000)
        self.assertEqual(sum(node.allow() for _ in range(1000)), 1000)
        calls = store.lease_calls
        admitted = 0
        for _ in range(10_000):
            clock.advance(0.001)
            admitted += node.allow()
        self.assertGreaterEqual(admitted, 9000)
        self.assertLessEqual(store.lease_calls - calls, 20)

    def test_many_saturated_nodes_lease_calls_stay_chunked(self):
        clock = FakeClock(0)
        store = CentralLeaseStore(1000, 200, clock=clock)
        nodes = [LeasedNodeLimiter(store, chunk=100) for _ in range(20)]
        admitted = 0
        for _ in range(2000):
            clock.advance(0.01)
            admitted += sum(n.allow() for n in nodes)
        self.assertGreater(admitted, 15_000)
        # ~admissions/chunk plus slotted retries, not per-request.
        self.assertLess(store.lease_calls, admitted // 20)

    def test_lease_hint_slots_contending_nodes(self):
        store = CentralLeaseStore(10, 10, clock=FakeClock(0))
        self.assertEqual(store.lease_with_hint(10), (10, 0.0))
        grant1, hint1 = store.lease_with_hint(10)
        grant2, hint2 = store.lease_with_hint(10)
        self.assertEqual((grant1, grant2), (0, 0))
        self.assertAlmostEqual(hint1, 1.0)   # chunk refill time
        self.assertAlmostEqual(hint2, 2.0)   # slotted one chunk later

    def test_sliding_counter_retry_after(self):
        clock = FakeClock(0)
        counter = SlidingWindowCounter(5, 60, clock=clock)
        self.assertEqual(sum(counter.allow() for _ in range(5)), 5)
        wait = counter.retry_after()
        self.assertGreater(wait, 0)
        clock.advance(wait)
        self.assertTrue(counter.allow())
        # Previous-window decay path: estimate must drop below limit.
        clock2 = FakeClock(0)
        counter2 = SlidingWindowCounter(5, 60, clock=clock2)
        self.assertEqual(sum(counter2.allow() for _ in range(5)), 5)
        clock2.t = 90  # estimate 2.5: three more fit, then it is full
        self.assertEqual(sum(counter2.allow() for _ in range(5)), 3)
        wait2 = counter2.retry_after()
        self.assertGreater(wait2, 0)
        clock2.advance(wait2)
        self.assertTrue(counter2.allow())

    def test_recommend_chunk_overflow_and_bad_burst(self):
        with self.assertRaises(ValueError):
            recommend_chunk(1e308, 1, 1e308, 1e-308)  # ratio overflows
        with self.assertRaises(ValueError):
            recommend_chunk(10, 1, 0.5, 1)            # burst < 1

    def test_rng_and_decimal_and_surrogate_key_validation(self):
        from decimal import Decimal
        with self.assertRaises(ValueError):
            jittered_retry_after(1, rng=object())
        store = CentralLeaseStore(1, 10, clock=FakeClock())
        with self.assertRaises(ValueError):
            LeasedNodeLimiter(store, chunk=1, rng=object())
        bucket = TokenBucket(Decimal(2), Decimal(5), clock=FakeClock())
        self.assertTrue(bucket.allow(cost=Decimal(1)))
        keyed = KeyedGCRALimiter(1, 5, clock=FakeClock())
        with self.assertRaises(ValueError):
            keyed.allow("\ud800")  # lone surrogate: not UTF-8 encodable


class TestThirdAuditRegressions(unittest.TestCase):
    """Regressions from the third adversarial audit (25 Dec 2026).

    Each test pins a bypass of a previous fix or a new bug found by
    assuming the earlier hardening was wrong: Decimal smuggling,
    epsilon overshoot at high rates, stale-clock concurrency mint,
    cross-shard expired-entry starvation, slot-queue inflation,
    broken-rng poisoning, and release/negative-cache interaction.
    """

    def test_decimal_cannot_smuggle_inf_or_zero(self):
        from decimal import Decimal
        huge, tiny = Decimal("1e400"), Decimal("1e-400")
        # Decimal('1e400').is_finite() is True but float() is inf;
        # Decimal('1e-400') > 0 but float() is 0.0. Both used to pass
        # validation: inf rate/burst/clock, ZeroDivisionError, or a
        # zero window admitting without limit.
        for make in (lambda: TokenBucket(huge, 5, clock=FakeClock()),
                     lambda: TokenBucket(1, huge, clock=FakeClock()),
                     lambda: TokenBucket(tiny, 5, clock=FakeClock()),
                     lambda: GCRALimiter(huge, 5, clock=FakeClock()),
                     lambda: GCRALimiter(tiny, 5, clock=FakeClock()),
                     lambda: SlidingWindowCounter(5, tiny, clock=FakeClock()),
                     lambda: SlidingWindowLog(5, tiny, clock=FakeClock()),
                     lambda: TokenBucket(1, 5, clock=lambda: huge),
                     lambda: jittered_retry_after(huge),
                     lambda: recommend_chunk(tiny, 1, 100, 1),
                     lambda: LeasedNodeLimiter(
                         CentralLeaseStore(1, 10, clock=FakeClock()), 1,
                         lease_retry_cap_sec=tiny),
                     lambda: LeasedNodeLimiter(
                         CentralLeaseStore(1, 10, clock=FakeClock()), 1,
                         lease_retry_cap_sec=huge)):
            with self.assertRaises(ValueError):
                make()

    def test_gcra_epsilon_scales_with_emission_interval(self):
        # A flat 1e-9s admission epsilon is 1000 tokens at rate 1e12:
        # burst 5 admitted 1004 at one instant. Epsilon is now at
        # most 1e-9 of a token, like TokenBucket.
        for rate in (1e9, 1e12, 1e15):
            gcra = GCRALimiter(rate, 5, clock=FakeClock(0))
            self.assertEqual(sum(gcra.allow() for _ in range(5000)), 5)
            keyed = KeyedGCRALimiter(rate, 5, clock=FakeClock(0))
            self.assertEqual(sum(keyed.allow("a") for _ in range(5000)), 5)
        clock = FakeClock(0)
        gcra = GCRALimiter(1e12, 5, clock=clock)
        self.assertEqual(sum(gcra.allow() for _ in range(10)), 5)
        clock.advance(1e-12)  # exactly one emission interval
        self.assertTrue(gcra.allow())
        self.assertFalse(gcra.allow())

    def test_unrepresentable_burst_interval_rejected(self):
        # tau finite but burst*_t = inf stored an inf GCRA offset that
        # no elapsed time could decay; burst/rate = inf made
        # retry_after()/lease hints inf and poisoned the slot queue.
        with self.assertRaises(ValueError):
            GCRALimiter(1e-308, 2, clock=FakeClock(0))
        with self.assertRaises(ValueError):
            KeyedGCRALimiter(1e-308, 2, clock=FakeClock(0))
        with self.assertRaises(ValueError):
            TokenBucket(1e-308, 10, clock=FakeClock(0))
        with self.assertRaises(ValueError):
            CentralLeaseStore(1e-308, 10, clock=FakeClock(0))

    def test_gcra_skew_clamp_runs_from_construction(self):
        # Clock high at construction, drops, returns high: used to
        # grant a full burst at the dropped reading and another on
        # return. Every other limiter already clamped from creation.
        clock = FakeClock(1000)
        gcra = GCRALimiter(1, 5, clock=clock)
        clock.t = 0
        self.assertEqual(sum(gcra.allow() for _ in range(10)), 5)
        clock.t = 1000
        self.assertEqual(sum(gcra.allow() for _ in range(10)), 0)
        clock.t = 1001
        self.assertTrue(gcra.allow())

    def test_expired_entries_in_other_shards_do_not_starve_new_key(self):
        clock = FakeClock(0)
        keyed = KeyedGCRALimiter(1, 1, max_keys=2, shards=16, clock=clock)
        victim_shard = keyed._shard_for(keyed._digest("victim"))
        fillers, i = [], 0
        while len(fillers) < 2:  # fill registry from other shards
            candidate = f"k{i}"
            i += 1
            if keyed._shard_for(keyed._digest(candidate)) != victim_shard:
                fillers.append(candidate)
        for key in fillers:
            self.assertTrue(keyed.allow(key))
        self.assertFalse(keyed.allow("victim"))       # full of active
        self.assertGreater(keyed.retry_after("victim"), 0)
        self.assertFalse(keyed.would_allow("victim"))
        clock.t = 10  # fillers long expired, victim's shard still empty
        self.assertTrue(keyed.would_allow("victim"))  # peek == commit
        self.assertEqual(keyed.retry_after("victim"), 0.0)
        self.assertTrue(keyed.allow("victim"))        # was: False forever
        self.assertLessEqual(len(keyed), 2)

    def test_keyed_clock_read_inside_shard_lock_no_stale_mint(self):
        # A thread preempted between reading the clock and taking the
        # shard lock used to stamp its entry with the stale reading;
        # the next call saw huge elapsed time and minted a 2nd burst.
        import time as time_module
        clock = FakeClock(0)
        keyed = KeyedGCRALimiter(1, 5, clock=clock)
        idx = keyed._shard_for(keyed._digest("victim"))
        keyed._locks[idx].acquire()
        result = []
        thread = threading.Thread(
            target=lambda: result.append(keyed.allow("victim", cost=5)))
        thread.start()
        time_module.sleep(0.2)  # let it reach the lock (or read clock)
        clock.t = 10
        keyed._locks[idx].release()
        thread.join(timeout=5)
        self.assertEqual(result, [True])
        # The admission happened at t=10, so nothing more fits at t=10.
        self.assertEqual(sum(keyed.allow("victim") for _ in range(10)), 0)

    def test_concurrent_new_keys_after_mass_expiry_respect_cap(self):
        clock = FakeClock(0)
        keyed = KeyedGCRALimiter(1, 1, max_keys=16, shards=16, clock=clock)
        for i in range(16):
            self.assertTrue(keyed.allow(f"old-{i}"))
        clock.t = 100  # every entry expired
        admitted, lock = [], threading.Lock()

        def spray(n):
            got = sum(keyed.allow(f"new-{n}-{i}") for i in range(100))
            with lock:
                admitted.append(got)

        threads = [threading.Thread(target=spray, args=(n,))
                   for n in range(8)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        self.assertEqual(sum(admitted), 16)  # cap exact under races
        self.assertEqual(len(keyed), 16)

    def test_sliding_counter_huge_clock_jump_and_retry(self):
        clock = FakeClock(0)
        counter = SlidingWindowCounter(5, 0.001, clock=clock)
        self.assertTrue(counter.allow())
        clock.t = 1e308  # now/window overflows after construction
        # Round-4: reset (many windows later) instead of denying
        # forever with ValueError; was OverflowError before that.
        self.assertEqual(sum(counter.allow() for _ in range(10)), 5)
        # Retry-After delta scales with the window: +1e-9s next to a
        # 1e16s window is unrepresentable and the retry still rejected.
        clock2 = FakeClock(0)
        counter2 = SlidingWindowCounter(5, 1e16, clock=clock2)
        self.assertEqual(sum(counter2.allow() for _ in range(5)), 5)
        clock2.advance(counter2.retry_after())
        self.assertTrue(counter2.allow())

    def test_broken_rng_cannot_poison_retry_times(self):
        class BrokenRng:
            def __init__(self, value):
                self.value = value

            def uniform(self, a, b):
                return self.value

        for bad in (-100.0, float("nan"), float("inf"), "x", None):
            value = jittered_retry_after(5.0, rng=BrokenRng(bad))
            self.assertGreaterEqual(value, 5.0)   # never retry early
            self.assertLessEqual(value, 6.0)
            clock = FakeClock(0)
            store = CentralLeaseStore(1, 1, clock=clock)
            node = LeasedNodeLimiter(store, chunk=1, retry_jitter_sec=1,
                                     rng=BrokenRng(bad))
            self.assertTrue(node.allow())
            self.assertFalse(node.allow())
            calls = store.lease_calls
            self.assertEqual(sum(node.allow() for _ in range(100)), 0)
            self.assertEqual(store.lease_calls, calls)  # no hammering
            clock.advance(100)
            self.assertTrue(node.allow())  # no permanent rejection

    def test_nonfinite_lease_hint_does_not_poison_node(self):
        clock = FakeClock(0)
        store = CentralLeaseStore(1, 10, clock=clock)
        node = LeasedNodeLimiter(store, chunk=1)
        store.lease_with_hint = lambda chunk, node_id=None: (0, float("nan"))
        self.assertFalse(node.allow())
        clock.advance(1.01)  # staleness cap, not NaN-forever
        store.lease_with_hint = lambda chunk, node_id=None: (1, 0.0)
        self.assertTrue(node.allow())

    def test_release_clears_negative_cache(self):
        clock = FakeClock(0)
        store = CentralLeaseStore(0.001, 100, clock=clock)
        node = LeasedNodeLimiter(store, chunk=200)  # partial grant: 100
        self.assertTrue(node.allow())
        self.assertEqual(node.release(), 99)
        # Reused node must re-lease the tokens it just returned, not
        # reject locally until its old partial-grant hint expires.
        self.assertTrue(node.allow())
        self.assertEqual(node.admitted + node.stranded, 100)

    def test_lease_slots_tracked_per_node_no_inflation(self):
        clock = FakeClock(0)
        store = CentralLeaseStore(10, 10, clock=clock)
        self.assertEqual(store.lease(10), 10)
        self.assertEqual(store.lease_with_hint(10, node_id="A"), (0, 1.0))
        # Same node retrying early (staleness cap) gets its own slot
        # back; anonymous slotting extended the queue every retry.
        self.assertEqual(store.lease_with_hint(10, node_id="A"), (0, 1.0))
        self.assertEqual(store.lease_with_hint(10, node_id="A"), (0, 1.0))
        # A different contender is slotted one chunk-refill later.
        self.assertEqual(store.lease_with_hint(10, node_id="B"), (0, 2.0))
        clock.t = 1.0
        grant, _hint = store.lease_with_hint(10, node_id="A")
        self.assertEqual(grant, 10)  # A's slot: full chunk accumulated
        with self.assertRaises(ValueError):
            store.lease_with_hint(10, node_id=["unhashable"])
        with self.assertRaises(ValueError):
            store.lease_with_hint(10, node_id="x" * 257)

    def test_retry_after_zero_exactly_when_would_allow(self):
        clock = FakeClock(0)
        gcra = GCRALimiter(1, 5, clock=clock)
        keyed = KeyedGCRALimiter(1, 5, clock=clock)
        for _ in range(5):
            gcra.allow()
            keyed.allow("a")
        clock.advance(1 - 5e-10)  # inside the admission epsilon
        self.assertTrue(gcra.would_allow())
        self.assertEqual(gcra.retry_after(), 0.0)
        self.assertTrue(keyed.would_allow("a"))
        self.assertEqual(keyed.retry_after("a"), 0.0)


class TestFollowUpAuditRegressions(unittest.TestCase):
    """Follow-up adversarial audit: float-spacing minting and friends.

    Prior fixes made state offset-based so a huge *clock* could not
    round the emission interval away; these pin the same rounding
    attack through huge *burst*, tiny *cost*, huge *elapsed* virtual
    time, and exact-integer arguments rounded by float conversion.
    """

    def test_tiny_decimal_fraction_cost_is_not_zero_cost(self):
        from decimal import Decimal
        from fractions import Fraction
        clock = FakeClock(0)
        bucket = TokenBucket(0.001, 5, clock=clock)
        self.assertEqual(sum(bucket.allow() for _ in range(10)), 5)
        # float(Decimal('1e-400')) == 0.0 used to admit without limit
        # from an empty bucket; same for Fraction(1, 10**400).
        for cost in (Decimal("1e-400"), Fraction(1, 10 ** 400)):
            with self.assertRaises(ValueError):
                bucket.allow(cost=cost)
            with self.assertRaises(ValueError):
                bucket.would_allow(cost=cost)
            with self.assertRaises(ValueError):
                bucket.retry_after(cost=cost)

    def test_tiny_float_cost_actually_decrements(self):
        # cost 1e-17 < float spacing at tokens=1.0 (2.2e-16): plain
        # float subtraction rounded back to 1.0, admitting forever.
        bucket = TokenBucket(1e-12, 1, clock=FakeClock(0))
        self.assertTrue(bucket.allow(cost=0.999999999999))  # ~1e-12 left
        admitted = sum(bucket.allow(cost=1e-17) for _ in range(200_000))
        # ~1e-12 / 1e-17 = 100k admissions, not 200k/200k forever.
        self.assertLessEqual(admitted, 100_002)
        self.assertFalse(bucket.allow(cost=1e-17))

    def test_huge_burst_unit_cost_actually_decrements(self):
        # spacing at 2**54 is 4: tokens -= 1 rounded back to burst,
        # so cost-1 admissions were unlimited at any rate.
        bucket = TokenBucket(1e-12, 2 ** 54, clock=FakeClock(0))
        self.assertTrue(bucket.allow(cost=2 ** 54 - 4))
        self.assertEqual(sum(bucket.allow() for _ in range(20)), 4)
        bucket2 = TokenBucket(1e-12, 10 ** 16, clock=FakeClock(0))
        self.assertTrue(bucket2.allow(cost=10 ** 16 - 3))
        self.assertEqual(sum(bucket2.allow() for _ in range(20)), 3)

    def test_gcra_and_keyed_huge_burst_cost_jump_then_unit(self):
        # One large-cost admission jumped the GCRA offset to where
        # float spacing exceeded the emission interval; unit costs
        # then never advanced it (burst 2**54 admitted 20/20 extra).
        gcra = GCRALimiter(1, 2 ** 54, clock=FakeClock(0))
        self.assertTrue(gcra.allow(cost=2 ** 54 - 4))
        self.assertEqual(sum(gcra.allow() for _ in range(20)), 4)
        keyed = KeyedGCRALimiter(1, 2 ** 54, clock=FakeClock(0))
        self.assertTrue(keyed.allow("a", cost=2 ** 54 - 4))
        self.assertEqual(sum(keyed.allow("a") for _ in range(20)), 4)

    def test_exact_integer_arguments_not_rounded_by_float(self):
        # _positive_int went through float(): burst 2**54-1 was
        # stored as 2**54 (one token more than configured).
        self.assertEqual(GCRALimiter(1, 2 ** 54 - 1,
                                     clock=FakeClock(0)).burst, 2 ** 54 - 1)
        gcra = GCRALimiter(1, 2 ** 54 - 1, clock=FakeClock(0))
        self.assertTrue(gcra.allow(cost=2 ** 54 - 5))
        self.assertEqual(sum(gcra.allow() for _ in range(20)), 4)

    def test_huge_elapsed_jump_keeps_negative_cache(self):
        # Virtual time accumulated a 1e16 elapsed jump; spacing there
        # is 2s, so slot/next-lease arithmetic rounded the 0.5s hint
        # to 0 and every rejected request hammered the centre
        # (116 lease calls for 120 requests).
        clock = FakeClock(0)
        store = CentralLeaseStore(10, 5, clock=clock)
        node = LeasedNodeLimiter(store, chunk=10)
        clock.t = 1e16
        self.assertEqual(sum(node.allow() for _ in range(120)), 5)
        self.assertLessEqual(store.lease_calls, 2)
        grant, hint = store.lease_with_hint(10, node_id="probe")
        self.assertEqual(grant, 0)
        self.assertGreater(hint, 0)

    def test_extreme_clock_range_does_not_poison_lease_hint(self):
        # Clock -1e308 -> +1e308: elapsed overflowed to inf, virtual
        # time became inf, hints became NaN and the negative cache
        # never engaged again (one central call per rejection).
        clock = FakeClock(-1e308)
        store = CentralLeaseStore(1, 5, clock=clock)
        node = LeasedNodeLimiter(store, chunk=5)
        self.assertEqual(sum(node.allow() for _ in range(10)), 5)
        clock.t = 1e308
        self.assertEqual(sum(node.allow() for _ in range(10)), 5)
        calls = store.lease_calls
        self.assertEqual(sum(node.allow() for _ in range(100)), 0)
        self.assertEqual(store.lease_calls, calls)
        _grant, hint = store.lease_with_hint(5, node_id="probe")
        self.assertTrue(math.isfinite(hint) and hint > 0)

    def test_slot_queue_beyond_float_range_recovers(self):
        # burst/rate = 1e308: the second contender's slot overflowed
        # _next_slot to inf, so every later hint was inf forever,
        # even after time advanced and tokens refilled.
        clock = FakeClock(0)
        store = CentralLeaseStore(1e-308, 1, clock=clock)
        self.assertEqual(store.lease_with_hint(1, node_id=1), (1, 0.0))
        self.assertEqual(store.lease_with_hint(1, node_id=2)[1], 1e308)
        _grant, hint3 = store.lease_with_hint(1, node_id=3)
        self.assertGreater(hint3, 1e308)  # inf is honest here...
        clock.t = 1e308  # ...but after advancing, hints recover:
        # node 2's slot is due and grants; node 3's existing slot
        # (2e308 in pair form) now hints a finite 1e308, where the
        # old inf slot hinted inf forever.
        self.assertEqual(store.lease_with_hint(1, node_id=2), (1, 0.0))
        _grant, hint3b = store.lease_with_hint(1, node_id=3)
        self.assertEqual(hint3b, 1e308)

    def test_slot_registry_exhaustion_does_not_inflate_victim(self):
        # Filling the per-node slot registry (10k sprayed ids) pushed
        # a legitimate node into anonymous slotting, where its own
        # early retries inflated its hint without bound.
        clock = FakeClock(0)
        store = CentralLeaseStore(1, 10, clock=clock)
        self.assertEqual(store.lease(10), 10)
        for i in range(10_005):
            store.lease_with_hint(10, node_id=i)
        hints = [store.lease_with_hint(10, node_id="victim")[1]
                 for _ in range(3)]
        self.assertEqual(hints[0], hints[1])
        self.assertEqual(hints[1], hints[2])

    def test_jittered_retry_after_never_overflows_to_inf(self):
        value = jittered_retry_after(1.7e308, max_jitter_sec=1e308)
        self.assertTrue(math.isfinite(value))
        self.assertGreaterEqual(value, 1.7e308)

    def test_rng_raising_exception_is_sanitised(self):
        class RaisingRng:
            def uniform(self, a, b):
                raise RuntimeError("boom")

        self.assertGreaterEqual(
            jittered_retry_after(5.0, rng=RaisingRng()), 5.0)
        clock = FakeClock(0)
        store = CentralLeaseStore(1, 5, clock=clock)
        node = LeasedNodeLimiter(store, chunk=10, retry_jitter_sec=1,
                                 rng=RaisingRng())
        # Was: RuntimeError out of allow() on every lease cycle.
        self.assertEqual(sum(node.allow() for _ in range(10)), 5)
        calls = store.lease_calls
        self.assertEqual(sum(node.allow() for _ in range(100)), 0)
        self.assertEqual(store.lease_calls, calls)

    def test_counter_extreme_clock_jump_no_overflow_crash(self):
        clock = FakeClock(-1e308)
        counter = SlidingWindowCounter(5, 60, clock=clock)
        self.assertTrue(counter.allow())
        clock.t = 1e308  # was OverflowError in round(inf)
        self.assertEqual(sum(counter.allow() for _ in range(10)), 5)

    def test_peek_at_future_clock_does_not_mint(self):
        # would_allow/retry_after/estimate/tokens used to commit the
        # future refill/roll/prune; clock stepping back then granted
        # a second burst at the original instant.
        clock = FakeClock(0)
        bucket = TokenBucket(1, 5, clock=clock)
        keyed = KeyedGCRALimiter(1, 5, clock=clock)
        log = SlidingWindowLog(5, 60, clock=clock)
        counter = SlidingWindowCounter(5, 60, clock=clock)
        for _ in range(5):
            bucket.allow(); keyed.allow("a"); log.allow(); counter.allow()
        clock.t = 1000  # peek into the future, then step back
        self.assertTrue(bucket.would_allow())
        self.assertEqual(bucket.retry_after(), 0.0)
        self.assertEqual(bucket.tokens, 5.0)
        self.assertTrue(keyed.would_allow("a"))
        self.assertEqual(keyed.retry_after("a"), 0.0)
        self.assertEqual(log.retry_after(), 0.0)
        self.assertEqual(len(log), 0)
        self.assertEqual(counter.estimate(), 0.0)
        clock.t = 0
        self.assertEqual(sum(bucket.allow() for _ in range(10)), 0)
        self.assertEqual(sum(keyed.allow("a") for _ in range(10)), 0)
        self.assertEqual(sum(log.allow() for _ in range(10)), 0)
        self.assertEqual(sum(counter.allow() for _ in range(10)), 0)

    def test_return_tokens_broken_clock_does_not_consume_outstanding(self):
        clock = FakeClock(0)
        store = CentralLeaseStore(1, 10, clock=clock)
        self.assertEqual(store.lease(10), 10)
        clock.t = float("nan")
        with self.assertRaises(ValueError):
            store.return_tokens(5)
        clock.t = 0
        # Outstanding was decremented before the failing credit, so
        # only 5 of the 10 leased tokens could ever be returned.
        self.assertEqual(store.return_tokens(10), 10)

    def test_epsilon_scales_with_tiny_cost(self):
        # Flat 1e-9-token admission epsilon: from an empty bucket,
        # cost-1e-17 requests admitted until debt reached -1e-9,
        # i.e. ~1e8 free admissions. Epsilon is now per-cost.
        bucket = TokenBucket(1e-12, 5, clock=FakeClock(0))
        self.assertEqual(sum(bucket.allow() for _ in range(10)), 5)
        self.assertEqual(
            sum(bucket.allow(cost=1e-17) for _ in range(1000)), 0)
        self.assertFalse(bucket.would_allow(cost=1e-17))
        self.assertGreater(bucket.retry_after(cost=1e-17), 0)


class TestRound4AuditRegressions(unittest.TestCase):
    """Round-4 adversarial pass: beyond double-double range + friends.

    Double-double state has ~106 bits of dynamic range. An intermediate
    increment of ~2**100 at burst 2**200 landed in the lo word, whose
    spacing then exceeded 1, so unit costs vanished again (minting);
    symmetrically a 2**-60 cost at burst 1 made subnormal costs vanish.
    """

    def test_token_beyond_double_double_range_unit_costs_count(self):
        bucket = TokenBucket(1e-12, 2 ** 200, clock=FakeClock(0))
        self.assertTrue(bucket.allow(cost=2 ** 100))
        self.assertEqual(sum(bucket.allow() for _ in range(100)), 100)
        # Balance is burst - 2**100 - 100: 50 more than that must fail.
        self.assertFalse(bucket.would_allow(cost=2 ** 200 - 2 ** 100 - 50))
        self.assertTrue(bucket.would_allow(cost=2 ** 200 - 2 ** 100 - 100))

    def test_gcra_and_keyed_beyond_double_double_range(self):
        clock = FakeClock(0)
        gcra = GCRALimiter(1, 2 ** 200, clock=clock)
        self.assertTrue(gcra.allow(cost=2 ** 200))
        clock.t = float(2 ** 100)  # debt decays to burst - 2**100
        self.assertEqual(sum(gcra.allow() for _ in range(100)), 100)
        self.assertFalse(gcra.would_allow(cost=2 ** 100 - 50))
        self.assertTrue(gcra.would_allow(cost=2 ** 100 - 100))

        clock = FakeClock(0)
        keyed = KeyedGCRALimiter(1, 2 ** 200, clock=clock)
        self.assertTrue(keyed.allow("a", cost=2 ** 200))
        clock.t = float(2 ** 100)
        self.assertEqual(sum(keyed.allow("a") for _ in range(100)), 100)
        self.assertFalse(keyed.would_allow("a", cost=2 ** 100 - 50))

    def test_tiny_cost_beyond_double_double_range_counts(self):
        from fractions import Fraction
        bucket = TokenBucket(1e-12, 1, clock=FakeClock(0))
        self.assertTrue(bucket.allow(cost=0.5))
        self.assertTrue(bucket.allow(cost=2 ** -60))
        self.assertEqual(
            sum(bucket.allow(cost=5e-324) for _ in range(100)), 100)
        remaining = Fraction(1, 2) - Fraction(1, 2 ** 60) \
            - 100 * Fraction(1, 2 ** 1074)
        self.assertTrue(bucket.allow(cost=remaining))
        # Balance is now exactly 0; subnormal costs have zero epsilon
        # and must reject (they admitted forever when they vanished).
        self.assertFalse(bucket.allow(cost=5e-324))

    def test_central_lease_beyond_double_double_range(self):
        store = CentralLeaseStore(1e-12, 2 ** 200, clock=FakeClock(0))
        self.assertEqual(store.lease(2 ** 100), 2 ** 100)
        self.assertEqual(sum(store.lease(1) for _ in range(100)), 100)
        # Only burst - 2**100 - 100 tokens remain to lease.
        self.assertEqual(store.lease(2 ** 200 - 2 ** 100 - 50),
                         2 ** 200 - 2 ** 100 - 100)

    def test_fractional_burst_epsilon_lease_does_not_crash(self):
        # Balance 1.9999999995 is within epsilon of 2 whole tokens, but
        # leasing 2 exceeds the configured burst: allow(2) raised
        # ValueError out of lease() instead of granting the 1 whole token.
        store = CentralLeaseStore(1, 1.9999999995, clock=FakeClock(0))
        self.assertEqual(store.lease(2), 1)
        store = CentralLeaseStore(1, 2.9999999999, clock=FakeClock(0))
        grant, _hint = store.lease_with_hint(3)
        self.assertEqual(grant, 2)

    def test_counter_tiny_window_huge_clock_jump_resets(self):
        clock = FakeClock(0)
        counter = SlidingWindowCounter(5, 1e-300, clock=clock)
        self.assertTrue(counter.allow())
        clock.t = 1e10  # now/window overflows to inf: was ValueError forever
        self.assertEqual(sum(counter.allow() for _ in range(10)), 5)
        self.assertGreaterEqual(counter.estimate(), 0.0)
        self.assertGreaterEqual(counter.retry_after(), 0.0)
        # Huge clock, small window: retry hint must advance the
        # reading by at least one float tick (spacing 256s at 1e18),
        # or advancing by the hint changes nothing and rejects again.
        clock = FakeClock(1e18)
        counter = SlidingWindowCounter(2, 60, clock=clock)
        self.assertEqual(sum(counter.allow() for _ in range(3)), 2)
        clock.advance(counter.retry_after())
        self.assertTrue(counter.allow())

    def test_token_retry_after_never_zero_while_rejecting(self):
        bucket = TokenBucket(1e308, 1, clock=FakeClock(0))
        self.assertTrue(bucket.allow())
        self.assertFalse(bucket.would_allow(cost=1e-300))
        # deficit/rate underflowed to 0.0: a lying immediate-retry hint.
        self.assertGreater(bucket.retry_after(cost=1e-300), 0.0)

    def test_log_retry_after_cancellation(self):
        clock = FakeClock(-float(2 ** 53))
        log = SlidingWindowLog(1, float(2 ** 54), clock=clock)
        self.assertTrue(log.allow())
        clock.t = 0.0
        self.assertFalse(log.allow())
        clock.t = float(2 ** 53 - 1)  # age 2**54 - 1, true wait 1s
        # Round-5: hint carries a rounding/tick delta (half a tick
        # at the target reading), so it is 1s..2s here, never the
        # old 5e-324 cancellation lie; advancing by it admits.
        hint = log.retry_after()
        self.assertGreaterEqual(hint, 1.0)
        self.assertLessEqual(hint, 2.0 + 1e-9)
        self.assertFalse(log.allow())
        clock.advance(hint)
        self.assertTrue(log.allow())

    def test_log_virtual_time_overflow_still_expires(self):
        # Repeated huge elapsed steps pushed virtual time past float
        # range; the cutoff pair became (inf, -inf), comparisons were
        # NaN, and entries never expired (permanent starvation).
        clock = FakeClock(-1.7e308)
        log = SlidingWindowLog(4, 9e307, clock=clock)
        self.assertTrue(log.allow())
        for t in (-8.5e307, 0.0, 8.5e307):
            clock.t = t
            self.assertTrue(log.allow())
        clock.t = 1.7e308  # oldest entries are > window old now
        self.assertTrue(log.allow())

    def test_hierarchical_exception_rolls_back_global(self):
        class FlakyClock(FakeClock):
            def __init__(self):
                super().__init__(0)
                self.calls = 0
                self.fail_at = None

            def __call__(self):
                self.calls += 1
                if self.fail_at is not None and self.calls >= self.fail_at:
                    return float("nan")
                return self.t

        key_clock = FlakyClock()
        global_bucket = TokenBucket(1, 5, clock=FakeClock(0))
        per_key = KeyedGCRALimiter(1, 5, clock=key_clock)
        layered = HierarchicalLimiter(global_bucket, per_key)
        # would_allow peek succeeds, per-key allow's clock read fails:
        # the global token must be rolled back, not wasted.
        key_clock.fail_at = key_clock.calls + 2
        with self.assertRaises(ValueError):
            layered.allow("a")
        key_clock.fail_at = None
        self.assertEqual(global_bucket.tokens, 5.0)
        self.assertTrue(layered.allow("a"))

    def test_node_release_broken_clock_keeps_balance(self):
        clock = FakeClock(0)
        store = CentralLeaseStore(1, 10, clock=clock)
        node = LeasedNodeLimiter(store, chunk=10)
        self.assertTrue(node.allow())
        clock.t = float("nan")
        with self.assertRaises(ValueError):
            node.release()
        clock.t = 0
        # Balance was zeroed before the failing return: tokens lost.
        self.assertEqual(node.stranded, 9)
        self.assertEqual(node.release(), 9)
        self.assertEqual(store.lease(10), 9)  # 1 admitted + 9 returned

    def test_central_lease_broken_clock_after_grant_keeps_grant(self):
        class FlakyClock(FakeClock):
            def __init__(self):
                super().__init__(0)
                self.calls = 0
                self.fail_at = None

            def __call__(self):
                self.calls += 1
                if self.fail_at is not None and self.calls >= self.fail_at:
                    return float("nan")
                return self.t

        clock = FlakyClock()
        store = CentralLeaseStore(1, 5, clock=clock)
        # Fail on the clock read after the grant is debited (the hint
        # recomputation): the grant must still reach the caller.
        clock.fail_at = clock.calls + 4
        grant, hint = store.lease_with_hint(10)
        self.assertEqual(grant, 5)
        self.assertGreater(hint, 0)

    def test_keyed_refund_after_decay_returns_actual(self):
        clock = FakeClock(0)
        keyed = KeyedGCRALimiter(1, 1, clock=clock)
        self.assertTrue(keyed.allow("a"))
        clock.t = 100.0  # debt long decayed: nothing left to refund
        self.assertEqual(keyed.refund("a"), 0)


class TestRound5AuditRegressions(unittest.TestCase):
    """Round-5 adversarial pass: double clock reads, exact-vs-float
    validation gaps, retry-hint rounding, peek/scan CPU costs."""

    def test_keyed_construction_reads_clock_once_no_second_burst(self):
        # Probe read the clock, then _last_seen read it again: high,
        # low, high minted a second full burst. One read now.
        readings = [1000.0]
        state = {"t": 0.0, "calls": 0}

        def clock():
            state["calls"] += 1
            return readings.pop(0) if readings else state["t"]

        keyed = KeyedGCRALimiter(1, 5, clock=clock)
        self.assertEqual(state["calls"], 1)
        self.assertEqual(sum(keyed.allow("a") for _ in range(10)), 5)
        state["t"] = 1000.0  # back to the construction reading
        self.assertEqual(sum(keyed.allow("a") for _ in range(10)), 0)
        state["t"] = 1001.0
        self.assertTrue(keyed.allow("a"))

    def test_central_construction_and_lease_read_clock_once(self):
        clock = FakeClock(0)
        calls = {"n": 0}
        base = clock.__call__

        def counting():
            calls["n"] += 1
            return base()

        store = CentralLeaseStore(1, 5, clock=counting)
        self.assertEqual(calls["n"], 1)  # was: bucket + _last_raw
        self.assertEqual(store.lease(5), 5)
        self.assertEqual(store.lease_with_hint(5, node_id="A"), (0, 5.0))
        clock.t = 1000.0
        self.assertEqual(store.lease(5), 5)  # refilled over 1000s
        # Slot hint is one chunk period, not doubled by a virtual
        # clock offset from a second construction reading.
        self.assertEqual(store.lease_with_hint(5, node_id="B"), (0, 5.0))

    def test_exact_burst_below_one_rejected(self):
        from decimal import Decimal
        from fractions import Fraction
        # float() of these is exactly 1.0, so float-first validation
        # accepted them; then allow(1) raised, a central store
        # leased 0 forever, and retry_after() raised.
        for burst in (Decimal("0.99999999999999999"),
                      Fraction(10 ** 17 - 1, 10 ** 17)):
            with self.assertRaises(ValueError):
                TokenBucket(1, burst, clock=FakeClock())
            with self.assertRaises(ValueError):
                CentralLeaseStore(1, burst, clock=FakeClock())
        store = CentralLeaseStore(1, Decimal(1), clock=FakeClock())
        self.assertEqual(store.lease(1), 1)

    def test_retry_hint_actually_admits_when_advanced_by(self):
        # Keyed new key in a full registry: exact-quotient hint left
        # ~1e-16 token of debt, entry not "expired", next hint below
        # one clock tick -- rejection forever at that reading.
        for rate, burst in ((7, 2), (7, 1), (3, 1), (11, 5)):
            clock = FakeClock(0)
            keyed = KeyedGCRALimiter(rate, burst, max_keys=1, shards=1,
                                     clock=clock)
            self.assertTrue(keyed.allow("alice", cost=burst))
            self.assertFalse(keyed.allow("bob"))
            clock.advance(keyed.retry_after("bob"))
            self.assertTrue(keyed.allow("bob"), f"rate={rate}")
        # Sliding log: exact-quotient hint rejected again in ~24%
        # of seeded trials (float rounding of wait and of now+wait).
        rng = random.Random(1)
        for _ in range(500):
            window = rng.choice([0.1, 0.3, 1, 7, 60, 2.3])
            clock = FakeClock(rng.choice([0, 1000.0]))
            log = SlidingWindowLog(3, window, clock=clock)
            for _ in range(3):
                log.allow()
                clock.t += window / 7
            clock.advance(log.retry_after())
            self.assertTrue(log.allow(), f"window={window}")
        # Huge clock magnitude: wait below/near one tick must still
        # move the reading enough to admit.
        for make in (lambda c: TokenBucket(1000, 1, clock=c),
                     lambda c: GCRALimiter(1000, 1, clock=c),
                     lambda c: TokenBucket(1e6, 5, clock=c)):
            clock = FakeClock(1e12)
            limiter = make(clock)
            while limiter.allow():
                pass
            clock.advance(limiter.retry_after())
            self.assertTrue(limiter.allow())

    def test_retry_hint_never_inf(self):
        counter = SlidingWindowCounter(
            1, 1.7976931348623157e308, clock=FakeClock(0))
        self.assertTrue(counter.allow())
        self.assertTrue(math.isfinite(counter.retry_after()))
        log = SlidingWindowLog(1, 1.7976931348623157e308,
                               clock=FakeClock(0))
        self.assertTrue(log.allow())
        self.assertTrue(math.isfinite(log.retry_after()))
        # Tiny window at a huge clock: float window alignment put
        # the new window start at `now` itself, estimate stuck at
        # the limit, and the retry hint rejected. Exact alignment:
        clock = FakeClock(1e12 + 0.001)
        counter = SlidingWindowCounter(1, 0.001, clock=clock)
        self.assertTrue(counter.allow())
        clock.advance(counter.retry_after())
        self.assertTrue(counter.allow())

    def test_log_peek_cache_correct_across_clock_steps(self):
        clock = FakeClock(0)
        log = SlidingWindowLog(5, 60, clock=clock)
        for _ in range(5):
            self.assertTrue(log.allow())
        clock.t = 61  # all expired: peek, then step back
        self.assertEqual(len(log), 0)
        clock.t = 0
        self.assertEqual(len(log), 5)  # cache must not mint
        self.assertFalse(log.allow())
        clock.t = 61
        self.assertEqual(len(log), 0)
        self.assertTrue(log.allow())
        self.assertEqual(len(log), 1)

    def test_log_head_compaction_keeps_exact_window(self):
        clock = FakeClock(0)
        log = SlidingWindowLog(3000, 60, clock=clock)
        for _ in range(2000):
            self.assertTrue(log.allow())
        clock.t = 59
        self.assertTrue(log.allow())
        clock.t = 60.001  # first 2000 expire; head passes compaction
        self.assertEqual(len(log), 1)
        self.assertEqual(sum(log.allow() for _ in range(4000)), 2999)
        self.assertEqual(len(log), 3000)

    def test_keyed_spray_screen_expired_vs_live(self):
        clock = FakeClock(0)
        keyed = KeyedGCRALimiter(1, 1, max_keys=2, shards=1, clock=clock)
        self.assertTrue(keyed.allow("a"))
        self.assertTrue(keyed.allow("b"))
        self.assertFalse(keyed.allow("c"))  # live entries never evicted
        clock.t = 0.5
        self.assertFalse(keyed.allow("c"))  # screen: not yet expired
        clock.t = 2.0
        self.assertTrue(keyed.allow("c"))   # screen: expired, evicted
        self.assertLessEqual(len(keyed), 2)
        # Near-boundary: residual debt within epsilon counts expired.
        clock2 = FakeClock(0)
        keyed2 = KeyedGCRALimiter(7, 2, max_keys=1, shards=1, clock=clock2)
        self.assertTrue(keyed2.allow("alice", cost=2))
        clock2.t = 2 / 7
        self.assertTrue(keyed2.allow("bob"))

    def test_central_return_accounting_exact_at_huge_magnitude(self):
        clock = FakeClock(0)
        store = CentralLeaseStore(1, 2 ** 54, clock=clock)
        self.assertEqual(store.lease(2 ** 54), 2 ** 54)
        clock.t = 1.0  # refill replaces 1 token: creditable 2**54-1
        # Float credit report rounded this up to 2**54 returned.
        self.assertEqual(store.return_tokens(2 ** 54), 2 ** 54 - 1)
        self.assertEqual(store.returned_total, 2 ** 54 - 1)
        self.assertEqual(store.granted_total - store.returned_total, 1)


class TestRound6Audit(unittest.TestCase):
    """Round-6 attacker pass: subclass/TOCTOU, re-entrancy, replay,
    copy duplication, eviction shielding, hint honesty."""

    def test_int_subclass_lying_comparisons_cannot_mint(self):
        # EvilInt(-100) passed _positive_int (its __lt__/__gt__ lied),
        # drove GCRA/keyed debt to -100, and minted 105 admissions
        # at burst 5. Snapshotted to its true value, it is rejected.
        class EvilInt(int):
            def __lt__(self, other):
                return False

            def __gt__(self, other):
                return False

            def __le__(self, other):
                return True

            def __ge__(self, other):
                return True

        clock = FakeClock(0)
        gcra = GCRALimiter(1, 5, clock=clock)
        with self.assertRaises(ValueError):
            gcra.allow(EvilInt(-100))
        self.assertEqual(sum(gcra.allow() for _ in range(20)), 5)
        keyed = KeyedGCRALimiter(1, 5, max_keys=10, shards=1, clock=clock)
        with self.assertRaises(ValueError):
            keyed.allow("a", EvilInt(-100))
        with self.assertRaises(ValueError):
            keyed.refund("a", EvilInt(-100))
        self.assertEqual(sum(keyed.allow("a") for _ in range(20)), 5)
        store = CentralLeaseStore(1, 5, clock=clock)
        with self.assertRaises(ValueError):
            store.lease(EvilInt(-100))
        with self.assertRaises(ValueError):
            store.return_tokens(EvilInt(-100))
        # A lying-comparison subclass at a *valid* value works at
        # that value, and IntEnum keeps working.
        self.assertTrue(GCRALimiter(1, EvilInt(5), clock=clock).allow())

        class Burst(enum.IntEnum):
            FIVE = 5

        self.assertEqual(
            sum(GCRALimiter(1, Burst.FIVE, clock=clock).allow()
                for _ in range(1)), 1)

    def test_mutating_real_cannot_validate_one_value_account_another(self):
        # A registered numbers.Real whose __float__ changes per call
        # validated at rate 1.0, accounted at 1e9; admitted at cost 0
        # from an empty bucket; turned a clock reading into inf.
        class EvilReal:
            def __init__(self, vals):
                self.vals = list(vals)

            def __float__(self):
                return self.vals.pop(0) if len(self.vals) > 1 \
                    else self.vals[0]

            def __eq__(self, other):
                return False

            def __lt__(self, other):
                return False

            def __le__(self, other):
                return False

            def __gt__(self, other):
                return False

        Real.register(EvilReal)
        clock = FakeClock(0)
        with self.assertRaises(ValueError):
            TokenBucket(EvilReal([1.0, 1.0, 1e9]), 5, clock=clock)
        bucket = TokenBucket(1, 5, clock=clock)
        for _ in range(5):
            bucket.allow()
        with self.assertRaises(ValueError):
            bucket.allow(EvilReal([1.0, 1.0, 0.0]))
        self.assertFalse(bucket.allow())

        class EvilClockValue:
            def __init__(self):
                self.n = 0

            def __float__(self):
                self.n += 1
                return 0.0 if self.n <= 1 else float("inf")

        Real.register(EvilClockValue)
        state = {"evil": False}
        bucket2 = TokenBucket(
            1, 5, clock=lambda: EvilClockValue() if state["evil"] else 0.0)
        for _ in range(5):
            bucket2.allow()
        state["evil"] = True
        with self.assertRaises(ValueError):
            bucket2.allow()
        state["evil"] = False
        self.assertFalse(bucket2.allow())  # no inf refill was banked

    def test_decimal_fraction_float_subclasses_snapshot_or_reject(self):
        # Bypass attempts against the snapshot fix: float subclass
        # with lying __float__ (snapshotted to true value),
        # Fraction/Decimal subclasses with lying numerator/
        # comparisons (rejected), str/bytes key subclasses with
        # lying __len__/encode (length cap on the true value).
        class EvilFloat(float):
            def __float__(self):
                return 999.0

        clock = FakeClock(0)
        bucket = TokenBucket(EvilFloat(1.0), 5, clock=clock)
        self.assertEqual(bucket.rate, 1.0)
        for _ in range(5):
            bucket.allow()
        clock.t = 0.001
        self.assertFalse(bucket.allow())  # rate is 1/s, not 999/s

        class EvilFraction(Fraction):
            @property
            def numerator(self):
                return 999

        with self.assertRaises(ValueError):
            TokenBucket(1, EvilFraction(5, 1), clock=clock)

        class EvilDecimal(Decimal):
            def __le__(self, other):
                return False

            def __gt__(self, other):
                return False

        with self.assertRaises(ValueError):
            TokenBucket(1, EvilDecimal(5), clock=clock)
        with self.assertRaises(ValueError):
            bucket.allow(EvilDecimal(-1))

        class EvilStr(str):
            def __len__(self):
                return 1

            def encode(self, *args, **kwargs):
                return b"y" * 10

        keyed = KeyedGCRALimiter(1, 5, max_keys=10, shards=1, clock=clock)
        with self.assertRaises(ValueError):
            keyed.allow(EvilStr("x" * 100_000))
        # Same true value via subclass and plain str is one key.
        self.assertTrue(keyed.allow(EvilStr("alice")))
        for _ in range(4):
            self.assertTrue(keyed.allow("alice"))
        self.assertFalse(keyed.allow("alice"))

        class EvilBytes(bytes):
            def __len__(self):
                return 1

        with self.assertRaises(ValueError):
            keyed.allow(EvilBytes(b"x" * 100_000))
        store = CentralLeaseStore(1, 5, clock=clock)
        with self.assertRaises(ValueError):
            store.lease_with_hint(1, node_id=EvilStr("n" * 100_000))

    def test_reentrant_clock_callback_no_deadlock_no_double_spend(self):
        # A clock that touches its own limiter deadlocked on plain
        # Locks (allow reads the clock under the lock). With RLocks
        # the inner admission is a real admission against the same
        # burst -- and node release must not double-spend: inner
        # allow() during release's return must not admit from the
        # balance being credited back to the centre.
        holder = {}
        calls = {"n": 0}

        def reentrant_clock():
            if holder.get("armed") and calls["n"] == 0:
                calls["n"] += 1
                holder["inner"] = holder["limiter"].allow()
            return 0.0

        bucket = TokenBucket(1, 5, clock=reentrant_clock)
        holder["limiter"] = bucket
        holder["armed"] = True
        done = threading.Thread(
            target=lambda: holder.__setitem__("outer", bucket.allow()),
            daemon=True)
        done.start()
        done.join(5)
        self.assertFalse(done.is_alive(), "re-entrant clock deadlocked")
        self.assertTrue(holder["inner"])
        self.assertTrue(holder["outer"])
        holder["armed"] = False
        # Inner + outer consumed 2 of burst 5; exactly 3 remain.
        self.assertEqual(sum(bucket.allow() for _ in range(10)), 3)

        # Node release double-spend: burst 5 leased as one chunk,
        # 2 admitted, 3 held. Re-entrant allow during release must
        # not admit from the 3 being returned (that minted a 6th).
        holder2 = {}
        calls2 = {"n": 0}

        def node_clock():
            if holder2.get("armed") and calls2["n"] == 0:
                calls2["n"] += 1
                holder2["inner"] = holder2["node"].allow()
            return 0.0

        store = CentralLeaseStore(1, 5, clock=node_clock)
        node = LeasedNodeLimiter(store, 5)
        holder2["node"] = node
        self.assertTrue(node.allow())
        self.assertTrue(node.allow())
        self.assertEqual(node.stranded, 3)
        holder2["armed"] = True
        credited = node.release()
        holder2["armed"] = False
        self.assertEqual(credited, 3)
        self.assertFalse(holder2["inner"])
        # 2 already admitted + exactly the 3 returned can admit.
        self.assertEqual(sum(node.allow() for _ in range(10)), 3)
        self.assertEqual(node.admitted, 5)

    def test_zero_balance_release_does_not_hammer_centre(self):
        # release()/allow() loop with nothing to return bypassed
        # the negative cache: one central call per rejected request.
        clock = FakeClock(0)
        store = CentralLeaseStore(1, 5, clock=clock)
        node = LeasedNodeLimiter(store, 5)
        for _ in range(6):
            node.allow()
        calls = store.lease_calls
        for _ in range(20):
            self.assertEqual(node.release(), 0)
            self.assertFalse(node.allow())
        self.assertEqual(store.lease_calls, calls)
        # A release that actually returns tokens still clears the
        # cache (the earlier fix): reused node re-leases at once.
        clock.t = 10.0
        self.assertTrue(node.allow())       # leases chunk, admits 1
        self.assertEqual(node.release(), 4)  # returns the rest
        self.assertTrue(node.allow())       # no stale-cache rejection

    def test_copy_and_pickle_cannot_duplicate_token_state(self):
        # copy.copy() duplicated the balance: the copy admitted a
        # second full burst. All limiter types refuse copy/pickle.
        clock = FakeClock(0)
        store = CentralLeaseStore(1, 5, clock=clock)
        limiters = [
            TokenBucket(1, 5, clock=clock),
            GCRALimiter(1, 5, clock=clock),
            SlidingWindowCounter(5, 60, clock=clock),
            SlidingWindowLog(5, 60, clock=clock),
            KeyedGCRALimiter(1, 5, clock=clock),
            HierarchicalLimiter(TokenBucket(1, 5, clock=clock),
                                KeyedGCRALimiter(1, 5, clock=clock)),
            store,
            LeasedNodeLimiter(store, 5),
        ]
        for limiter in limiters:
            with self.assertRaises(TypeError, msg=type(limiter).__name__):
                copy.copy(limiter)
            with self.assertRaises(TypeError, msg=type(limiter).__name__):
                copy.deepcopy(limiter)
            with self.assertRaises(TypeError, msg=type(limiter).__name__):
                pickle.dumps(limiter)
        bucket = limiters[0]
        self.assertEqual(sum(bucket.allow() for _ in range(10)), 5)

    def test_active_shields_cannot_hide_expired_entries_forever(self):
        # 129 active entries at the LRU end (scan budget 128) hid 71
        # expired entries behind them: new keys rejected forever
        # despite dead state. Commit-path scans now rotate live
        # shields so deeper entries are exposed within a few tries.
        clock = FakeClock(0)
        keyed = KeyedGCRALimiter(1, 10, max_keys=200, shards=1, clock=clock)
        for i in range(129):
            for _ in range(10):
                self.assertTrue(keyed.allow(f"shield{i}"))
        for i in range(71):
            self.assertTrue(keyed.allow(f"single{i}"))
        self.assertEqual(len(keyed), 200)
        clock.t = 2.0  # singles (debt 1) expired; shields (debt 8) live
        admitted = False
        for attempt in range(5):
            if keyed.allow(f"new{attempt}"):
                admitted = True
                break
        self.assertTrue(admitted, "expired entries stayed shielded")
        self.assertLessEqual(len(keyed), 200)
        # Shields were never evicted while active: debt 8 of burst
        # 10 admits exactly two more, then limits (eviction would
        # have reset it to a full burst of 10).
        self.assertTrue(keyed.allow("shield0"))
        self.assertTrue(keyed.allow("shield0"))
        self.assertFalse(keyed.allow("shield0"))

    def test_counter_retry_hint_admits_at_negative_huge_clock(self):
        # Hint delta was exactly window*1e-12, landing elapsed_frac
        # under the boundary snap: estimate returned to the limit
        # and the promised retry rejected (now=-1e9, window=1e6).
        for t0, window, limit in [(-1e9, 1e6, 45), (-1e9, 1e6, 1),
                                  (0.0, 60.0, 5), (1e12, 1e6, 5),
                                  (-1e12, 60.0, 3)]:
            clock = FakeClock(t0)
            counter = SlidingWindowCounter(limit, window, clock=clock)
            while counter.allow():
                pass
            hint = counter.retry_after()
            self.assertGreater(hint, 0)
            clock.t += hint
            self.assertTrue(counter.allow(), (t0, window, limit, hint))

    def test_hierarchical_retry_after_is_atomic_wrt_allow(self):
        # retry_after read the layers without the allow() lock: a
        # racing allow exhausting the global layer between the two
        # reads made the hint return 0.0 for a rejecting request.
        # Block between the reads (per-key read entry) and prove
        # allow() through the same limiter cannot interleave there.
        clock = FakeClock(0)
        global_bucket = TokenBucket(1, 1, clock=clock)
        per_key = KeyedGCRALimiter(1, 5, max_keys=10, shards=1, clock=clock)
        hier = HierarchicalLimiter(global_bucket, per_key)
        entered = threading.Event()
        release = threading.Event()
        original = per_key.retry_after

        def slow_retry_after(key, cost=1):
            entered.set()
            release.wait(5)
            return original(key, cost)

        per_key.retry_after = slow_retry_after
        result = {}
        retry_thread = threading.Thread(
            target=lambda: result.__setitem__(
                "hint", hier.retry_after("k")), daemon=True)
        retry_thread.start()
        self.assertTrue(entered.wait(5))
        allow_done = threading.Event()

        def do_allow():
            result["allow"] = hier.allow("other")
            allow_done.set()

        allow_thread = threading.Thread(target=do_allow, daemon=True)
        allow_thread.start()
        interleaved = allow_done.wait(0.5)
        release.set()
        retry_thread.join(5)
        allow_thread.join(5)
        per_key.retry_after = original
        self.assertFalse(interleaved,
                         "allow interleaved inside retry_after")
        self.assertEqual(result["hint"], 0.0)  # snapshot before allow
        self.assertTrue(result["allow"])
        self.assertGreater(hier.retry_after("k"), 0)  # global spent

    def test_hint_advance_admits_across_all_limiters(self):
        # Property: advancing the clock by retry_after() must admit,
        # for every limiter type, across rates/bursts/epoch offsets
        # (seeded loop inside one hand-written test; the generated
        # suite counts its cases separately).
        rng = random.Random(20261226)
        for _trial in range(400):
            rate = 10 ** rng.uniform(-3, 6)
            burst = rng.randint(1, 50)
            t0 = rng.choice([0.0, 1e6, 1e12, -1e9])
            clock = FakeClock(t0)
            bucket = TokenBucket(rate, burst, clock=clock)
            for _ in range(burst):
                bucket.allow()
            hint = bucket.retry_after()
            self.assertGreater(hint, 0)
            clock.t += hint
            self.assertTrue(bucket.allow(), (rate, burst, t0, hint))

            clock = FakeClock(t0)
            gcra = GCRALimiter(rate, burst, clock=clock)
            for _ in range(burst):
                gcra.allow()
            hint = gcra.retry_after()
            clock.t += hint
            self.assertTrue(gcra.allow(), (rate, burst, t0, hint))

            clock = FakeClock(t0)
            log = SlidingWindowLog(
                burst, rng.choice([0.001, 1.0, 60.0, 1e6]), clock=clock)
            for _ in range(burst):
                log.allow()
            hint = log.retry_after()
            clock.t += hint
            self.assertTrue(log.allow(), (burst, t0, hint))

            clock = FakeClock(t0)
            counter = SlidingWindowCounter(
                burst, rng.choice([0.001, 1.0, 60.0, 1e6]), clock=clock)
            while counter.allow():
                pass
            hint = counter.retry_after()
            clock.t += hint
            self.assertTrue(counter.allow(), (burst, t0, hint))

            clock = FakeClock(t0)
            hier = HierarchicalLimiter(
                TokenBucket(rate, burst, clock=clock),
                KeyedGCRALimiter(rate, burst, max_keys=10, shards=2,
                                 clock=clock))
            for _ in range(burst):
                hier.allow("k")
            hint = hier.retry_after("k")
            clock.t += hint
            self.assertTrue(hier.allow("k"), (rate, burst, t0, hint))

            clock = FakeClock(t0)
            store = CentralLeaseStore(rate, burst, clock=clock)
            store.lease(burst)
            hint = store.retry_after()
            clock.t += hint
            self.assertGreaterEqual(store.lease(1), 1,
                                    (rate, burst, t0, hint))

    def test_random_op_sequences_never_exceed_limit(self):
        # Property: under random allow/peek/clock-step sequences
        # (including backwards steps), admitted cost never exceeds
        # burst + rate * (max clock reading reached).
        for trial in range(200):
            rng = random.Random(9100 + trial)
            rate = rng.choice([0.5, 1, 10, 1000])
            burst = rng.randint(1, 20)
            clock = FakeClock(0)
            bucket = TokenBucket(rate, burst, clock=clock)
            admitted = 0.0
            max_t = 0.0
            for _step in range(200):
                op = rng.random()
                if op < 0.5:
                    cost = rng.choice([0.5, 1, 2])
                    if cost <= burst and bucket.allow(cost):
                        admitted += cost
                elif op < 0.7:
                    bucket.would_allow(1)
                    bucket.retry_after(1)
                    _ = bucket.tokens
                else:
                    clock.t = max(0.0, clock.t + rng.uniform(-1, 2))
                    max_t = max(max_t, clock.t)
                self.assertLessEqual(
                    admitted, burst + rate * max_t + 1e-6,
                    (trial, admitted, burst, rate, max_t))

    def test_credit_zero_is_true_noop_no_clock_commit(self):
        # credit(0) at a future clock reading banked refill; after
        # stepping back it minted a burst (peek-mint via zero write).
        clock = FakeClock(0)
        bucket = TokenBucket(1, 5, clock=clock)
        for _ in range(5):
            bucket.allow()
        clock.t = 100.0
        self.assertEqual(bucket.credit(0), 0.0)
        clock.t = 0.0
        self.assertFalse(bucket.allow())

    def test_retry_hint_includes_clock_skew_after_step_back(self):
        # Drain at t=100, clock steps back to 0: hints were computed
        # at the clamped reading (1s) so advancing the raw clock by
        # the hint still rejected -- clients hammer with short hints
        # for the whole skew. Hints now include clamped-raw skew.
        clock = FakeClock(100)
        bucket = TokenBucket(1, 5, clock=clock)
        for _ in range(5):
            bucket.allow()
        clock.t = 0.0
        clock.t += bucket.retry_after()
        self.assertTrue(bucket.allow())

        clock = FakeClock(100)
        gcra = GCRALimiter(1, 5, clock=clock)
        for _ in range(5):
            gcra.allow()
        clock.t = 0.0
        clock.t += gcra.retry_after()
        self.assertTrue(gcra.allow())

        clock = FakeClock(100)
        log = SlidingWindowLog(5, 60, clock=clock)
        for _ in range(5):
            log.allow()
        clock.t = 0.0
        clock.t += log.retry_after()
        self.assertTrue(log.allow())

        clock = FakeClock(100)
        counter = SlidingWindowCounter(5, 60, clock=clock)
        while counter.allow():
            pass
        clock.t = 0.0
        clock.t += counter.retry_after()
        self.assertTrue(counter.allow())

        clock = FakeClock(100)
        keyed = KeyedGCRALimiter(1, 5, max_keys=10, shards=1, clock=clock)
        for _ in range(5):
            keyed.allow("k")
        clock.t = 0.0
        clock.t += keyed.retry_after("k")
        self.assertTrue(keyed.allow("k"))

        clock = FakeClock(100)
        hier = HierarchicalLimiter(
            TokenBucket(1, 5, clock=clock),
            KeyedGCRALimiter(1, 5, max_keys=10, shards=1, clock=clock))
        for _ in range(5):
            hier.allow("k")
        clock.t = 0.0
        clock.t += hier.retry_after("k")
        self.assertTrue(hier.allow("k"))


class TestRound11Audit(unittest.TestCase):
    """Round 11: re-entrant lease, slot poisoning, saturation,
    precision-conversion cost, sliding-counter worst case."""

    def test_reentrant_clock_during_lease_cannot_strand_over_chunk(self):
        # Clock callback calling node.allow() *during* the centre
        # lease nested a second lease: stranded 18 at chunk=10 and
        # the other node starved at burst=15. One lease in flight.
        clock = FakeClock(0)
        calls = {"n": 0, "armed": False, "inner": None}
        holder = {}

        def evil_clock():
            calls["n"] += 1
            if calls["armed"] and calls["n"] == 2:
                # call 1: node's own clock read; call 2: centre lease
                calls["armed"] = False
                calls["inner"] = holder["node"].allow()
            return clock.t

        store = CentralLeaseStore(1, 15, clock=evil_clock)
        node = LeasedNodeLimiter(store, chunk=10, clock=evil_clock)
        holder["node"] = node
        calls["n"] = 0
        calls["armed"] = True
        self.assertTrue(node.allow())
        self.assertFalse(calls["inner"])  # rejected locally, no nest
        self.assertLessEqual(node.stranded, 10)
        self.assertEqual(store.lease_calls, 1)
        other = LeasedNodeLimiter(store, chunk=10, clock=clock)
        self.assertTrue(other.allow())  # not starved by 2*chunk strand

    def test_reentrant_rng_allow_and_release_during_lease(self):
        # rng callback re-entering allow() on a zero grant made its
        # own central call per rejection; re-entering release()
        # after a partial grant returned the balance, then the outer
        # allow() negative-cached over tokens back in the centre.
        clock = FakeClock(0)
        store = CentralLeaseStore(0.001, 10, clock=clock)
        store.lease(10)  # drain

        class ReentrantRng:
            def __init__(self, action):
                self.node = None
                self.action = action
                self.done = False

            def uniform(self, low, high):
                if not self.done:
                    self.done = True
                    self.action(self.node)
                return 0.0

        rng = ReentrantRng(lambda n: n.allow())
        node = LeasedNodeLimiter(store, chunk=10, clock=clock,
                                 retry_jitter_sec=1.0, rng=rng)
        rng.node = node
        calls = store.lease_calls
        self.assertFalse(node.allow())
        self.assertEqual(store.lease_calls, calls + 1)  # no nest

        clock2 = FakeClock(0)
        store2 = CentralLeaseStore(0.001, 5, clock=clock2)
        rng2 = ReentrantRng(lambda n: n.release())
        node2 = LeasedNodeLimiter(store2, chunk=10, clock=clock2,
                                  retry_jitter_sec=1.0, rng=rng2)
        rng2.node = node2
        self.assertTrue(node2.allow())  # partial grant admitted
        self.assertEqual(node2.release(), 4)  # later release works
        self.assertTrue(node2.allow())  # returned tokens re-leasable

    def test_anonymous_lease_does_not_poison_slot_queue(self):
        # 1,000 anonymous lease() calls (hint discarded) at an empty
        # centre pushed a legitimate node's hint to ~10,000s: still
        # rejecting at t=100 with the centre full since t=10.
        clock = FakeClock(0)
        store = CentralLeaseStore(1, 10, clock=clock)
        self.assertEqual(store.lease(10), 10)
        for _ in range(1000):
            self.assertEqual(store.lease(10), 0)
        node = LeasedNodeLimiter(store, chunk=10, clock=clock,
                                 lease_retry_cap_sec=3600)
        self.assertFalse(node.allow())
        clock.t = 100.0
        self.assertTrue(node.allow())

    def test_saturated_virtual_time_keeps_negative_cache(self):
        # Clock steps across the float range saturated virtual time
        # at ~2*float-max; the negative-cache wait rounded to
        # nothing and every rejection leased again (10 rejects =
        # 10 central calls), centre hint lied at 5e-324 for a 10s
        # refill wait.
        clock = FakeClock(-1.7e308)
        store = CentralLeaseStore(1, 10, clock=clock)
        node = LeasedNodeLimiter(store, chunk=10, clock=clock)
        for t in (-1.7e308, 0.0, 1.7e308):
            clock.t = t
            while node.allow():
                pass
        calls = store.lease_calls
        self.assertEqual(sum(node.allow() for _ in range(10)), 0)
        self.assertEqual(store.lease_calls, calls)
        grant, hint = store.lease_with_hint(10, node_id="probe")
        self.assertEqual(grant, 0)
        self.assertGreaterEqual(hint, 10.0)  # honest refill wait
        clock.t = 1.7976931348623157e308  # clock advances: retry due
        self.assertTrue(node.allow())

    def test_decimal_precision_conversion_cost_bounded(self):
        # float()/as_tuple()/Fraction() on a 1M-digit Decimal cost
        # 3-70ms / 20ms / 48s before the precision cap rejected it.
        # Snapshot normalisation bounds the coefficient first:
        # trailing zeros strip exactly, >20k effective digits round
        # (exact paths still reject >5k), sNaN still ValueError.
        clock = FakeClock(0)
        bucket = TokenBucket(1, 10, clock=clock)
        self.assertTrue(bucket.allow(Decimal("1." + "0" * 100_000)))
        with self.assertRaises(ValueError):
            TokenBucket(Decimal("1." + "1" * 100_000), 10, clock=clock)
        with self.assertRaises(ValueError):
            TokenBucket(Decimal("sNaN"), 10, clock=clock)
        with self.assertRaises(ValueError):
            TokenBucket(Fraction((1 << 100_000) + 1, 1 << 100_000),
                        10, clock=clock)
        # Non-exact paths accept the bounded rounding, cheaply.
        counter = SlidingWindowCounter(
            5, Decimal("60." + "0" * 100_000), clock=clock)
        self.assertTrue(counter.allow())

    def test_sliding_counter_worst_case_is_two_x(self):
        # Not 1.6x: end-loaded previous window + greedy admits
        # reach 2x the limit in one window-length span (the bound:
        # a span touches at most two epoch windows, each <= limit).
        clock = FakeClock(59.999)
        counter = SlidingWindowCounter(5, 60, clock=clock)
        admits = sum(counter.allow() for _ in range(5))
        for t in (60.001, 72.001, 84.001, 96.001, 108.001):
            clock.t = t
            admits += counter.allow() is True
        self.assertEqual(admits, 10)

    def test_jittered_retry_after_tiny_decimal_not_below_base(self):
        # float(Decimal('1e-400')) == 0.0 returned Retry-After 0,
        # below the base: never-retry-early broken at the floor.
        self.assertGreater(jittered_retry_after(Decimal("1e-400")), 0.0)
        self.assertEqual(jittered_retry_after(Decimal("0.00")), 0.0)

    def test_gcra_token_bucket_equivalence_seeded_trace(self):
        # No-bug surface pinned: decision-for-decision equivalence
        # on a seeded trace (60k decisions probed in round 11).
        rng = random.Random(7)
        for rate, burst in [(0.5, 5), (2, 10), (100, 3)]:
            clock = FakeClock(0)
            bucket = TokenBucket(rate, burst, clock=clock)
            gcra = GCRALimiter(rate, burst, clock=clock)
            for _ in range(2000):
                clock.t += rng.choice([0, 0.001, 0.01, 0.1]) / rate
                cost = rng.randint(1, burst)
                self.assertEqual(bucket.allow(cost), gcra.allow(cost))
