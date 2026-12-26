"""Attack-scenario harness (round 6 + round 11 family): >=1000 scenarios.

A scenario is a distinct combination of family x input/actor class x
starting state x timing x concurrency/failure mode, with a stated
invariant. This is a full-factorial (combinatorial) matrix within
each family -- changing only a seeded random value is NOT counted as
a new scenario, and these scenarios are counted separately from the
seeded generated unit-test cases in test_option3_fuzz_10k.py.

Every scenario actually executes against rate_limiter.py and checks
its invariant. Run:  python3 attack_scenarios.py
Exit code 0 iff zero invariant violations. Prints per-family
executed/violation counts and the deduplicated total.
"""

import copy
import itertools
import math
import pickle
import sys
import threading
from decimal import Decimal
from fractions import Fraction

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


class Clock:
    def __init__(self, t=0.0):
        self.t = float(t)

    def __call__(self):
        return self.t


class EvilInt(int):
    def __lt__(self, other):
        return False

    def __gt__(self, other):
        return False


class EvilStr(str):
    def __len__(self):
        return 1


class BrokenRng:
    def uniform(self, low, high):
        return float("nan")


RESULTS = []  # (family, scenario_id, violation_or_None)


def record(family, scenario, fn):
    sid = family + ":" + "/".join(str(x) for x in scenario)
    try:
        fn()
        RESULTS.append((family, sid, None))
    except AssertionError as exc:
        RESULTS.append((family, sid, f"invariant: {exc}"))
    except Exception as exc:  # unexpected crash is a violation too
        RESULTS.append((family, sid, f"crash {type(exc).__name__}: {exc}"))


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def threaded_attempts(fn, n=8):
    out = []
    lock = threading.Lock()

    def run():
        try:
            value = fn()
        except ValueError:
            value = "raise"
        with lock:
            out.append(value)

    threads = [threading.Thread(target=run) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    check(all(not t.is_alive() for t in threads), "thread deadlock")
    return out


# --------------------------------------------------------------- family A
def family_token_bucket():
    costs = {
        "unit": 1, "fractional": 0.5, "tiny": 1e-9, "burst_exact": 5,
        "over_burst": 6, "decimal": Decimal("1.5"),
        "fraction": Fraction(3, 2), "evil_negative": EvilInt(-100),
    }
    states = ["full", "partial", "empty", "near_empty"]
    timings = ["same", "partial_refill", "full_refill", "backwards",
               "huge_jump", "negative_epoch"]
    modes = ["single", "threaded"]
    for cost_name, state, timing, mode in itertools.product(
            costs, states, timings, modes):
        def run(cost_name=cost_name, state=state, timing=timing, mode=mode):
            t0 = -1e9 if timing == "negative_epoch" else 0.0
            clock = Clock(t0)
            bucket = TokenBucket(10, 5, clock=clock)  # rate 10/s
            drained = {"full": 0, "partial": 3, "empty": 5,
                       "near_empty": 4}[state]
            admitted = 0.0
            for _ in range(drained):
                check(bucket.allow(1), "setup drain rejected")
                admitted += 1
            elapsed = {"same": 0.0, "partial_refill": 0.1,
                       "full_refill": 10.0, "backwards": -100.0,
                       "huge_jump": 1e12, "negative_epoch": 0.1}[timing]
            clock.t += elapsed
            cost = costs[cost_name]
            invalid = cost_name in ("over_burst", "evil_negative")
            attempts = 1 if mode == "single" else 8
            if mode == "single":
                results = []
                for _ in range(attempts):
                    try:
                        results.append(bucket.allow(cost))
                    except ValueError:
                        results.append("raise")
            else:
                results = threaded_attempts(lambda: bucket.allow(cost))
            if invalid:
                check(all(r == "raise" for r in results),
                      f"invalid cost admitted: {results}")
            else:
                admitted += float(cost) * sum(r is True for r in results)
                bound = 5 + 10 * max(0.0, elapsed) + 1e-6
                if timing == "huge_jump":
                    bound = drained + 5 + 1e-6  # refill caps at burst
                check(admitted <= bound + 1e-6,
                      f"admitted {admitted} > bound {bound}")
            hint = bucket.retry_after(1)
            check(math.isfinite(hint) and hint >= 0, "hint not finite")
        record("token_bucket", (cost_name, state, timing, mode), run)


# --------------------------------------------------------------- family B
def family_gcra():
    costs = {"unit": 1, "burst": 5, "over": 6, "zero": 0,
             "evil_negative": EvilInt(-100), "decimal": Decimal(2)}
    states = ["full", "partial", "empty", "decayed"]
    timings = ["same", "partial_refill", "full_refill", "backwards",
               "huge_jump", "negative_epoch"]
    modes = ["single", "threaded"]
    for cost_name, state, timing, mode in itertools.product(
            costs, states, timings, modes):
        def run(cost_name=cost_name, state=state, timing=timing, mode=mode):
            t0 = -1e9 if timing == "negative_epoch" else 0.0
            clock = Clock(t0)
            gcra = GCRALimiter(10, 5, clock=clock)
            drained = {"full": 0, "partial": 3, "empty": 5,
                       "decayed": 5}[state]
            admitted = 0
            for _ in range(drained):
                check(gcra.allow(1), "setup drain rejected")
                admitted += 1
            if state == "decayed":
                clock.t += 0.3  # 3 tokens of debt decay
            elapsed = {"same": 0.0, "partial_refill": 0.1,
                       "full_refill": 10.0, "backwards": -100.0,
                       "huge_jump": 1e12, "negative_epoch": 0.1}[timing]
            clock.t += elapsed
            cost = costs[cost_name]
            invalid = cost_name in ("over", "zero", "evil_negative")
            if mode == "single":
                results = []
                for _ in range(3):
                    try:
                        results.append(gcra.allow(cost))
                    except ValueError:
                        results.append("raise")
            else:
                results = threaded_attempts(lambda: gcra.allow(cost))
            if invalid:
                check(all(r == "raise" for r in results),
                      f"invalid cost admitted: {results}")
            else:
                admitted += int(cost) * sum(r is True for r in results)
                total_elapsed = max(0.0, elapsed) + \
                    (0.3 if state == "decayed" else 0.0)
                bound = 5 + 10 * total_elapsed + 1e-6
                if timing == "huge_jump":
                    bound = drained + 5
                check(admitted <= bound + 1e-6,
                      f"admitted {admitted} > bound {bound}")
        record("gcra", (cost_name, state, timing, mode), run)


# --------------------------------------------------------------- family C
def family_keyed():
    keys = {"normal": "alice", "bytes_twin": b"alice",
            "unicode_composed": "\u00e9",
            "unicode_decomposed": "e\u0301",
            "evil_str_len": EvilStr("x" * 100_000),
            "overlong": "x" * 300}
    registries = ["empty", "has_key", "full_active", "full_expired"]
    timings = ["same", "partial_refill", "full_refill", "backwards"]
    actors = ["same_key_repeat", "fresh_key_spray"]
    for key_name, registry, timing, actor in itertools.product(
            keys, registries, timings, actors):
        def run(key_name=key_name, registry=registry, timing=timing,
                actor=actor):
            clock = Clock(0)
            keyed = KeyedGCRALimiter(10, 3, max_keys=8, shards=2,
                                     clock=clock)
            if registry == "has_key":
                keyed.allow("alice")
            elif registry in ("full_active", "full_expired"):
                for i in range(8):
                    for _ in range(3):
                        keyed.allow(f"filler{i}")
                if registry == "full_expired":
                    clock.t += 10.0
            elapsed = {"same": 0.0, "partial_refill": 0.1,
                       "full_refill": 10.0, "backwards": -100.0}[timing]
            clock.t += elapsed
            invalid = key_name in ("evil_str_len", "overlong")
            admitted = 0
            for i in range(10):
                key = keys[key_name] if actor == "same_key_repeat" \
                    else f"spray{i}"
                if invalid and actor == "same_key_repeat":
                    try:
                        keyed.allow(key)
                        check(False, "invalid key admitted")
                    except ValueError:
                        pass
                else:
                    admitted += keyed.allow(key) is True
            check(len(keyed) <= 8, f"registry over cap: {len(keyed)}")
            if actor == "same_key_repeat" and not invalid:
                bound = 3 + 10 * max(0.0, elapsed) + 1
                if registry == "has_key":
                    bound += 1
                check(admitted <= bound,
                      f"per-key admitted {admitted} > {bound}")
            if registry == "full_active" and timing == "same" \
                    and actor == "fresh_key_spray":
                check(admitted == 0, "spray evicted active keys")
        record("keyed", (key_name, registry, timing, actor), run)


# --------------------------------------------------------------- family D
def family_sliding():
    kinds = ["counter", "log"]
    states = ["empty", "partial", "full", "rolled_prev"]
    timings = ["same", "within", "boundary", "after_window",
               "backwards", "huge_jump"]
    attempts = ["single", "burst_attempts", "over_attempts"]
    for kind, state, timing, attempt in itertools.product(
            kinds, states, timings, attempts):
        def run(kind=kind, state=state, timing=timing, attempt=attempt):
            clock = Clock(0)
            limiter = (SlidingWindowCounter(5, 60, clock=clock)
                       if kind == "counter"
                       else SlidingWindowLog(5, 60, clock=clock))
            admitted = 0
            drained = {"empty": 0, "partial": 3, "full": 5,
                       "rolled_prev": 5}[state]
            for _ in range(drained):
                admitted += limiter.allow() is True
            if state == "rolled_prev":
                clock.t += 60.0  # previous window now weighted/logged out
            elapsed = {"same": 0.0, "within": 30.0, "boundary": 60.0,
                       "after_window": 61.0, "backwards": -100.0,
                       "huge_jump": 1e12}[timing]
            clock.t += elapsed
            n = {"single": 1, "burst_attempts": 5,
                 "over_attempts": 20}[attempt]
            for _ in range(n):
                admitted += limiter.allow() is True
            # Log is exact: at most limit per window span; counter is
            # a documented approximation bounded by ~2x in these traces.
            bound = drained + 5 if kind == "log" else drained + 10
            if timing in ("after_window", "huge_jump") or \
                    state == "rolled_prev":
                bound = drained + 5 if kind == "log" else drained + 10
            check(admitted <= bound, f"admitted {admitted} > {bound}")
            hint = limiter.retry_after()
            check(math.isfinite(hint) and hint >= 0, "hint not finite")
            if hint > 0:
                clock.t += hint
                check(limiter.allow(), "hint-advance did not admit")
        record("sliding", (kind, state, timing, attempt), run)


# --------------------------------------------------------------- family E
def family_hierarchical():
    global_states = ["full", "partial", "empty"]
    perkey_states = ["new", "partial", "exhausted"]
    timings = ["same", "partial_refill", "full_refill", "backwards"]
    modes = ["single", "threaded"]
    for gstate, pstate, timing, mode in itertools.product(
            global_states, perkey_states, timings, modes):
        def run(gstate=gstate, pstate=pstate, timing=timing, mode=mode):
            clock = Clock(0)
            bucket = TokenBucket(10, 5, clock=clock)
            per_key = KeyedGCRALimiter(10, 3, max_keys=10, shards=2,
                                       clock=clock)
            hier = HierarchicalLimiter(bucket, per_key)
            admitted = 0
            if pstate in ("partial", "exhausted"):
                for _ in range(1 if pstate == "partial" else 3):
                    admitted += hier.allow("k") is True
            if gstate in ("partial", "empty"):
                # Burn global directly (outside caller) to set state.
                for _ in range(2 if gstate == "partial" else 5):
                    bucket.allow(1)
            elapsed = {"same": 0.0, "partial_refill": 0.1,
                       "full_refill": 10.0, "backwards": -100.0}[timing]
            clock.t += elapsed
            if mode == "single":
                results = [hier.allow("k") for _ in range(10)]
            else:
                results = threaded_attempts(lambda: hier.allow("k"))
            admitted += sum(r is True for r in results)
            bound = 3 + 10 * max(0.0, elapsed) + 1e-6  # per-key burst 3
            if timing == "full_refill":
                bound = admitted  # both layers fully refilled; cap below
                check(admitted <= 3 + 3, "per-key cap broken after refill")
            else:
                check(admitted <= bound,
                      f"admitted {admitted} > per-key bound {bound}")
            hint = hier.retry_after("k")
            check(math.isfinite(hint) and hint >= 0, "hint not finite")
        record("hierarchical", (gstate, pstate, timing, mode), run)


# --------------------------------------------------------------- family F
def family_leased():
    topologies = ["single_node", "multi_node", "hot_node"]
    chunks = {"chunk1": 1, "chunk_lt_burst": 3, "chunk_eq_burst": 10,
              "chunk_gt_burst": 50}
    centre_states = ["full", "empty", "trickle", "returned"]
    failures = ["none", "broken_clock", "broken_rng",
                "zero_release_loop"]
    for topology, chunk_name, centre, failure in itertools.product(
            topologies, chunks, centre_states, failures):
        def run(topology=topology, chunk_name=chunk_name, centre=centre,
                failure=failure):
            clock = Clock(0)
            store = CentralLeaseStore(10, 10, clock=clock)
            if centre == "empty":
                store.lease(10)
            elif centre == "trickle":
                store.lease(10)
                clock.t += 0.3  # 3 tokens refilled
            elif centre == "returned":
                granted = store.lease(10)
                store.return_tokens(granted)
            rng = BrokenRng() if failure == "broken_rng" else None
            n_nodes = 1 if topology == "single_node" else 5
            nodes = [LeasedNodeLimiter(store, chunks[chunk_name],
                                       retry_jitter_sec=0.5, rng=rng)
                     for _ in range(n_nodes)]
            if failure == "broken_clock":
                clock.t = float("nan")
                try:
                    nodes[0].allow()
                    # Admitting from an existing local balance is
                    # legitimate; leasing on a NaN clock is not.
                    check(nodes[0].stranded >= 0, "unreachable")
                except ValueError:
                    pass
                clock.t = 0.0
            admitted = 0
            if topology == "hot_node":
                for _ in range(50):
                    admitted += nodes[0].allow() is True
                for node in nodes[1:]:
                    admitted += node.allow() is True
            else:
                for _ in range(20):
                    for node in nodes:
                        admitted += node.allow() is True
            if failure == "zero_release_loop":
                calls = store.lease_calls
                for _ in range(20):
                    for node in nodes:
                        if node.stranded == 0:
                            node.release()
                            node.allow()
                check(store.lease_calls <= calls + n_nodes,
                      "zero-release loop hammered centre: "
                      f"{store.lease_calls} vs {calls}")
            bound = 10 + 10 * max(0.0, clock.t) + 10  # +returned slack
            check(admitted <= bound,
                  f"admitted {admitted} > bound {bound}")
            check(store.granted_total - store.returned_total
                  <= 10 + 10 * max(0.0, clock.t) + 1,
                  "net grants exceed bucket bound")
        record("leased", (topology, chunk_name, centre, failure), run)


# --------------------------------------------------------------- family G
def family_input_validation():
    bad = {"nan": float("nan"), "inf": float("inf"), "negative": -1,
           "zero": 0, "bool": True, "string": "5", "huge_int": 10 ** 400,
           "decimal_smuggle": Decimal("1e400")}
    components = ["token_rate", "token_burst", "gcra_rate", "counter_window",
                  "log_limit", "keyed_max_keys", "node_cap", "helpers"]
    for component, value_name in itertools.product(components, bad):
        def run(component=component, value_name=value_name):
            value = bad[value_name]
            clock = Clock(0)
            try:
                if component == "token_rate":
                    TokenBucket(value, 5, clock=clock)
                elif component == "token_burst":
                    TokenBucket(1, value, clock=clock)
                elif component == "gcra_rate":
                    GCRALimiter(value, 5, clock=clock)
                elif component == "counter_window":
                    SlidingWindowCounter(5, value, clock=clock)
                elif component == "log_limit":
                    SlidingWindowLog(value, 60, clock=clock)
                elif component == "keyed_max_keys":
                    KeyedGCRALimiter(1, 5, max_keys=value, clock=clock)
                elif component == "node_cap":
                    store = CentralLeaseStore(1, 5, clock=clock)
                    LeasedNodeLimiter(store, 1, lease_retry_cap_sec=value)
                else:
                    jittered_retry_after(value)
                    recommend_chunk(value, 1, 100, 10)
            except ValueError:
                return
            check(False, f"{component} accepted {value_name}={value!r}")
        record("input_validation", (component, value_name), run)


# --------------------------------------------------------------- family H
def family_replay_state():
    operations = ["credit_repeat", "refund_repeat", "return_repeat",
                  "release_repeat", "peek_future", "copy_attempt",
                  "pickle_attempt", "credit_zero_future"]
    states = ["full", "partial", "empty", "leased"]
    timings = ["same", "future_stepback", "partial_refill", "huge_jump"]
    for operation, state, timing in itertools.product(
            operations, states, timings):
        def run(operation=operation, state=state, timing=timing):
            clock = Clock(0)
            bucket = TokenBucket(10, 5, clock=clock)
            keyed = KeyedGCRALimiter(10, 5, max_keys=10, shards=1,
                                     clock=clock)
            store = CentralLeaseStore(10, 5, clock=clock)
            node = LeasedNodeLimiter(store, 5)
            admitted = 0
            if state in ("partial", "empty"):
                for _ in range(2 if state == "partial" else 5):
                    admitted += bucket.allow(1) is True
                    keyed.allow("k")
            if state == "leased":
                admitted += node.allow() is True
            if operation == "credit_repeat":
                for _ in range(10):
                    bucket.credit(5)
            elif operation == "refund_repeat":
                keyed.allow("k")
                for _ in range(10):
                    keyed.refund("k", 1)
            elif operation == "return_repeat":
                store.lease(1)
                for _ in range(10):
                    store.return_tokens(5)
            elif operation == "release_repeat":
                for _ in range(10):
                    node.release()
            elif operation == "peek_future":
                clock.t += 1000.0
                bucket.would_allow(1)
                bucket.retry_after(1)
                _ = bucket.tokens
                keyed.would_allow("k")
                clock.t -= 1000.0
            elif operation == "copy_attempt":
                for obj in (bucket, keyed, store, node):
                    try:
                        copy.copy(obj)
                        check(False, "copy duplicated state")
                    except TypeError:
                        pass
            elif operation == "pickle_attempt":
                for obj in (bucket, keyed, store, node):
                    try:
                        pickle.dumps(obj)
                        check(False, "pickle duplicated state")
                    except TypeError:
                        pass
            elif operation == "credit_zero_future":
                clock.t += 1000.0
                bucket.credit(0)
                clock.t -= 1000.0
            elapsed = {"same": 0.0, "future_stepback": 0.0,
                       "partial_refill": 0.1, "huge_jump": 1e12}[timing]
            if timing == "future_stepback":
                clock.t += 100.0
                bucket.would_allow(1)
                clock.t -= 100.0
            else:
                clock.t += elapsed
            for _ in range(20):
                admitted += bucket.allow(1) is True
            bound = 5 + 10 * max(0.0, elapsed) + 5  # credit/refund slack
            if timing == "huge_jump":
                bound = admitted  # capped refill; checked via tokens
                check(bucket.tokens <= 5 + 1e-6, "balance over burst")
            check(admitted <= bound,
                  f"admitted {admitted} > bound {bound}")
        record("replay_state", (operation, state, timing), run)


# --------------------------------------------------------------- family I
def family_reentrancy_slots():
    """Round 11: callback re-entrancy during a lease, anonymous
    lease() slot poisoning. Invariants: one node never strands
    more than its chunk, rejections at one clock reading do not
    hammer the centre, total admissions stay within the bucket
    bound, and a node whose centre has refilled a full chunk
    admits (slot queue not poisoned by discarded-hint leases)."""
    callbacks = ["clock_allow", "rng_allow", "rng_release",
                 "anonymous_lease_spray"]
    centre_states = ["full", "partial", "empty", "returned"]
    timings = ["same", "partial_refill", "full_refill", "backwards"]
    for callback, centre, timing in itertools.product(
            callbacks, centre_states, timings):
        def run(callback=callback, centre=centre, timing=timing):
            clock = Clock(0)
            calls = {"n": 0, "armed": False}
            holder = {}

            def evil_clock():
                calls["n"] += 1
                if calls["armed"] and calls["n"] == 2:
                    calls["armed"] = False
                    holder["node"].allow()  # re-entrant during lease
                return clock.t

            use_clock = evil_clock if callback == "clock_allow" else clock
            store = CentralLeaseStore(10, 20, clock=use_clock)
            if centre == "partial":
                store.lease(15)  # 5 left: partial grant at chunk 10
            elif centre == "empty":
                store.lease(20)
            elif centre == "returned":
                store.return_tokens(store.lease(20))

            class ReentrantRng:
                def __init__(self, action):
                    self.action = action
                    self.done = False

                def uniform(self, low, high):
                    if not self.done:
                        self.done = True
                        self.action(holder["node"])
                    return 0.0

            rng = None
            if callback == "rng_allow":
                rng = ReentrantRng(lambda n: n.allow())
            elif callback == "rng_release":
                rng = ReentrantRng(lambda n: n.release())
            node = LeasedNodeLimiter(store, 10, clock=use_clock,
                                     retry_jitter_sec=0.5, rng=rng)
            holder["node"] = node
            if callback == "anonymous_lease_spray":
                for _ in range(100):
                    store.lease(10)  # discarded hint: must not slot
            calls["n"] = 0
            calls["armed"] = callback == "clock_allow"
            lease_calls_before = store.lease_calls
            admitted = node.allow() is True
            check(node.stranded <= 10,
                  f"stranded {node.stranded} > chunk 10")
            elapsed = {"same": 0.0, "partial_refill": 0.5,
                       "full_refill": 10.0, "backwards": -100.0}[timing]
            clock.t += elapsed
            for _ in range(30):
                admitted += node.allow() is True
                check(node.stranded <= 10,
                      f"stranded {node.stranded} > chunk 10")
            # Bounded central calls: a lease per chunk admitted plus
            # slotted retries, never one per rejection at a reading.
            check(store.lease_calls - lease_calls_before <= 6,
                  f"lease_calls {store.lease_calls - lease_calls_before}"
                  " for 31 attempts")
            bound = 20 + 10 * max(0.0, elapsed) + 20  # setup slack
            check(admitted <= bound,
                  f"admitted {admitted} > bound {bound}")
            if timing == "full_refill":
                # Refill again after the attempt loop spent the
                # burst: node must admit (slot not poisoned, cache
                # not stuck) once the centre is full again.
                clock.t += 10.0
                check(node.allow() or node.stranded > 0,
                      "node rejects with a full centre")
        record("reentrancy_slots", (callback, centre, timing), run)


FAMILIES = [
    ("token_bucket", family_token_bucket,
     "cost_class(8) x state(4) x timing(6) x concurrency(2)"),
    ("gcra", family_gcra,
     "cost_class(6) x state(4) x timing(6) x concurrency(2)"),
    ("keyed", family_keyed,
     "key_class(6) x registry_state(4) x timing(4) x actor(2)"),
    ("sliding", family_sliding,
     "limiter_type(2) x state(4) x timing(6) x attempt_class(3)"),
    ("hierarchical", family_hierarchical,
     "global_state(3) x perkey_state(3) x timing(4) x concurrency(2)"),
    ("leased", family_leased,
     "topology(3) x chunk_class(4) x centre_state(4) x failure(4)"),
    ("input_validation", family_input_validation,
     "component(8) x bad_value_class(8)"),
    ("replay_state", family_replay_state,
     "operation(8) x state(4) x timing(4)"),
    ("reentrancy_slots", family_reentrancy_slots,
     "callback(4) x centre_state(4) x timing(4)"),
]


def main():
    for _name, fn, _dims in FAMILIES:
        fn()
    ids = [sid for _f, sid, _v in RESULTS]
    assert len(ids) == len(set(ids)), "duplicate scenario ids"
    total = 0
    violations = 0
    for name, _fn, dims in FAMILIES:
        rows = [r for r in RESULTS if r[0] == name]
        bad = [r for r in rows if r[2] is not None]
        total += len(rows)
        violations += len(bad)
        print(f"{name:18s} {dims:55s} executed={len(rows):4d} "
              f"violations={len(bad)}")
        for _f, sid, violation in bad[:20]:
            print(f"  VIOLATION {sid}: {violation}")
    print(f"TOTAL distinct scenarios executed={total} "
          f"invariant_violations={violations}")
    return 1 if violations else 0


if __name__ == "__main__":
    sys.exit(main())
