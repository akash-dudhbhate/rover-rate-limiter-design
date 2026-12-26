# 100M/Minute Rate Limiter

**Author:** Akash Dudhbhate
**Challenge:** Rover system-design challenge, option 3 (second complete design)
**Companion:** `prototype/rate_limiter.py` + tests
(`test_rate_limiter.py`, `test_rate_limiter_hardening.py`,
`test_option3_fuzz_10k.py` — 10,946 tests, one command in §8) +
`prototype/benchmark_rate_limiter.py`

## Summary

Cap an API at **100 million requests/minute** globally, with per-client
limits, bursts allowed, and correct behaviour when nodes fail or clocks
skew. The core decision: **do not check a central counter per request.**
Edge nodes *lease* chunks of tokens from a central atomic store
(Redis + Lua) and admit locally. This gives a hard guarantee — total
admissions never exceed the global limit — while central load drops by
the chunk size (1000× at chunk = 1000). The only error is bounded
under-admission, proved below.

## 1. Requirements and assumptions

- Global cap 100M/min; per-client (API key / user) caps underneath it.
- Bursts: short spikes above the average rate are allowed up to a
  configured burst; sustained rate is what is capped.
- Decision latency must be negligible vs. request latency (local check).
- A node or the central store failing must not take the API down, and
  must not silently remove the cap.
- Rejected requests get `429` + `Retry-After` (and `X-RateLimit-*`
  headers where per-client), so well-behaved clients back off.

Assumption stated plainly: 100M/min is the *global* budget. A single
client key at 1.67M req/s would be a different (and unrealistic)
problem; per-client limits are far lower and use the same machinery.

## 2. Back-of-envelope math

| Quantity | Value |
|---|---|
| Global rate | 100M ÷ 60 = **1,666,667 req/s** |
| Central check per request | 1.67M atomic ops/s on one hot key — a hotspot by design |
| With lease chunk = 1,000 | 1,667 lease calls/s centrally (1000× less) |
| With lease chunk = 10,000 | 167 lease calls/s; more stranded tokens (below) |
| Stranded bound, N=1,000 nodes, chunk=1,000 | ≤ 1M tokens = 1% of the minute budget = 0.6 s of rate |
| GCRA state per client key | 1 timestamp (8 bytes payload) |
| Exact sliding-log state | 1 entry per admitted request — 100M entries/min: rejected design |

Takeaway: the algorithm per check is trivially cheap (O(1), measured
below); the hard part is *coordination* at 1.67M/s. Leasing removes
coordination from the hot path.

## 3. Algorithm choice (per bucket)

| Algorithm | State/key | Burst behaviour | Verdict |
|---|---|---|---|
| Fixed window counter | 1 counter | **2× burst at window boundary** (limit at 0:59 + limit at 1:00) | Rejected |
| Sliding window log | 1 entry/request | Exact, smooth | Rejected globally (100M entries); **chosen for small per-key quotas** where exactness matters |
| Sliding window counter | 2 counters | Weighted estimate, no boundary double-burst, but **not a hard cap** (below) | Soft per-client quotas only |
| **Token bucket** | tokens + timestamp | Burst up to bucket size, then exact rate | **Chosen (global + leased)** |
| **GCRA** | 1 timestamp | Identical semantics to token bucket | **Chosen (per-client, millions of keys)** |

GCRA equivalence (implemented and tested against the token bucket on
the same arrival trace): emission interval `T = 1/R`, burst tolerance
`tau = (B-1)·T`; admit at time `t` iff `t ≥ TAT − tau`, then
`TAT = max(TAT, t) + T`. Same decisions, half the state — which matters
when there are millions of client keys.

All of these are implemented in the prototype (plus the exact log, a
bounded per-key GCRA registry, and an atomic global+per-key hierarchy);
the design uses token bucket for the leased global budget and
GCRA/sliding-counter for per-client quotas.

**Sliding-counter error, quantified (not "small"):** the weighted
estimate assumes the previous window's requests were spread uniformly.
If they all landed at its end, it under-counts, and the worst case is
**2× the limit in one window-length span** (a span touches at most
two epoch windows, each admitting at most the limit, and the bound
is achievable: limit 5/60 s, all 5 at t=59.999, then greedy admits
at ~60/72/84/96/108 = 10 in one 60 s span; pinned by a test — an
earlier trace showing 1.6× was not the worst case). Never use the
counter where the cap is a hard guarantee (billing, abuse,
downstream protection).

## 4. Distributed design: leased token buckets

```
Clients → Edge / API gateway nodes (N of them)
            │  local check: decrement leased balance (no network)
            │  balance = 0 → lease(chunk) ──┐
            ▼                               ▼
          API                        Central store: Redis
                                     one key per budget, Lua script:
                                     refill → check → decrement, atomic
```

- Each node holds a local balance. Admission = local decrement, O(1),
  no network hop, no cross-node lock.
- When the balance hits zero, the node leases another chunk from the
  central store. The lease is one atomic Lua script (below), so two
  nodes can never be granted the same tokens.
- Per-client quotas are checked locally too (GCRA state replicated /
  consistent-hashed by client key to a node, or leased the same way
  for hot keys).

### Bounded-error proof

Claim: **admissions never exceed the global limit; under-admission is
at most N·chunk tokens.**

1. The central store is a token bucket (rate R, burst B). A standard
   invariant: tokens granted up to time t ≤ B + R·(t − t₀). The Lua
   script enforces this atomically — refill is capped at B and a lease
   only decrements what exists.
2. A node admits only against tokens it was granted (local balance
   starts at 0, increases only by leases, decreases per admission).
   So admissions per node ≤ grants per node.
3. Summing: total admissions ≤ total grants ≤ B + R·(t − t₀). ∎
   **Zero overshoot, at any N, any chunk, any race.**
4. Under-admission: tokens granted but not yet used sit in node
   balances; each balance < chunk (a node leases only at zero), so
   stranded ≤ N·(chunk−1) < N·chunk. With N=1,000, chunk=1,000 that
   is ≤1M tokens = 1% of the minute budget, and only in the worst
   instant (traffic stopping everywhere simultaneously). In steady
   state balances turn over and effective error ≈ 0. Smaller chunk =
   less stranding, more central calls: chunk is the explicit knob.

Contrast with the naive alternatives: per-node limit R/N under-admits
badly when traffic is skewed (one hot node rejects while others idle);
per-node limit R overshoots by up to N×. Leasing is strictly better
than both, with a proof instead of a hope.

### Central lease script (Redis Lua, production form)

```lua
-- KEYS[1]=budget state  KEYS[2]=operator-set config hash {rate, burst}
-- ARGV[1]=chunk only. Rate/burst/time are NEVER caller-supplied: a
-- caller that could pass its own rate, burst or clock could mint
-- tokens (e.g. alternating a future and past timestamp to refill).
local cfg   = redis.call('HMGET', KEYS[2], 'rate', 'burst')
local rate  = tonumber(cfg[1]); local burst = tonumber(cfg[2])
local chunk = tonumber(ARGV[1])
if not rate or not burst or rate <= 0 or burst < 1
   or not chunk or chunk < 1 or chunk ~= math.floor(chunk) then
  return redis.error_reply('ERR invalid lease config or chunk')
end
local now   = redis.call('TIME')  -- server time, not the caller's
local now_ms = now[1] * 1000 + math.floor(now[2] / 1000)
local state = redis.call('HMGET', KEYS[1], 'tokens', 'ts', 'next_slot')
local tokens = tonumber(state[1]) or burst
local ts     = tonumber(state[2]) or now_ms
local refill = math.max(0, (now_ms - ts)) / 1000 * rate
tokens = math.min(burst, tokens + refill)
local grant = math.min(chunk, math.floor(tokens))
-- Partial/zero grant: return a slotted retry hint. Under saturation
-- the bucket refills as a trickle; granting 1 token at a time makes
-- the node lease again next request and central load equals the
-- admission rate. The hint waits for a full chunk to accumulate and
-- slots contending nodes one chunk-refill apart. Node caps + jitters
-- the wait (bounded staleness for returned tokens).
local hint_ms, next_slot = 0, tonumber(state[3]) or 0
if grant < chunk then
  local target = math.min(chunk, math.max(1, math.floor(burst)))
  local wait_ms = math.max(0, (target - (tokens - grant)) / rate * 1000)
  local slot = math.max(now_ms + wait_ms, next_slot)
  hint_ms = slot - now_ms
  next_slot = slot + target / rate * 1000
end
-- ts never moves backwards: if the clock steps back (or failover
-- lands on a replica behind), storing the earlier ts would refill
-- the same interval twice when time recovers and mint tokens.
redis.call('HMSET', KEYS[1], 'tokens', tokens - grant,
           'ts', math.max(ts, now_ms), 'next_slot', next_slot)
-- Idle budgets expire: a refilled-to-full bucket == no key, so this
-- loses nothing and stops idle keys leaking memory.
redis.call('PEXPIRE', KEYS[1], math.ceil(burst / rate * 1000) + 60000)
return {grant, math.ceil(hint_ms)}
```

Redis executes scripts single-threaded, so refill-check-decrement is
atomic without locks or WATCH retries. Time comes from the server
(`TIME` inside the script), the stored timestamp never moves
backwards across clock steps/failover, idle keys expire, and
rate/burst come from operator-set config —
so neither client clock skew nor a malicious/buggy edge node can mint
tokens by supplying its own parameters. The lease endpoint itself must
still authenticate the edge node and cap leases per node, or one node
can drain the whole budget and starve the rest. There is deliberately
no return endpoint in the script: reclaim is by lease TTL + fencing,
because a return RPC cannot distinguish unused tokens from spent
ones. The prototype's `CentralLeaseStore` models the atomicity (and
the slotted hint) with a lock and an injected monotonic clock.

Partial-grant trade-off, stated plainly: waiting for a full chunk
adds up to `chunk/rate` delay before a saturated node leases again
(0.6 ms at chunk=1,000, 100M/min), and requests arriving in that
window are rejected even though a trickle token existed. That is the
price of central load staying at ~admissions/chunk under saturation;
size the chunk so `chunk/rate` is an acceptable delay.

## 5. Failure modes

| Failure | Behaviour |
|---|---|
| Edge node crashes | Its stranded balance (≤ chunk) is lost until refill replaces it — bounded under-admission, never overshoot. |
| Central store (Redis) down | Nodes keep admitting from existing balances, then fall back to a local bucket at R/N (conservative) — API stays up, cap approximately held. Choice is explicit: fail *degraded*, not open (unlimited) and not closed (API down). For abuse-sensitive endpoints, fail closed instead — per-endpoint policy. |
| Redis failover / replica promotion | If the budget key is lost, it restarts full (burst B) — bounded one-time overshoot of ≤ B; mitigated by AOF persistence + not sizing B larger than needed. Stated honestly, not hidden. |
| Clock skew (nodes) | Irrelevant to correctness: refill uses central server time; local admission is a counter decrement. |
| Hot client key | Per-client GCRA state is consistent-hashed; a single abusive key is limited locally, and cost-based limiting (below) caps expensive endpoints. |
| Retry storm after 429 | `Retry-After` **plus jitter** (`jittered_retry_after`), else every rejected client retries at the same instant. Clients that ignore it hit the local check — cheap to reject. |
| Rejection / partial-grant hammering the centre | A node whose lease grants less than a chunk (0 when exhausted, a trickle partial under saturation) must **negative-cache the centre's slotted retry hint** (capped, jittered) and reject locally until then. Without this, central load equals the rejected rate — and, via 1-token partial grants, the admitted rate too (measured 10,000 lease calls / 10,000 admissions at chunk=1,000 before the fix; 10 after). Implemented + tested (100k rejections = 1 central call). |
| Idle node stranding its lease | `release()` returns unused tokens on shutdown/idle; production equivalent is a lease TTL with **fencing** — centre reclaims only after expiry and the node must stop using an expired lease, or reclaim + continued use double-spends. Returned tokens become visible to other nodes within their negative-cache cap (bounded staleness). |
| Key spraying (per-client layer) | Rotating fresh API keys/IPs must not grow memory unboundedly or reset limits. `KeyedGCRALimiter`: length-capped keys stored as SHA-256 digests, sharded LRU registry hard-capped at `max_keys` **in total**; only expired entries are evicted (bounded LRU scan; evicting active state = limit reset = evasion), new keys fail closed when full of active entries, with a non-zero `Retry-After`. Trade-off: spraying can block genuinely new clients until entries age out — size the cap and layer per-IP limits in front. |
| Split-brain / multi-region partition | Two primaries (or regions each holding a full budget) can each grant up to B — overshoot up to 2× during partition. Mitigate by pre-partitioning the budget per region (sum of partitions = global cap; under-admits under skew) or accepting bounded overshoot explicitly. There is no design with hard global cap + availability under partition; state the choice. |
| Traffic skew across nodes | Leasing adapts: hot nodes lease more often; idle nodes strand ≤ chunk each. No static R/N partition to get wrong. |
| Burst at minute boundary | Token bucket/GCRA have no window boundary — no double-burst (tested for sliding counter too). |

## 6. Security and abuse

- Limit on **authenticated identity** (API key/user) first, IP second.
  Never trust `X-Forwarded-For` unless the proxy chain is controlled —
  otherwise attackers rotate fake IPs to reset their bucket.
- **Cost-based limiting:** expensive endpoints cost more tokens
  (`allow(cost=…)` in the prototype), so the cap reflects real load.
- Layered limits: global (protect the platform) → per-client (fairness)
  → per-IP/ASN (unauthenticated abuse) → per-endpoint cost. Layers must
  be checked **atomically** (peek-then-commit, `HierarchicalLimiter`):
  consuming global quota then rejecting per-client lets one abusive key
  burn everyone's budget; the reverse wastes the client's own quota on
  global rejections.
- Weighted fairness: equal per-client caps are not fair when clients
  pay for different tiers or one tenant's traffic is legitimately
  larger. Give tiers different rates/bursts (and, for leased budgets,
  per-tenant sub-budgets with a guaranteed minimum plus borrowing of
  idle share) rather than one first-come pool a hot node can drain.
- Authenticate nodes to the central store and cap leases per node per
  second; validate lease arguments server-side (see Lua). Never accept
  client-supplied time, cost, or identity headers without a controlled
  proxy chain.
- Rejection is cheap and happens before auth-heavy/downstream work
  where possible, so the limiter itself is not a DoS amplifier.
- Limit responses must not leak other clients' usage; headers show only
  the caller's own quota.

## 7. Complexity (DSA)

- Token bucket / GCRA / sliding counter check: **O(1)** time.
- State: O(1) per key (GCRA: one timestamp). 10M client keys ≈
  80 MB of payload state before store overhead — shardable by key hash.
- Lease: O(1) central op per chunk admissions → central load
  O(admissions / chunk). Chunk is sized from constraints, not guessed
  (`recommend_chunk`): chunk ≥ rate / max-central-lease-QPS and
  chunk ≤ max-stranded-fraction × burst / N; if no chunk satisfies
  both, it reports infeasible instead of silently violating one. At
  100M/min, N=1,000, ≤2,000 lease calls/s and ≤1% stranding: chunk=834.
- Exact sliding log: O(1) amortised (deque, each entry popped once),
  O(limit) memory — capped in the prototype so it cannot be pointed at
  a global-scale limit by mistake.
- Per-key registry: O(1) lookup/LRU touch per request (eviction scan
  bounded at 128 entries), memory hard-capped at max_keys entries in
  total; sharded locks cut contention. Python entry overhead is far
  above the 8-byte payload (digest + list + dict slot, ~200 B/key);
  the 80 MB figure is payload for a compiled/Redis implementation,
  not this prototype.
- No per-request allocation or log growth; memory is bounded by
  number of keys, not number of requests. Idle keys expire by TTL
  (a GCRA timestamp older than now − tau is equivalent to no state).

## 8. Testing and measured results

Prototype: `prototype/rate_limiter.py`. One command runs everything
(deterministic via injected fake clocks and seeded RNG):

```
cd prototype && python3 -m unittest test_rate_limiter \
    test_rate_limiter_hardening test_option3_fuzz_10k
# Ran 10946 tests ... OK
```

That is 21 hand-written invariant tests + 124 audit/hardening
regression tests + 10,801 generated property/fuzz tests (10,800 seeded
cases registered as individual test methods, plus a meta-test that
the registered count matches the declared count — no subTest
inflation). Highlights:

- Token bucket: burst then reject; refill; cap at burst; `Retry-After`;
  cost > 1; backwards clock mints no tokens; **8 threads × 500 racing
  requests admit exactly the burst (1,000), never more.**
- GCRA: burst, strict pacing, `Retry-After`, and **decision-for-decision
  equivalence with the token bucket** on the same arrival trace.
- Sliding counter: approximate by design — worst case **2× the
  limit in one window-length span** (quantified in §3, pinned by a
  test); old windows forgotten. Exact log: no overshoot.
- Hardening/audit regressions: rejections negative-cache the centre
  (1,000 rejected requests = 1 central call, was 1,000); released
  leases are reusable by other nodes; key-spraying 10,000 fresh keys
  stays within the registry cap; layered limits waste no quota on
  either layer's rejection; sliding counter's 2× worst-case overshoot vs the
  exact log's 0; huge-int/NaN-clock/tiny-rate inputs raise ValueError
  instead of crashing or minting; epsilon admissions carry their debt.
- Second adversarial audit regressions: trickle partial grants under
  saturation (10,000 admissions at chunk=1,000 cost 10 lease calls,
  was 10,000); registry cap exact for non-dividing max_keys/shards
  (was up to shards−1 over); expired entry behind an active LRU head
  evicted; full-registry `Retry-After` non-zero; credit/refund/return
  bounded by prior consumption/grants; huge clock values (1e16)
  admit exactly the burst in GCRA/keyed/log (was unlimited).
- Third adversarial audit regressions: Decimal('1e400')/('1e-400')
  cannot smuggle inf/0.0 past validation; GCRA epsilon scales with
  the emission interval (burst 5 at rate 1e12 admitted 1,004 at one
  instant, now exactly 5); keyed registry reads its clock inside the
  shard lock (a stale pre-lock reading minted a second burst under
  concurrency) and evicts expired entries across shards (a new key
  whose shard was empty was rejected forever by dead entries
  elsewhere); lease slots tracked per node (early capped retries no
  longer inflate the slot queue); broken-rng output sanitised;
  release() clears the negative cache.
- Follow-up adversarial audit regressions: the float-spacing attack
  through magnitudes other than the clock — unit costs vanishing at
  burst 2**54, tiny/Decimal/Fraction costs admitting at zero cost,
  a large-cost GCRA admission after which unit costs never advanced
  the state, a 1e16 elapsed jump rounding lease hints to 0 (116
  central calls for 120 requests), slot queues beyond float range
  poisoning hints with inf/NaN, exact-integer arguments rounded by
  float conversion, peeks at a future clock minting after a step
  back, slot-registry exhaustion inflating a legitimate node's
  hint. State was compensated (double-double hi+lo pairs);
  peeks commit nothing.
- Round-4 adversarial audit regressions: double-double's ~106-bit
  dynamic range was itself bypassable — a 2**100 increment at burst
  2**200 landed in the lo word and unit costs vanished again (and
  subnormal costs after a 2**-60 cost at burst 1). Token/GCRA/keyed
  accounting is now exact rational state (denominator-bounded,
  conservatively rounded); virtual-time state keeps compensated
  pairs. Also fixed: fractional-burst epsilon leases crashing,
  tiny-window sliding counter denying forever after a huge clock
  jump, retry hints underflowing to a lying 0, log retry
  cancellation, virtual-time overflow poisoning log expiry with
  NaN, and exception paths (hierarchical rollback, node release,
  lease hint after grant) losing tokens.
- Round-6 adversarial audit regressions: subclass/TOCTOU numeric
  smuggling (int subclass with lying comparisons minted 105
  admissions at burst 5; a mutating numbers.Real validated at one
  rate/cost/clock value and accounted at another) closed by
  snapshotting inputs to plain builtin values; re-entrant clock
  callbacks no longer deadlock (RLocks) or double-spend a node
  release; zero-balance release no longer bypasses the negative
  cache; copy/pickle cannot duplicate token state; >128 active
  shield entries cannot hide expired registry entries forever
  (scan rotation); sliding-counter hint clears its boundary
  epsilon at negative huge clocks; hierarchical retry_after is
  atomic w.r.t. allow(); retry hints include clock skew after a
  backwards step (advancing the raw clock by the hint admits);
  credit(0) is a true no-op. Plus 1,528 distinct combinatorial
  attack scenarios executed separately
  (`prototype/attack_scenarios.py`, catalog `ATTACK-SCENARIOS.md`)
  and a testing-coverage matrix in `TESTING.md`.
- Round-11 adversarial audit regressions: re-entrant allow() during
  a node's lease nested a second lease (stranded 2×chunk, other
  nodes starved) — one lease in flight; anonymous lease() calls
  poisoned the slot queue (legitimate hint ~10,000 s) — lease()
  no longer slots; saturated virtual time (~2×float-max) disabled
  the negative cache — saturated waits block until the clock
  advances; Decimal precision conversion cost bounded by snapshot
  normalisation; sliding-counter worst case corrected to 2×.
  No bug found on: node clock skew/partition-heal (centre bound
  held), hierarchical fairness/concurrency, GCRA↔token equivalence
  (60k seeded decisions, 0 diffs), key canonicalisation (documented
  distinct forms), active-victim eviction, central lease
  concurrency (exact grant total).
- Leased distributed: 20 nodes × 2,000 requests against a frozen
  10,000-token budget — admissions ≤ 10,000 (zero overshoot) and
  ≥ 10,000 − N·chunk (bounded under-admission), exactly as proved;
  central lease calls ≈ admissions/chunk; stranded ≤ N·chunk;
  refill after time admits again.

Measured (`benchmark_rate_limiter.py`, single process, pure Python;
absolute numbers vary with machine load, re-run it): single-key checks
are O(1) at roughly 3×10^4–4×10^5 checks/s depending on limiter
(exact-rational accounting costs some throughput vs plain floats;
the leased local check below is the production hot path); leased
simulation (50 nodes) 1M checks at ~1.5M checks/s with exactly
1,000 central
lease calls (1 per 1,000 checks), zero stranded at completion, and
100,000 rejections against an exhausted budget costing 1 central call
(negative cache), not 100,000. Honest scope: Python numbers prove the
algorithms are O(1) and cheap; production reaches 1.67M/s by spreading
local checks across gateway nodes (each check is a counter decrement
in a compiled gateway — far cheaper than Python), while the central
store only sees ~1.7k lease calls/s at chunk=1,000.

Production testing beyond the prototype: load test at 2× global rate
verifying admissions ≤ cap; kill Redis mid-test (degraded mode);
kill edge nodes (stranding bound); clock-skew injection; hot-key test.

### Proven patterns (not invented here)
- Token bucket / GCRA: classic traffic shaping (GCRA is the ATM Forum
  standard algorithm; token buckets are used by major API gateways).
- Sliding-window counter: popularised by Cloudflare's rate-limiting
  write-ups as the memory/accuracy compromise vs. sliding log.
- Atomic check-and-decrement in Redis Lua: the standard documented
  pattern for distributed limiters (single-threaded script execution).
- Leasing/batching to cut coordination: same principle as batching in
  distributed counters and Kafka producer batching — trade a bounded,
  quantified error for orders-of-magnitude less coordination.

## 9. What I would build first (MVP order)

1. Per-client GCRA in the gateway (local state, consistent hashing).
2. Global leased bucket (Redis Lua) with chunk tuned by node count.
3. `429 + Retry-After`, per-endpoint costs, dashboards (admissions,
   rejections, lease rate, stranded estimate).
4. Degraded-mode fallback + game-days (kill Redis, kill nodes).

## 10. Honest limits

- The prototype proves logic and invariants, not production capacity:
  no real Redis, network, or gateway was load-tested here.
- Leasing gives a hard global cap and bounded under-admission, but
  **not fairness** by itself: a hot/compromised node can drain the
  pool. Per-client quotas, per-node lease caps and node authentication
  are required layers, not optional extras.
- The sliding-window counter is approximate (2× worst-case overshoot shown
  above). GCRA/keyed/log state is offset-based, so huge clock values
  no longer break the cap, but elapsed-time differences still inherit
  the clock's own float resolution — use a monotonic clock.
- Rollback primitives (`credit`/`refund`/`return_tokens`) are bounded
  by prior consumption/grants but cannot distinguish rolling back an
  unserved request from refunding a served one; they are trusted
  internal accounting, never client-facing. Production lease reclaim
  is TTL + fencing with per-node outstanding tracking, not a return RPC.
- Slotted retry hints trade a bounded delay (`chunk/rate`, capped by
  the node's staleness cap) for central-load protection under
  saturation; a synchronised cooldown can transiently idle central
  tokens for up to the cap. Jitter and chunk sizing bound this.
- Under network partition there is no hard global cap with
  availability; §5 states the trade-off instead of hiding it.
