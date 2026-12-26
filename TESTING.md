# Testing Coverage Matrix

Scope: stdlib-only Python prototype (`prototype/rate_limiter.py`) for
the 100M-requests/minute rate-limiter design. No UI, no network
service, no database in the prototype itself; production equivalents
(Redis Lua, gateway nodes) are design-doc claims, marked
**not proven** where local evidence cannot establish them.

Status key: **done** = executed locally with evidence below;
**N/A** = not applicable, reason given; **not proven** = closest
honest local equivalent done, production claim not established;
**not run** = tool/infra unavailable, reason given.

Headline counts (26 Dec 2026 local runs, Python 3.12.3):
**10,946 unit tests pass** = 145 hand-written (21 invariant +
124 audit/hardening regression) + 10,801 generated (10,800 seeded
cases registered as individual methods + 1 count meta-test).
**1,528 distinct combinatorial attack scenarios** executed separately
(`ATTACK-SCENARIOS.md`), 20 invariant violations found on first run
(one bug class), 0 after fix; round-11 family (64) 0 violations. Benchmark machine is a shared/slow
VM; absolute numbers vary with load — re-run the harnesses.

## Static analysis / code quality

| Type | Status | Command / evidence | Result |
|---|---|---|---|
| Byte-compile | done | `python3 -m py_compile prototype/*.py` | OK |
| Import warnings as errors | done | `python3 -W error -c "import rate_limiter"` | OK |
| Lint (ruff/flake8) | not run | not installed in this environment; no installs performed | — |
| Type checking (mypy/pyright) | not run | not installed; annotations exist but are unchecked | — |
| SAST (bandit) | not run | not installed; manual code audit instead (below) | — |
| Secrets scan | done (grep equivalent) | grep for key/secret/password assignments, private-key headers, AKIA pattern over `*.py`/`*.md` | no matches |
| Dependency / supply-chain | done | imports are stdlib only (`hashlib, itertools, math, random, threading, time, collections, concurrent.futures, dataclasses, decimal, fractions`); no requirements/pyproject | zero third-party dependencies to audit; pip-audit N/A |
| Manual code audit | done | 10 attacker rounds (below) + prior audit rounds documented in module docstring/CHANGELOG | bugs found and fixed each round |

## Functional testing

| Type | Status | Evidence | Result |
|---|---|---|---|
| Unit | done | `test_rate_limiter.py` (21), `test_rate_limiter_hardening.py` (124) | pass |
| Component | done | per-class tests for all 8 limiter/store classes | pass |
| Integration | done (in-process) | HierarchicalLimiter layer composition, CentralLeaseStore+LeasedNodeLimiter, simulate_distributed | pass |
| Contract | done (local API) | documented invariants asserted: never overshoot, hint-advance-admits, bounded stranding, fail-closed registry | pass |
| System / E2E-equivalent | not proven | closest equivalent: `simulate_distributed` 50 nodes × 20k requests, leased benchmark 1M checks | local only; no real gateway/Redis E2E exists |
| Regression | done | every audit bug has a named regression test (124 hardening tests) | pass |
| Smoke | done | import + one-command suite + benchmarks run end-to-end | pass |
| Acceptance | done (design criteria) | burst/refill/retry, zero overshoot, bounded under-admission, chunked central load asserted vs design doc §8 | pass locally |
| Exploratory | done | 11 attacker rounds + 1,528-scenario matrix (below) | bug classes fixed rounds 6 and 11 |

## Property / fuzz / combinatorial / boundary

| Type | Status | Evidence | Result |
|---|---|---|---|
| Property-based | done | seeded model traces vs reference models (token/GCRA/sliding/leased/concurrency), random-op invariant + hint-advance property tests in hardening suite | pass |
| Fuzz (generated cases) | done | `test_option3_fuzz_10k.py`: 10,800 seeded cases, per-case seed in name, meta-test asserts count | pass |
| Combinatorial / pairwise | done (full factorial) | `attack_scenarios.py`: 1,528 distinct scenarios, families × dimensions in `ATTACK-SCENARIOS.md` | 20 violations → 1 bug class → 0; round-11 family 0 |
| Boundary / equivalence | done | burst-exact, cost=burst, window boundary, epsilon boundaries, huge/tiny magnitudes (2**54, 2**200, subnormal) in hardening tests | pass |
| Negative | done | NaN/inf/bool/string/huge-int/Decimal-smuggle/subclass-smuggle inputs raise `ValueError` (64-scenario family + hardening tests) | pass |
| Mutation-style | done | 6 hand mutations on a copy (epsilon, registry cap, negative cache, subclass snapshot, skew hint, copy guard) run against hand-written suite | 6/6 killed |
| Mutation tool (mutmut etc.) | not run | not installed; hand mutations are the honest equivalent | — |

## Concurrency / failure / recovery

| Type | Status | Evidence | Result |
|---|---|---|---|
| Concurrency / race | done | threaded exact-burst tests, seeded concurrency cases (400 generated), threaded scenario modes, blocking-clock interleaving test for hierarchical retry | pass |
| Deadlock | done | re-entrant clock callback tests (RLocks), thread-join timeouts in scenario harness | pass |
| Idempotency / replay | done | credit/refund/return/release repeat, peek-future, copy/pickle refusal, credit(0) no-op (128-scenario family) | pass |
| Failure / chaos (local) | done | broken clock (NaN/inf/raising/mutating), broken RNG, exception-path rollback tests | pass |
| Recovery / restore | not proven | no persistence layer; copy/pickle of state is refused by design (restored snapshot = mint risk); recreate-and-refill is the documented path | design decision, tested |
| Migration / rollback | N/A | no schema/persisted state in prototype; SQLite harness is throwaway benchmark data | — |
| Node death / partition | not proven | stranding bound proved in-process; real node kill/partition needs infra | design-doc claim only |

## Performance

Local single-process Python, shared VM — proves O(1) shape and
relative costs, **not** production capacity. Re-run:
`python3 benchmark_rate_limiter.py`, `benchmark_load.py`,
`benchmark_state_store.py` (all in `prototype/`).

| Type | Status | Headline result |
|---|---|---|
| Benchmark (throughput) | done | token-bucket ~55k checks/s, GCRA ~93k/s, sliding-ctr ~98k/s, sliding-log ~276k/s, keyed ~80k/s, hierarchical ~26k/s (exact-rational accounting); leased ×50 nodes 1M checks ~2.25M/s with 1,000 central lease calls; 100k rejections = 1 central call |
| Load (latency percentiles) | done | steady token allow p50 12.5µs p95 18.8µs p99 26.9µs (~73k ops/s incl. timing overhead) |
| Stress (concurrency) | done | keyed allow ×1/×8/×32 threads: ~104k/64k/59k ops/s; p95 latency degrades under GIL contention (12µs → 1.0ms → 6.2ms) — Python threading limit, stated plainly |
| Spike | done | key-spray rejection spike vs full 10k registry: 50k sprays ~12k ops/s, p50 5.6µs p95 213µs (bounded eviction scans); entries expiring during the spike admit some sprays (17,712/50,000 rejected) |
| Soak | done (short) | 5s token-bucket soak ~74k ops/s, p99 23.8µs sampled; long-duration soak not run |
| Scalability / capacity | done (local) | keyed allow with 1k/10k/100k resident keys: ~79k/79k/98k ops/s, p95 ~12.5µs flat — O(1) in key count locally |
| Database speed | done (SQLite model) | see below |
| Production load (100M/min) | not proven | sharding arithmetic in design doc; no multi-node infra run |

### Database-speed harness (local model, NOT production proof)

`prototype/benchmark_state_store.py`: SQLite file, WAL,
`synchronous=NORMAL`, table `limiter_state(key_hash BLOB PRIMARY
KEY, debt, updated_at)` + index on `updated_at`, dataset
**100,000 keys** (9.8 MB), 20,000 ops per measurement:

| Operation | Throughput | p50 | p95 | p99 |
|---|---:|---:|---:|---:|
| Lookup (PK select) | 135k ops/s | 7.4µs | 8.0µs | 18.5µs |
| Lookup miss | 132k ops/s | 7.5µs | 8.1µs | 19.5µs |
| Update (debt+=1, commit each) | 33k ops/s | 27.4µs | 42.4µs | 73.4µs |
| Insert new key (commit each) | 28k ops/s | 26.8µs | 53.9µs | 75.2µs |
| Txn check-and-update (BEGIN IMMEDIATE) | 41k ops/s | 21.3µs | 31.5µs | 47.3µs |
| Expiry sweep (index range count, 2k ops) | 341 ops/s | 2.89ms | 3.11ms | 4.32ms |

This models the shape/cost of per-key state operations only. It is
**not** production Redis/Postgres/Kafka proof: no network,
replication, failover, or multi-writer contention.

## Security

Threat model (STRIDE/abuse-case, prototype scope): spoofing —
client identity is the caller's key; keys are SHA-256 digested,
length-capped, raw keys never stored. Tampering — state duplication
via copy/pickle refused; rollback primitives bounded by prior
consumption/grants and documented trusted-internal. Repudiation —
no audit log in prototype (not proven, see observability).
Information disclosure — digests only, no raw API keys in memory.
DoS — registry hard cap + bounded eviction scans, negative caching,
simulation size caps, exact-precision caps, key length cap.
Elevation — no authn/authz in a library prototype; credit/refund/
return are trusted-internal and must not be client-exposed
(documented at each API).

| Area | Status | Evidence |
|---|---|---|
| Authn/authz boundaries | N/A (library) | no principals; trusted-internal primitives documented |
| Injection / encoding | done | keys digested as exact UTF-8 bytes; surrogate keys rejected; canonicalisation (NFC/case) documented as caller duty |
| DoS / resource exhaustion | done | key spray, slot spray, huge-int/Decimal/Fraction precision, log limit cap, sim caps — hardening + scenario tests |
| Timing / token / crypto | done (local) | SHA-256 key digests (hash-flooding resistant); no tokens/secrets handled; constant-time comparison N/A (no secret comparison) |
| Audit-log tampering | not proven | no audit log exists in prototype |
| Replay | done | bounded single-use refund, bounded credit/return, idempotent release |
| Privilege escalation | done (local) | subclass/TOCTOU smuggling closed by input snapshotting |
| Data integrity / reconciliation | done | granted−returned accounting exact; admitted+stranded=granted invariants in generated cases |
| Privacy / PII | done | raw keys not stored (digest only, tested) |
| Dependency / supply-chain | done | stdlib only, zero third-party deps |

## Compatibility / observability / CI

| Type | Status | Evidence |
|---|---|---|
| Compatibility | not proven | CI matrix declares Python 3.11/3.12/3.13 (`.github/workflows/tests.yml`); only 3.12.3 executed locally in this pass |
| Observability / logging / metrics | not proven | counters exposed (`lease_calls`, `granted_total`, `admitted/rejected/stranded`); no logging/metrics pipeline in prototype |
| CI reproducibility | done (config) | workflow runs the one-command suite, stdlib only, no installs; deterministic seeds/fake clocks |
| UI / browser / accessibility / localization / UAT | N/A | no UI or user-facing surface in this prototype |

## Attack rounds (summary)

11 rounds (round 11: re-entrant lease nesting stranded 2×chunk,
anonymous lease() slot poisoning, saturated virtual time disabling
the negative cache, Decimal precision-conversion CPU, sliding
counter worst case 2× not 1.6× — all fixed; skew/partition,
hierarchical fairness, GCRA↔token equivalence, canonicalisation,
active-victim eviction, central concurrency: no bug): (1) subclass/TOCTOU numeric smuggling — bug, fixed;
(2) bypass via Decimal/Fraction/float/str/bytes subclasses — bug
class closed, IntEnum preserved; (3) re-entrant clock deadlock +
release double-spend — bug, fixed; (4) zero-release negative-cache
bypass — bug, fixed; (5) copy/pickle state duplication — bug,
fixed; (6) eviction shielding by >128 active entries — bug, fixed
(scan rotation); (7) sliding-counter hint at negative huge clock —
bug, fixed; (8) hierarchical retry_after race — bug, fixed;
(9) hint-advance + random-op invariant properties — no bug
(4,800 probe trials), property tests added; skew-hint bug then
found by the scenario matrix and fixed; (10) exact-precision CPU /
mutating-op clock commit / unicode keys / shared layers —
credit(0) clock-commit bug fixed, rest documented trade-offs.
Never claim bug-free: remaining negatives are listed in the design
doc and audit report (approximate sliding counter, slot hints are
advisory not reservations, spray can block new keys until expiry,
exact-precision inputs cost up to ~0.6ms/op at the cap).
