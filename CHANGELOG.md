# Changelog

All notable changes to this repository are recorded here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versions are submission milestones, tagged on `main`.

## [Unreleased] — on `dev`

- Round-11 adversarial audit (local; fresh surfaces: leased-node
  clock skew/partition-heal, hierarchical fairness, GCRA↔token
  equivalence fuzz, fractional/over-burst costs, hint monotonicity
  under clock steps, key canonicalisation, active-victim eviction,
  precision CPU, central lease concurrency, sliding boundary
  bursts — no bug on those, equivalence pinned by a seeded test):
  a re-entrant allow() from a clock/rng callback *during* a node's
  lease nested a second lease, stranding 18 at chunk=10 and
  starving another node at burst=15 (one lease in flight now;
  re-entrant release during it is a no-op); 1,000 anonymous
  lease() calls (hint discarded) poisoned the slot queue, a
  legitimate node's hint reaching ~10,000s and still rejecting at
  t=100 with the centre full (lease() no longer slots; sprayed
  lease_with_hint ids still extend the queue, bounded by the node
  staleness cap); virtual time saturated at ~2*float-max rounded
  the negative-cache wait to nothing (10 rejections = 10 central
  calls; centre hint 5e-324 for a 10s refill wait) — saturated
  waits block until the clock advances and hints never under-report
  the refill wait; Decimal precision conversion burned up to 70ms
  (float) / 48s (Fraction) per absurd input before the cap
  rejected it — coefficients are normalised to 20k digits at
  snapshot (trailing zeros strip exactly), Fraction bits screened,
  key/node_id length checked before subclass snapshot copies;
  sliding-counter worst case corrected from 1.6x to the achievable
  2x bound; jittered Retry-After for Decimal('1e-400') returned 0,
  below its base. 10,946 tests pass (145 hand-written + 10,801
  generated incl. meta-test); 1,528 attack scenarios, 0 violations.

- Round-6 adversarial audit (10 attacker rounds + 1,464 distinct
  combinatorial attack scenarios in `prototype/attack_scenarios.py`,
  catalog `ATTACK-SCENARIOS.md`, counted separately from generated
  tests): numeric inputs snapshotted to plain builtin values (int
  subclass with lying comparisons smuggled cost=-100 and minted 105
  admissions at burst 5; mutating numbers.Real validated at rate
  1.0/cost 1/clock 0 and accounted at 1e9/0/inf; str subclass
  __len__ bypassed the key cap); re-entrant clock callbacks no
  longer deadlock (RLocks) and node release/allow are
  re-entrancy-safe (no double-spend/stranding); zero-balance
  release() no longer clears the negative cache (release/allow
  loop hammered the centre); copy/pickle of limiter state refused
  (shallow copy duplicated balances); keyed eviction scan rotates
  live shields so expired entries cannot hide forever; sliding
  counter retry delta clears its boundary epsilon (hint lied at
  now=-1e9, window=1e6); hierarchical retry_after taken under the
  allow() lock (racing allow made the hint return 0.0 while
  rejecting); retry hints include clock skew after a backwards
  step (20 scenario violations, one bug class); credit(0) is a
  true no-op (future-clock credit(0) banked refill). Added
  `TESTING.md` coverage matrix, load/latency and SQLite
  state-store benchmark harnesses. 10,938 tests pass
  (137 hand-written + 10,801 generated incl. meta-test).

- Round-5 adversarial audit: constructors/leases that read the
  clock twice (keyed probe + registry, central bucket + virtual
  time, lease floor + debit) could mint a second burst or double a
  slot hint when the clock stepped between reads — one read each
  now. Exact burst below 1 floating to 1.0 was accepted, then
  leased 0 forever while `retry_after()` raised — rejected.
  Retry hints were the exact float quotient, so advancing by the
  hint often still rejected (sliding log ~24% of seeded trials;
  new keys in a full registry looped on sub-tick hints) — hints
  now carry a rounding delta + one clock tick and never overflow
  to inf; sliding-counter window alignment is exact rational.
  Repeated sliding-log peeks rescanned the expired prefix every
  call (~30ms at 200k entries) — cached/resumed, list+head
  storage. Key-spray rejection scans computed exact-rational decay
  per scanned entry — float-screened with exact fallback.
  Central return accounting is exact (float report overstated
  returned tokens at 2**54). 10,925 tests pass.

- Round-4 adversarial audit: double-double state (~106-bit dynamic
  range) was bypassable — a 2**100 increment at burst 2**200 made
  unit costs vanish again in token/GCRA/keyed/central-lease
  accounting, and subnormal costs vanished after a 2**-60 cost at
  burst 1. Accounting state is now exact rational
  (denominator-bounded, conservatively rounded); virtual-time state
  keeps compensated pairs. Also: fractional-burst epsilon lease no
  longer crashes with ValueError, tiny-window sliding counter resets
  instead of denying forever after a huge clock jump (retry hint
  advances at least one clock tick), token Retry-After no longer
  underflows to a lying 0, sliding-log retry cancellation fixed,
  virtual-time renormalisation overflow no longer poisons log
  expiry with NaN, hierarchical rollback / node release / lease
  hint exception paths no longer lose tokens, keyed refund after
  decay returns the amount actually removed. 10,916 tests pass.

- Follow-up adversarial audit: float-spacing minting through
  magnitudes other than the clock closed with compensated
  (double-double) state — huge burst (unit costs rounded away at
  burst 2**54), tiny/Decimal/Fraction costs (zero-cost smuggling,
  flat-epsilon free admissions), GCRA/keyed large-cost jump then
  unit costs, huge elapsed virtual time rounding lease hints to 0
  (negative cache disabled), slot queue beyond float range staying
  inf, extreme clock range poisoning hints with NaN. Integer
  arguments validated exactly (burst 2**54-1 was stored as 2**54);
  peeks commit no future state; slot-registry exhaustion evicts
  the oldest slot instead of inflating legitimate nodes' hints;
  jittered Retry-After cannot overflow to inf; rng exceptions
  sanitised; sliding-counter extreme clock jump no longer crashes.
  10,903 tests pass.
- Third adversarial audit: Decimal inf/zero smuggling closed
  (validation on converted floats, burst/rate and burst*interval
  must be representable), GCRA epsilon scaled to the emission
  interval (high-rate overshoot), GCRA skew clamp from construction,
  keyed clock read inside the shard lock (stale-reading concurrency
  mint), cross-shard expired-entry eviction (new keys no longer
  starved by dead entries in other shards), per-node lease slots
  (no slot-queue inflation from early retries), broken-rng output
  sanitised, release() clears the negative cache, sliding-counter
  huge-clock/retry-after fixes. 10,888 tests pass.
- Second adversarial audit: partial (trickle) lease grants no longer
  hammer the central store under saturation (slotted retry hints),
  per-key registry cap is exact in total (not per-shard ceil), expired
  entries behind an active LRU head are evicted, `retry_after` is
  never 0 while a full registry rejects, credit/refund/return are
  bounded by prior consumption/grants, and GCRA/keyed/log state is
  offset-based so huge clock values cannot admit without limit.
- Audit hardening: rejection-path negative caching (rejected requests
  no longer hammer the central store), lease `release()`, bounded
  per-key GCRA registry (key-spraying), atomic global+per-key layered
  limits, exact sliding-window log, GCRA cost support, adversarial
  input/clock validation, simulation resource caps, constraint-based
  chunk sizing, jittered Retry-After.
- Pack is now standalone: design doc and prototype included (README/CI
  previously referenced files not present in this pack).

- Professional repository structure: issue/PR templates, CI workflow,
  contributing/security/conduct docs, `docs/` index, branch and
  project-board conventions.

## [1.0.0] — 2026-12-22

### Added
- Option 3 design (`OPTION3-rate-limiter.md`) with tested stdlib-only prototype.
- 10,822 tests pass at that milestone, including 10,000+ generated property/fuzz
  cases (seeded, deterministic), plus benchmark.
