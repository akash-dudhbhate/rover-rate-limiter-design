# Attack Scenario Catalog — Rounds 6 + 11

Harness: `prototype/attack_scenarios.py` (`cd prototype && python3
attack_scenarios.py`, exit 0 iff zero invariant violations).

## Counting rule (honest)

A scenario is a **distinct combination** of family × input/actor
class × starting state × timing × concurrency/failure mode, with a
stated invariant that is actually checked when the scenario executes.
Changing only a seeded random value inside one template is **not** a
new scenario and is not counted here. These scenarios are counted
**separately** from the seeded generated unit-test cases in
`test_option3_fuzz_10k.py` (10,800 seeded cases + 1 meta-test) and
from the 145 hand-written tests. Scenario IDs are deduplicated by
construction and asserted unique in the harness.

## Coverage matrix (full factorial within each family)

| Family | Dimensions | Distinct scenarios | Invariant checked |
|---|---|---:|---|
| token_bucket | cost_class(8: unit/fractional/tiny/burst_exact/over_burst/Decimal/Fraction/evil-int-subclass) × state(4: full/partial/empty/near_empty) × timing(6: same/partial_refill/full_refill/backwards/huge_jump/negative_epoch) × concurrency(2: single/threaded) | 384 | admitted cost ≤ burst + rate·elapsed (refill capped); invalid cost raises; hint finite |
| gcra | cost_class(6) × state(4) × timing(6) × concurrency(2) | 288 | admitted ≤ burst + rate·elapsed; invalid cost raises |
| keyed | key_class(6: normal/bytes-twin/unicode-composed/unicode-decomposed/evil-str-`__len__`/overlong) × registry_state(4: empty/has_key/full_active/full_expired) × timing(4) × actor(2: same-key repeat/fresh-key spray) | 192 | registry ≤ cap; per-key admissions bounded; spray never evicts active keys; invalid keys raise |
| sliding | limiter_type(2: counter/log) × state(4) × timing(6) × attempt_class(3) | 144 | log exact bound; counter documented-approximation bound; hint > 0 while rejecting and advancing raw clock by hint admits |
| hierarchical | global_state(3) × perkey_state(3) × timing(4) × concurrency(2) | 72 | admissions ≤ per-key bound; hint finite |
| leased | topology(3: single/multi/hot node) × chunk_class(4: 1/<burst/=burst/>burst) × centre_state(4: full/empty/trickle/returned) × failure(4: none/broken-clock/broken-rng/zero-release-loop) | 192 | total admitted and net grants ≤ bucket bound; zero-release loop does not hammer centre |
| input_validation | component(8) × bad_value_class(8: NaN/inf/negative/zero/bool/string/huge-int/Decimal-smuggle) | 64 | every combination raises `ValueError` |
| replay_state | operation(8: credit/refund/return/release repeat, peek-future, copy, pickle, credit(0)-future) × state(4) × timing(4) | 128 | replay/idempotency never mints beyond bound; copy/pickle refused |
| reentrancy_slots (round 11) | callback(4: clock-allow/rng-allow/rng-release during lease, anonymous lease() spray) × centre_state(4: full/partial/empty/returned) × timing(4) | 64 | stranded ≤ chunk per node; no per-rejection central hammering; admissions within bucket bound; refilled centre admits (slot queue not poisoned) |
| **Total** | | **1,528** | |

## Results (26 Dec 2026, local run)

- Scenarios executed: **1,528** (1,464 round-6 + 64 round-11;
  round-11 family 0 violations after its fixes — the bugs it pins
  were reproduced first by hand probes, see CHANGELOG)
- Invariant violations on first run: **20**, all one bug class —
  sliding counter/log retry hints did not include clock skew after a
  backwards step, so advancing the raw clock by the hint still
  rejected. Root cause generalised to every limiter's `retry_after`
  (token/GCRA/keyed/hierarchical/central had the same flaw; the
  sliding family was where the matrix exposed it). Fixed via
  `_skew_adjusted_hint`; regression test
  `test_retry_hint_includes_clock_skew_after_step_back`.
- Invariant violations after fix: **0** (harness exit 0).
- Bugs fixed from this catalog: 1 bug class (skew-inclusive hints).
  The other round-6 bugs were found by the 10 manual attacker
  rounds and are pinned by regression tests in
  `test_rate_limiter_hardening.py::TestRound6Audit`.

## Infeasible / not padded

- Real multi-process/network scenarios (Redis Lua atomicity, node
  death mid-lease, network partition) cannot execute in this
  stdlib-only local prototype; they are design-doc failure modes,
  marked not-proven in `TESTING.md`, not counted here.
- Timing races that need a second process or real clock jitter are
  covered only in their deterministic single-process form
  (threaded attempts, blocking-clock interleavings in the
  hand-written tests).
