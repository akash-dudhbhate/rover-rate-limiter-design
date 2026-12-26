# Rover Challenge — 100M/Minute Rate Limiter

[![Tests](https://github.com/akash-dudhbhate/rover-rate-limiter-design/actions/workflows/tests.yml/badge.svg)](https://github.com/akash-dudhbhate/rover-rate-limiter-design/actions/workflows/tests.yml)

**Do not check a central counter per request.** Edge nodes lease chunks of tokens from a central atomic store (Redis + Lua) and admit locally: total admissions never exceed the global limit, central load drops by the chunk size, and the only error is bounded under-admission, proved in the design doc.

> **Proof, one command:** `cd prototype && python3 -m unittest test_rate_limiter test_rate_limiter_hardening test_option3_fuzz_10k`
> → **10,946 tests pass** (stdlib only, seeded generated cases).
> Benchmark: `python3 benchmark_rate_limiter.py`

By Akash Dudhbhate. This is Option 3 of the Rover system-design
challenge, built completely as supporting work. The main submission
(Option 2 — 1 TB/Day Webhooks) is in
[rover-webhooks-design](https://github.com/akash-dudhbhate/rover-webhooks-design),
which also holds the combined suite and the requested AI chat history:
[`ai-chat-history.html`](https://github.com/akash-dudhbhate/rover-webhooks-design/blob/main/ai-chat-history.html)
(verbatim, 22 Dec 2026) plus
[`AI-HISTORY-SUPPLEMENT.md`](https://github.com/akash-dudhbhate/rover-webhooks-design/blob/main/AI-HISTORY-SUPPLEMENT.md)
(labelled summary through 25 Dec 2026).
One design per repository, not all in one.

## Contents

- `OPTION3-rate-limiter.md` — design: requirements, math, architecture, failure
  table, trade-offs, honest limits.
- `prototype/rate_limiter.py` — stdlib-only logic prototype.
- `prototype/test_rate_limiter.py` — hand-written invariant tests.
- `prototype/test_rate_limiter_hardening.py` — audit regression tests:
  rejection/partial-grant negative caching with slotted retry hints,
  lease release, key-spraying bounds, layered-limit atomicity,
  adversarial input (incl. huge clock values), chunk sizing.
- `prototype/test_option3_fuzz_10k.py` — 10,000+ generated
  property/fuzz tests, seeded and deterministic.
- `prototype/benchmark_rate_limiter.py` — benchmark.
- `prototype/attack_scenarios.py` — 1,528 distinct combinatorial
  attack scenarios (families × input/state/timing/concurrency/
  failure), executed with invariant checks; catalog in
  `ATTACK-SCENARIOS.md`. Counted separately from generated tests.
- `prototype/benchmark_load.py` / `benchmark_state_store.py` —
  load/latency-percentile and local SQLite state-store harnesses.
- `TESTING.md` — company-style testing coverage matrix with
  done / not-applicable / not-proven status per testing type.
- `docs/` — documentation index, branching, project board, roadmap.

## Project

- Branches: `main` stable/protected, `dev` integration, short-lived
  `feature/*` / `fix/*` / `docs/*` via PR — [`docs/branching-and-releases.md`](docs/branching-and-releases.md)
- Tracking: GitHub Projects board, labels, milestones, issue and
  comment conventions — [`docs/project-board.md`](docs/project-board.md)
- Contributing: [`CONTRIBUTING.md`](CONTRIBUTING.md) ·
  Security: [`SECURITY.md`](SECURITY.md) ·
  Conduct: [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) ·
  Changelog: [`CHANGELOG.md`](CHANGELOG.md)

Honest reading: the tests prove the logic is correct and cheap —
not production capacity against real infrastructure. See
[`docs/roadmap.md`](docs/roadmap.md) for what real-infra evidence
would come next.

## License

[MIT](LICENSE) © 2026 Akash Dudhbhate.
