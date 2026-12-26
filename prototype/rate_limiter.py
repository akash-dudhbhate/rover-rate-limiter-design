"""Proven rate-limiter logic for Rover Option 3: 100M requests/minute.

Stdlib only. Implements, with injectable clocks for deterministic tests:

- TokenBucket            classic burst-tolerant limiter (lazy refill, O(1))
- GCRALimiter            Generic Cell Rate Algorithm: same semantics as a
                         token bucket, one timestamp of state per key
- SlidingWindowCounter   weighted previous-window estimate, O(1) memory
                         (approximate: see its docstring for the error)
- SlidingWindowLog       exact sliding window, list+head, O(1) amortised,
                         O(limit) memory -- only for small per-key limits
- KeyedGCRALimiter       per-client GCRA registry: sharded, LRU-ordered,
                         hard-capped key count (key-spraying cannot grow
                         memory without bound or evict active clients)
- HierarchicalLimiter    global bucket + per-key quota checked as one
                         atomic decision (a rejection by either layer
                         consumes nothing from the other)
- CentralLeaseStore + LeasedNodeLimiter
                         distributed design: a central atomic store (the
                         role Redis + a Lua script plays in production)
                         leases chunks of tokens to N edge nodes; nodes
                         admit locally with zero network hops until their
                         lease runs out. Rejected nodes negative-cache the
                         central store's retry hint instead of hammering
                         it once per rejected request, and unused leases
                         can be returned (release()) instead of stranded.

Bounded-error property of leasing (proved in OPTION3-rate-limiter.md and
exercised by the tests): the central store never grants more tokens than
the global token bucket allows, and a node never admits more than it was
granted, so total admissions NEVER exceed the global limit. The only
error is under-admission: at most N * chunk tokens can be stranded
(leased but unused) at any instant, less whatever release() returns.

Hardening notes (audit fixes, each covered by a regression test):
adversarial numeric input (huge ints, NaN/inf, bools, strings, tiny
windows/rates whose reciprocal overflows) raises ValueError instead of
crashing with OverflowError or silently minting/denying forever; a clock
returning NaN/inf/non-numbers is rejected the same way; the token
bucket's float-epsilon admission carries its <=1e-9 token debt instead
of forgiving it, so the never-overshoot invariant is exact, not
approximate; simulation size is capped so a typo cannot allocate
unbounded threads/memory. GCRA/keyed/log state is stored as offsets
from the last observation, not absolute timestamps, so a huge clock
value (e.g. nanoseconds passed as seconds) cannot make the emission
interval vanish in float rounding and admit without limit. Rollback
primitives (credit/refund/return_tokens) are bounded by prior
consumption/grants; they are trusted internal accounting, not
client-facing APIs (see each docstring).

Third audit (adversarial bug-finder pass): Decimal('1e400')/('1e-400')
no longer smuggle inf/0.0 past validation (all checks run on the
converted float, and burst/rate resp. burst*interval must be
representable); the GCRA admission epsilon scales with the emission
interval (a flat 1e-9s was 1000 tokens at rate 1e12); GCRA clamps
clock skew from construction; the keyed registry reads its clock
inside the shard lock (a stale pre-lock reading minted a second
burst under concurrency) and evicts expired entries across shards
(expired state in another shard no longer blocks new keys forever);
lease slots are tracked per node so early capped retries do not
inflate the slot queue; release() clears the negative cache; broken
rng output is sanitised instead of poisoning retry times.

Follow-up audit: the same float-spacing attack through magnitudes
other than the clock. Token/GCRA/keyed/log/lease state is now
compensated (double-double hi+lo pairs), so a huge burst cannot make
unit costs round away, a tiny cost cannot round to a no-op (and a
Decimal/Fraction cost converting to float 0.0 is rejected, not free),
huge accumulated virtual time cannot round a lease hint to 0, and a
slot queue beyond float range recovers instead of staying inf.
Integer arguments are validated exactly, not through float (burst
2**54-1 was stored as 2**54). Peeks (would_allow/retry_after/
estimate/tokens/len) no longer commit future state, so peeking at a
future clock reading then stepping back mints nothing. Slot-registry
exhaustion evicts the oldest slot instead of pushing legitimate
nodes into inflating anonymous slotting; jittered Retry-After
cannot overflow to inf; an rng that raises is sanitised like one
returning garbage.

Round-4 audit: double-double has only ~106 bits of dynamic range --
an intermediate 2**100 increment at burst 2**200 landed in the lo
word, whose spacing then exceeded 1 and unit costs vanished again
(symmetrically subnormal costs after a 2**-60 cost at burst 1).
Token/GCRA/keyed accounting state is therefore exact rational
(Fraction, denominator-bounded with conservative rounding), while
virtual-time/slot state keeps compensated pairs (its error can only
delay, never mint). Also: fractional-burst epsilon leases no longer
crash, a tiny sliding-counter window survives a huge clock jump,
retry hints never underflow to a lying 0, log retry arithmetic no
longer cancels to 5e-324, virtual-time overflow no longer poisons
log expiry with NaN, and exception paths (hierarchical rollback,
node release, lease hint after grant) no longer lose tokens.

Round-5 audit: constructors that read the clock twice (keyed probe
+ registry, central bucket + virtual time) could mint a second
burst / double a slot hint when the clock stepped between reads;
an exact burst below 1 whose float rounds to 1.0 was accepted and
then leased 0 forever while retry_after() raised; retry hints were
the exact float quotient, so advancing a clock by the hint often
still rejected (float rounding of the quotient and of now+hint,
worst for the sliding log and for new keys in a full registry,
whose expiry check had no epsilon) -- hints now carry a rounding
delta and at least one clock tick, and never overflow to inf;
repeated sliding-log peeks rescanned the whole expired prefix
every call (30ms at 200k entries), now cached/resumed; key-spray
rejection scans computed an exact-rational decay per scanned entry
(~150us per sprayed key at defaults), now float-screened with an
exact fallback near the boundary; central return accounting used
the float credit report and could overstate returned tokens at
huge magnitudes, now exact.

Round-6 audit (see CHANGELOG): numeric inputs are snapshotted to
plain builtin values before any comparison/conversion -- an int
subclass overriding __lt__/__gt__ smuggled a negative cost past
validation and minted a burst many times over, a registered
numbers.Real whose __float__ changed between calls validated at
one rate/cost/clock reading and accounted at another, and a str
subclass overriding __len__ bypassed the key length cap. Locks
are re-entrant and node release/allow are re-entrancy-safe (a
clock callback touching its own limiter deadlocked, and would
have double-spent a release once it did not); a zero-balance
release no longer clears the negative cache (release/allow
loop hammered the centre); limiter objects refuse copy/pickle
(a shallow copy duplicated a node's leased balance); the keyed
eviction scan rotates live entries so >scan-budget active
shields cannot hide expired entries forever; the sliding
counter's retry delta clears its boundary epsilon at negative
huge clock readings; hierarchical retry_after is taken under
the same lock as allow().

Round-11 audit: a re-entrant allow() from a clock/rng callback
*during* a node's lease nested a second lease, stranding up to
2*chunk on one node (starving others) and hammering the centre
on rejections; one lease in flight per node now, re-entrant
release during it is a no-op. Anonymous lease() calls (hint
discarded) no longer extend the slot queue and poison honouring
nodes' hints. Virtual time saturated at ~2*float-max rounded
the negative-cache wait to nothing (one central call per
rejection); a saturated wait now blocks until the clock next
advances, and the centre's hint never under-reports the refill
wait. Decimal/Fraction precision is screened before float()
conversion (a 1M-digit Decimal cost burned ~20ms per rejected
allow() before the exact-precision cap rejected it), and key /
node_id length is checked through the base class before any
subclass snapshot copy. The sliding counter's worst case is
2x the limit in a window span, not the 1.6x one trace showed.
"""

from __future__ import annotations

import hashlib
import itertools
import math
import random
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from decimal import MAX_EMAX, MIN_EMIN, Decimal, localcontext
from fractions import Fraction

_EPS = 1e-9
_MAX_SIM_NODES = 10_000
_MAX_SIM_REQUESTS_PER_NODE = 10_000_000
_MAX_SIM_TOTAL_REQUESTS = 50_000_000
_MAX_LOG_LIMIT = 1_000_000
_MAX_KEY_LEN = 256
_EVICT_SCAN = 128  # bounded LRU scan for expired entries (O(1))
_EVICT_SCAN_ELSEWHERE = 32  # cross-shard scan budget (spray CPU bound)
_MAX_SLOT_NODES = 10_000  # per-node lease-slot registry cap (memory bound)
_NODE_IDS = itertools.count(1)  # unique LeasedNodeLimiter identities
_MAX_EXACT_BITS = 16_384  # exact-rational input precision cap (DoS bound)
_MAX_FLOAT_DECIMAL_DIGITS = 20_000  # float() conversion cost screen (below)
_MAX_FLOAT_FRACTION_BITS = 65_536
_MAX_STATE_DENOM_BITS = 8_193  # exact-state denominator cap (see _bound_*)
_FLOAT_MAX = 1.7976931348623157e308
_FRACTION_ZERO = Fraction(0)
_FRACTION_ONE = Fraction(1)


def _snapshot_number(value):
    """Plain builtin copy of a numeric argument, or None if rejected.

    Only exact int/float/Fraction/Decimal are trusted as-is: they are
    immutable and every conversion/comparison on them is
    deterministic. int/float *subclasses* are snapshotted through the
    base-class dunder, bypassing overridden __float__/__lt__/__gt__
    (an int subclass with lying comparisons smuggled cost=-100 past
    validation and minted 105 admissions at burst 5; IntEnum and
    float subclasses such as numpy float64 keep working, at their
    true value). Fraction/Decimal subclasses (overridable
    numerator/as_tuple/comparisons) and arbitrary registered
    numbers.Real implementations are rejected: a Real whose
    __float__ returned a different value on each call validated at
    rate 1.0 and accounted at rate 1e9, admitted at cost 0 from an
    empty bucket, and turned a clock reading into inf refill.
    Callers must use the snapshot, never the original object, for
    every later comparison and conversion.
    """
    if isinstance(value, bool):
        return None
    kind = type(value)
    if kind is Decimal:
        # Bound the coefficient before any float()/as_tuple()/
        # Fraction() conversion downstream: float(Decimal with a
        # 1M-digit coefficient) burned up to 70ms (trailing zeros)
        # and Fraction() of it 48s, while the exact-precision cap
        # that would reject it first built a 1M-digit tuple
        # (~20ms). Normalising to 20k significant digits strips
        # trailing zeros exactly (Decimal('1.000...0') -> 1, same
        # value) and rounds beyond 20k digits -- far below the
        # 1e-9 admission epsilon, and exact paths still reject
        # >5k-digit values in _exact. Wide Emax/Emin so huge
        # exponents survive for callers' own range checks.
        if not value.is_finite():
            return value  # inf/NaN/sNaN: float() is cheap, callers
            # reject; normalize() would signal on sNaN instead.
        with localcontext() as ctx:
            ctx.prec = _MAX_FLOAT_DECIMAL_DIGITS
            ctx.Emax = MAX_EMAX
            ctx.Emin = MIN_EMIN
            return value.normalize(ctx)
    if kind in (int, float, Fraction):
        return value
    if isinstance(value, int):
        return int.__int__(value)
    if isinstance(value, float):
        return float.__float__(value)
    return None


def _precision_screen_ok(value) -> bool:
    """Bound float() conversion cost for Decimal/Fraction inputs.

    Decimal coefficients are already bounded by _snapshot_number's
    normalisation (as_tuple() here would itself build a tuple of
    every digit -- ~20ms at 1M digits, the cost being screened).
    Fraction is always reduced, so huge numerator/denominator bits
    are effective precision; bit_length() screens them cheaply
    before float() division. Zero values with absurd exponents
    are not screened here: float() of Decimal('1e-100000000') is
    0.0 immediately; exact paths apply their own exponent cap.
    """
    if isinstance(value, Fraction):
        return value.numerator.bit_length() <= _MAX_FLOAT_FRACTION_BITS \
            and value.denominator.bit_length() <= _MAX_FLOAT_FRACTION_BITS
    return True


def _finite_number(value) -> bool:
    """True for a real number representable as a finite float.

    bool/str/None are not numbers here, and huge ints (10**400) are
    rejected, not OverflowError. Decimal is checked through float()
    too: Decimal('1e400').is_finite() is True but float() of it is
    inf, which used to smuggle an infinite rate/burst/clock past
    every check. (Decimal('1e-400') converts to 0.0; constructors
    validate positivity on the converted float, not the Decimal.)
    """
    value = _snapshot_number(value)
    if value is None or not _precision_screen_ok(value):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, ValueError, TypeError):
        return False


def _eps_for_cost(cost) -> float:
    """Admission epsilon for a token cost, scaled to the cost.

    A flat 1e-9-token epsilon is 1e8 free admissions at cost 1e-17
    from an empty bucket (debt only reaches -1e-9 after 1e8 of
    them). Scaling by min(1, cost) keeps the epsilon at most 1e-9
    *of the cost*, like GCRA's rate-scaled epsilon.
    """
    return _EPS * min(1.0, float(cost))


# ------------------------------------------------------- exact rational state
# Token/GCRA/keyed accounting must not lose small increments at any
# magnitude ratio the API accepts: plain float rounded `tokens -= 1`
# at burst 2**54 back to the burst (unlimited admissions), and the
# double-double pair that replaced it still lost unit costs after a
# 2**100 increment at burst 2**200 (the increment landed in the lo
# word, whose spacing then exceeded 1). Exact Fraction state has no
# dynamic-range limit. Two bounds keep it from becoming a DoS:
# inputs with absurd exact precision (a Decimal with 100k digits, a
# Fraction with a 100k-bit denominator) are rejected, and state
# denominators are capped by rounding *conservatively* (balance
# down, debt up) at a 2**-8192 quantum -- far below any float
# increment, and in the direction that can only under-admit.
def _exact(value) -> Fraction:
    """Exact Fraction for a validated finite int/float/Decimal/Fraction."""
    value = _snapshot_number(value)
    if value is None:
        raise ValueError("value must be an int/float/Decimal/Fraction")
    if isinstance(value, Fraction):
        if value.numerator.bit_length() > _MAX_EXACT_BITS \
                or value.denominator.bit_length() > _MAX_EXACT_BITS:
            raise ValueError("value has too much exact precision")
        return value
    if isinstance(value, Decimal):
        _sign, digits, exponent = value.as_tuple()
        if len(digits) > 5_000 or abs(exponent) > 5_000:
            raise ValueError("value has too much exact precision")
        return Fraction(value)
    if isinstance(value, int):
        if value.bit_length() > _MAX_EXACT_BITS:
            raise ValueError("value has too much exact precision")
        return Fraction(value)
    return Fraction(float(value))


def _bound_down(value: Fraction) -> Fraction:
    """Cap state denominator, rounding down (balance: under-admit)."""
    if value.denominator.bit_length() <= _MAX_STATE_DENOM_BITS:
        return value
    scale = 1 << (_MAX_STATE_DENOM_BITS - 1)
    return Fraction(math.floor(value * scale), scale)


def _bound_up(value: Fraction) -> Fraction:
    """Cap state denominator, rounding up (debt: under-admit)."""
    if value.denominator.bit_length() <= _MAX_STATE_DENOM_BITS:
        return value
    scale = 1 << (_MAX_STATE_DENOM_BITS - 1)
    return Fraction(math.ceil(value * scale), scale)


def _float_of(value: Fraction) -> float:
    """Fraction as float: overflow to inf, positive underflow to 5e-324.

    A retry hint that underflows to 0.0 while the limiter still
    rejects is a lying immediate-retry invitation; the smallest
    subnormal is the honest representable floor.
    """
    try:
        result = float(value)
    except OverflowError:
        return math.copysign(math.inf, value)
    if result == 0.0 and value != 0:
        return math.copysign(5e-324, value)
    return result


def _float_cap(value: Fraction) -> float:
    """Fraction as float capped at float max (balances/credits).

    Unlike a retry wait, a balance above float max (exact Decimal
    burst) reporting inf would poison downstream arithmetic; the
    capped value is the honest float approximation.
    """
    result = _float_of(value)
    return math.copysign(_FLOAT_MAX, result) \
        if math.isinf(result) else result


def _retry_hint(wait: float, now: float) -> float:
    """A retry wait that actually admits when the clock advances by it.

    The exact quotient deficit/rate, rounded to float, often lands a
    hair short: advancing `now` by it refills a hair under the
    deficit and the promised retry rejects again (measured: 24% of
    sliding-log trials, and new keys in a full keyed registry, whose
    residual debt then needed a second hint smaller than one clock
    tick -- a hammering loop). Add a relative rounding delta plus
    half a tick at the target reading (covering the rounding of
    now+hint itself, which dominates when now >> wait), guarantee
    the hint moves the clock reading by at least one tick, and cap
    at float max instead of overflowing to an inf Retry-After.
    """
    if wait <= 0:
        return 0.0
    if not math.isfinite(wait):
        return _FLOAT_MAX
    target = now + wait
    if not math.isfinite(target):
        return _FLOAT_MAX
    hint = wait + wait * 1e-15 + 0.5 * math.ulp(target)
    if not math.isfinite(hint) or hint > _FLOAT_MAX:
        return _FLOAT_MAX
    if now + hint == now:  # wait below one tick at this magnitude
        hint = math.ulp(now)
    return hint


def _skew_adjusted_hint(wait: float, raw_now: float,
                        clamped_now: float) -> float:
    """Retry hint honest under a backwards-stepped clock.

    Limiters clamp time at the last seen reading, so a wait computed
    at the clamped reading understates the real wait when the raw
    clock has stepped backwards: drain at t=100, clock back to 0,
    hint 1s, advance raw clock by 1s -- still rejecting, and the
    client hammers with 1s hints for 100s. The hint must include
    the skew (clamped - raw) so advancing the raw reading by the
    hint actually admits.
    """
    skew = clamped_now - raw_now
    if skew <= 0:
        return _retry_hint(wait, clamped_now)
    return _retry_hint(wait + skew, raw_now)


# ------------------------------------------------- compensated (hi+lo) state
# Virtual-time state (sliding-log timestamps, lease slots, node
# negative cache) is kept as a double-double pair: value ~= hi + lo.
# Plain float virtual time after a 1e16 elapsed jump rounded a 0.5s
# lease hint to 0 (the negative cache silently disabled, centre
# hammered per rejection). TwoSum captures each addition's rounding
# error into lo, so increments accumulate instead of vanishing;
# ~106 bits of precision. Residual error here can only delay expiry
# or a retry, never mint admissions, so exact rationals (above) are
# reserved for the accounting state where minting is possible.
def _dd_add(hi: float, lo: float, delta: float) -> tuple[float, float]:
    """(hi+lo) + delta as a renormalised pair. delta must be finite."""
    s = hi + delta
    if not math.isfinite(s):
        if not math.isfinite(hi):
            return hi, lo
        # Overflow past float max (slot queue / virtual time beyond
        # 1.8e308): pin hi at float max and carry the rest in lo, so
        # the pair still represents ~2x float max and differences
        # (hints) recover as time advances, instead of inf forever.
        hi_new = math.copysign(1.7976931348623157e308, s)
        lo_new = ((hi - hi_new) + delta) + lo
        if not math.isfinite(lo_new):
            lo_new = math.copysign(1.7976931348623157e308, lo_new)
        return hi_new, lo_new
    bb = s - hi
    lo = lo + ((hi - (s - bb)) + (delta - bb))  # exact rounding error
    t = s + lo
    if t == s:
        return s, lo
    if not math.isfinite(t):
        # Renormalisation overflow: s is finite but s+lo exceeds float
        # max (lo carried a beyond-range total, delta pulled s back
        # into range). Returning (inf, -inf) poisoned every later
        # comparison with NaN -- log entries never expired. Pin hi
        # at float max and carry the remainder in lo, as above.
        hi_new = math.copysign(_FLOAT_MAX, t)
        if abs(s) >= abs(lo):
            lo_new = (s - hi_new) + lo
        else:
            lo_new = (lo - hi_new) + s
        if not math.isfinite(lo_new):
            lo_new = math.copysign(_FLOAT_MAX, lo_new)
        return hi_new, lo_new
    if abs(s) >= abs(lo):
        return t, (s - t) + lo
    return t, (lo - t) + s


def _uniform(rng, low: float, high: float) -> float:
    """rng.uniform(low, high) with the output sanitised to [low, high].

    A broken/adversarial rng returning NaN used to poison a node's
    next-lease time forever (every comparison with NaN is False);
    returning a large negative value cancelled the negative cache and
    restored per-request central hammering; returning inf/negative in
    jittered_retry_after broke its never-retry-early bound. Out-of-
    range output is clamped, non-finite output becomes `high` (the
    safest, longest wait), never trusted raw. An rng that *raises*
    is sanitised the same way instead of escaping allow().
    """
    try:
        value = rng.uniform(low, high)
    except Exception:
        return high
    value = _snapshot_number(value)
    if value is None or not _finite_number(value):
        return high
    try:
        value = float(value)
    except (OverflowError, ValueError, TypeError):
        return high
    if not math.isfinite(value):
        return high
    return min(max(value, low), high)


def _positive_int(value, name: str, maximum: int | None = None) -> int:
    """Validate an integral argument (integral floats accepted).

    Exact for int/Decimal/Fraction: converting through float first
    rounded burst 2**54-1 up to 2**54 (a token more than configured)
    and cost 2**53+1 down (a cheaper admission than charged). The
    magnitude cap preserves the old float-range rejection boundary
    (huge ints raise ValueError, never OverflowError or a giant int
    allocation from Decimal('1e1000000')).
    """
    error = ValueError(f"{name} must be a positive integer"
                       + (f" <= {maximum}" if maximum else ""))
    value = _snapshot_number(value)
    if value is None or not _precision_screen_ok(value):
        raise error
    if isinstance(value, int):
        exact = value
    elif isinstance(value, Decimal):
        if not value.is_finite() or value.adjusted() > 308 \
                or value != value.to_integral_value():
            raise error
        exact = int(value)
    elif isinstance(value, Fraction):
        if value.denominator != 1:
            raise error
        exact = value.numerator
    else:
        try:
            as_float = float(value)
        except (OverflowError, ValueError, TypeError):
            raise error from None
        if not math.isfinite(as_float) or int(as_float) != as_float:
            raise error
        exact = int(as_float)
    if exact < 1 or exact > (1 << 1024) \
            or (maximum is not None and exact > maximum):
        raise error
    return exact


def _check_rng(rng):
    if rng is not None:
        try:
            uniform = getattr(rng, "uniform", None)
        except Exception:
            uniform = None
        if not callable(uniform):
            raise ValueError("rng must provide a callable uniform(a, b)")
    return rng


# All limiter locks are RLocks: a clock callback that touches its
# own limiter (metrics/logging clocks do) deadlocked on a plain
# Lock, since every allow() reads the clock under its lock. With
# re-entrancy allowed, the accounting paths that snapshot state
# before a clock/centre call must re-check it after (node
# allow/release do; inner admissions are real admissions and count
# against the same limit, so boundedness is preserved).


def _check_clock(clock):
    if not callable(clock):
        raise ValueError("clock must be callable")
    return clock


def _now(clock) -> float:
    """Read a clock, rejecting NaN/inf/non-numeric readings.

    A broken clock must fail loudly (ValueError) rather than mint tokens
    (inf refill), deny forever (NaN comparisons), or crash deep inside
    floor() (inf window start). Production equivalent: use a monotonic
    clock and alert on NTP steps; never trust client-supplied time.
    """
    # Snapshot + convert exactly once: converting twice let a clock
    # value whose __float__ changed between calls validate as finite
    # and then refill as inf.
    value = _snapshot_number(clock())
    if value is None or not _finite_number(value):
        raise ValueError("clock must return a finite number")
    try:
        result = float(value)
    except (OverflowError, ValueError, TypeError):
        raise ValueError("clock must return a finite number") from None
    if not math.isfinite(result):
        raise ValueError("clock must return a finite number")
    return result


class _LimiterState:
    """Base for every limiter: state must never be duplicated.

    copy.copy() shallow-copied the __dict__ (sharing the lock, but
    the immutable balance/debt values diverged on first use), so a
    copied TokenBucket/LeasedNodeLimiter admitted a second full
    burst/lease balance from nothing. Pickle/deepcopy already
    failed on the lock object, but by accident, with a confusing
    error. Refuse all three explicitly: to persist or move a
    limiter, recreate it and let it refill -- a restored snapshot
    of token state is a mint if the original also lives.
    """

    def __copy__(self):
        raise TypeError(
            "limiter state cannot be copied: a copy would duplicate "
            "its token balance")

    def __deepcopy__(self, memo):
        raise TypeError(
            "limiter state cannot be copied: a copy would duplicate "
            "its token balance")

    def __reduce_ex__(self, protocol):
        raise TypeError(
            "limiter state cannot be pickled: a restored copy would "
            "duplicate its token balance")


# ---------------------------------------------------------------- token bucket
class TokenBucket(_LimiterState):
    """Lazy-refill token bucket. allow() is O(1) time, O(1) memory.

    Balance/creditable are exact rationals (see _exact): float state
    made unit costs vanish at burst 2**54, double-double state made
    them vanish again after a 2**100 cost at burst 2**200, and tiny
    costs vanish at burst 1 -- all admitting without limit. Peeks
    (would_allow/retry_after/tokens) compute the refill
    hypothetically and commit nothing, so peeking at a future clock
    reading and then stepping back cannot mint a second burst.
    """

    def __init__(self, rate_per_sec: float, burst: float, clock=time.monotonic):
        rate_per_sec = _snapshot_number(rate_per_sec)
        burst = _snapshot_number(burst)
        if rate_per_sec is None or burst is None \
                or not _finite_number(rate_per_sec) \
                or not _finite_number(burst):
            raise ValueError("rate must be > 0 and burst >= 1 (finite)")
        # Validate on the converted floats: Decimal('1e-400') is > 0
        # but float() of it is 0.0, which divided by zero in
        # retry_after(). burst/rate must also be representable, or
        # retry_after()/lease hints overflow to inf (and an inf lease
        # slot then poisons every later hint).
        self.rate = float(rate_per_sec)
        self.burst = float(burst)
        if self.rate <= 0 or self.burst < 1 \
                or not math.isfinite(self.burst / self.rate):
            raise ValueError("rate must be > 0 and burst >= 1 (finite), "
                             "with burst/rate representable")
        self._clock = _check_clock(clock)
        # Exact config values: float(2**54 - 1) == 2**54 would
        # otherwise grant one token more than configured.
        self._burst_value = burst  # exact, for cost comparisons
        self._rate_exact = _exact(rate_per_sec)
        self._burst_exact = _exact(burst)
        if self._burst_exact < 1:
            # Decimal/Fraction burst a hair below 1 floats to 1.0 and
            # passed the check above, then allow(1) raised, a central
            # store leased 0 forever, and retry_after() raised
            # instead of hinting. Validate the exact value too.
            raise ValueError("rate must be > 0 and burst >= 1 (finite), "
                             "with burst/rate representable")
        self._tokens = self._burst_exact
        # _sum = tokens + creditable (consumed, not yet refilled or
        # credited). Tracking the sum instead of creditable itself
        # makes refill O(1): allow/credit move tokens within the sum,
        # refill raises the sum only past its previous value (wasted
        # refill at the cap), creditable = _sum - tokens.
        self._sum = self._burst_exact
        self._last = _now(clock)
        self._lock = threading.RLock()

    def _state_at(self, now: float):
        """(tokens, sum) exact rationals refilled to `now`; pure."""
        elapsed = now - self._last
        if elapsed <= 0:  # clock going backwards: no refill
            return self._tokens, self._sum
        if not math.isfinite(elapsed):
            # Clock crossed the whole float range: refill is
            # unbounded, bucket is full (Fraction(inf) would crash).
            return self._burst_exact, self._burst_exact
        refill = Fraction(elapsed) * self._rate_exact
        tokens = min(self._burst_exact, self._tokens + refill)
        tokens = _bound_down(tokens)
        # Refill replaces consumed tokens, retiring the right to
        # credit them back: sum = tokens + creditable only rises
        # when refill exceeds what was consumed (wasted at the cap),
        # so a credit can never mint tokens refill already replaced.
        return tokens, max(self._sum, tokens)

    def _refill(self, now: float) -> None:
        self._tokens, self._sum = self._state_at(now)
        self._last = max(self._last, now)  # never move backwards

    def _validate_cost(self, cost):
        """(exact cost, exact epsilon); tiny Decimal/Fraction rejected.

        float(Decimal('1e-400')) == 0.0 used to pass `cost > 0` on
        the Decimal and then admit at zero cost from an empty bucket.
        Validation runs on the converted value, like constructors.
        The exact cost is charged, not its float rounding: charging
        float(Fraction(1, 3)) would undercharge every admission.
        """
        cost = _snapshot_number(cost)
        if cost is None or not _finite_number(cost) or cost <= 0 \
                or cost > self._burst_value:
            raise ValueError("cost must be positive, finite and <= burst")
        if float(cost) <= 0:
            raise ValueError("cost must be positive, finite and <= burst")
        return _exact(cost), Fraction(_eps_for_cost(cost))

    def allow(self, cost: float = 1.0) -> bool:
        """Return True and consume `cost` tokens if available. O(1)."""
        cost, eps = self._validate_cost(cost)
        with self._lock:
            self._refill(_now(self._clock))
            if self._tokens - cost >= -eps:
                # Carry the <=_EPS debt instead of clamping to 0:
                # forgiving it would let repeated epsilon admissions
                # mint tokens and break the exact never-overshoot
                # invariant.
                self._tokens = _bound_down(self._tokens - cost)
                return True
            return False

    def _allow_at(self, cost: int, now: float) -> bool:
        """allow() for an integer cost at an already-read clock value.

        CentralLeaseStore reads its clock once per lease and debits
        at that same reading; re-reading the clock for the floor and
        again for the debit let a clock step between reads collapse
        or inflate the slot hint computed from the first reading.
        """
        with self._lock:
            self._refill(now)
            if self._tokens - cost >= -Fraction(_EPS):
                self._tokens = _bound_down(self._tokens - cost)
                return True
            return False

    def would_allow(self, cost: float = 1.0) -> bool:
        """Peek: would allow(cost) succeed right now? Consumes nothing.

        Not atomic with a later allow() unless the caller serialises
        (HierarchicalLimiter does); used to compose layered limits
        without wasting quota on a rejection by another layer.
        Commits no state (see class docstring).
        """
        cost, eps = self._validate_cost(cost)
        with self._lock:
            tokens, _sum = self._state_at(_now(self._clock))
            return tokens - cost >= -eps

    def credit(self, amount: float) -> float:
        """Return previously consumed tokens (refund / lease return).

        Bounded by tokens actually consumed and not yet replaced by
        refill (and by burst), so crediting without a prior consumption
        -- or repeatedly -- mints nothing; returns the amount actually
        credited (as a float, so it rounds at huge magnitudes). It
        cannot distinguish a rollback of an unserved request from
        refunding a served one, so this is a trusted internal
        accounting primitive, not a client-facing API.
        """
        amount = _snapshot_number(amount)
        if amount is None or not _finite_number(amount) or amount < 0:
            raise ValueError("credit amount must be finite and >= 0")
        if amount == 0:
            # True no-op: do not read/commit the clock. credit(0) at
            # a future clock reading otherwise banked the refill,
            # so stepping the clock back minted a burst -- the
            # peek-minting bug through a zero-amount write.
            return 0.0
        credited = self._credit_exact(_exact(amount))
        # Float report, capped at the amount asked for: at huge
        # magnitudes float(credited) can round above the amount.
        return min(float(amount), _float_cap(credited))

    def _credit_exact(self, amount: Fraction) -> Fraction:
        """credit() returning the exact amount credited.

        CentralLeaseStore accounting must not go through the float
        report: crediting 2**54-1 reported 2**54, overstating
        returned_total and understating net grants.
        """
        with self._lock:
            self._refill(_now(self._clock))
            # creditable = sum - tokens (<= burst - tokens, since
            # sum <= burst), so this one bound covers both caps.
            credited = max(Fraction(0), min(amount, self._sum - self._tokens))
            self._tokens = _bound_down(self._tokens + credited)
            return credited

    def _rollback(self, cost: int) -> None:
        """Undo a just-consumed integer cost without reading the clock.

        HierarchicalLimiter rollback must succeed even when the clock
        is the thing that just broke; credit() re-reads it and could
        raise, losing the token it was meant to restore. No refill
        is applied, so this can only restore within the sum bound.
        """
        with self._lock:
            credited = min(Fraction(cost), self._sum - self._tokens)
            if credited > 0:
                self._tokens = _bound_down(self._tokens + credited)

    def retry_after(self, cost: float = 1.0) -> float:
        """Seconds until `cost` tokens will be available (0 if already)."""
        cost, eps = self._validate_cost(cost)
        with self._lock:
            now = _now(self._clock)
            tokens, _sum = self._state_at(now)
            deficit = cost - tokens
            return 0.0 if deficit <= eps else _skew_adjusted_hint(
                _float_of(deficit / self._rate_exact),
                now, max(now, self._last))

    @property
    def tokens(self) -> float:
        """Current token balance after lazy refill (>= -1e-9, see allow).

        A float, so at huge bursts it rounds (2**54 - 1 reads as
        2**54); internal accounting and lease flooring use the exact
        rational balance, not this value.
        """
        with self._lock:
            tokens, _sum = self._state_at(_now(self._clock))
            return _float_cap(tokens)

    def _floor_and_fraction(self, now: float | None = None) \
            -> tuple[int, float]:
        """Exact (floor(balance), fractional part) after refill.

        CentralLeaseStore floors through here: int(self.tokens)
        rounded 2**54 - 1 up to 2**54 and tried to lease a token
        that did not exist. `now` is the store's single clock
        reading for the lease (see _allow_at).
        """
        with self._lock:
            self._refill(_now(self._clock) if now is None else now)
            whole = math.floor(self._tokens)
            return whole, float(self._tokens - whole)



# ----------------------------------------------------------------------- GCRA
class GCRALimiter(_LimiterState):
    """Generic Cell Rate Algorithm.

    Equivalent to a token bucket with rate R and burst B, but state is a
    single timestamp (theoretical arrival time, TAT) per key:
      emission interval  T   = 1 / R
      burst tolerance    tau = (B - 1) * T
    A request of cost c at time t is admitted iff
    t >= TAT - tau + (c-1)*T; on admission TAT = max(TAT, t) + c*T.
    O(1) time and one rational of state per key.

    State is stored as *token debt* D = (TAT - last observed) * R, an
    exact rational, never as an absolute timestamp: at a huge clock
    value (epoch nanoseconds passed as seconds, say) float64 spacing
    exceeds T and an absolute TAT would stop advancing; as a float or
    double-double offset, a large decay/cost increment at burst
    2**200 left spacing above 1 and unit costs never advanced it
    either. Debt decays by elapsed * R and grows by cost, both exact,
    so no magnitude can round an increment away. Admission:
    D <= B - c (+ epsilon, below); on admission D += c. D is clamped
    at 0 when decayed/refunded past it -- equivalent, since admission
    already maxes with 0.
    """

    def __init__(self, rate_per_sec: float, burst: int, clock=time.monotonic):
        burst = _positive_int(burst, "burst")
        rate_per_sec = _snapshot_number(rate_per_sec)
        if rate_per_sec is None or not _finite_number(rate_per_sec):
            raise ValueError("rate must be > 0 and burst >= 1 (finite)")
        self.rate = float(rate_per_sec)
        self.burst = burst
        if self.rate <= 0:  # e.g. Decimal('1e-400') -> float 0.0
            raise ValueError("rate must be > 0 and burst >= 1 (finite)")
        # Tiny rates make 1/rate (and tau) overflow to inf, which used
        # to deny forever while retry_after() reported 0. Reject them.
        # burst/rate (the longest retry wait) must be representable.
        try:
            interval = 1.0 / self.rate
            longest_wait = self.burst * interval
        except OverflowError:
            raise ValueError(
                "rate too small: emission interval overflows") from None
        if not math.isfinite(interval) or interval <= 0 \
                or not math.isfinite(longest_wait):
            raise ValueError("rate too small: emission interval overflows")
        # Admission epsilon in *tokens*: a flat 1e-9s epsilon was 1000
        # tokens at rate 1e12 (burst 5 admitted 1004 at one instant).
        # _EPS * min(1, rate) is at most 1e-9 of a token, matching
        # the old _EPS * min(1, T) seconds exactly.
        self._eps_tokens = Fraction(_EPS * min(1.0, self.rate))
        self._rate_exact = _exact(rate_per_sec)
        self._clock = _check_clock(clock)
        # Clamp from construction like every other limiter: starting
        # _last_seen at -inf let a clock that read high at construction,
        # dropped, then returned high grant a second full burst.
        self._last_seen = _now(clock)
        self._debt = Fraction(0)
        self._debt_at = self._last_seen
        self._lock = threading.RLock()

    def _validate_cost(self, cost) -> int:
        cost = _positive_int(cost, "cost")
        if cost > self.burst:
            raise ValueError("cost must be <= burst")
        return cost

    def _debt_at_time(self, debt: Fraction, debt_at: float,
                      now: float) -> Fraction:
        """Debt decayed from debt_at to now (pure, clamped >= 0)."""
        elapsed = now - debt_at
        if elapsed <= 0 or debt == 0:
            return debt
        if not math.isfinite(elapsed):
            return Fraction(0)  # whole float range: debt long decayed
        decay = Fraction(elapsed) * self._rate_exact
        if decay >= debt:
            return Fraction(0)
        return _bound_up(debt - decay)

    def allow(self, cost: int = 1) -> bool:
        """Return True and consume `cost` tokens if available. O(1)."""
        cost = self._validate_cost(cost)
        with self._lock:
            now = max(_now(self._clock), self._last_seen)  # skew clamp
            self._last_seen = now
            debt = self._debt_at_time(self._debt, self._debt_at, now)
            if debt - (self.burst - cost) <= self._eps_tokens:
                self._debt = _bound_up(debt + cost)
                self._debt_at = now
                return True
            self._debt, self._debt_at = debt, now
            return False

    def would_allow(self, cost: int = 1) -> bool:
        """Peek without consuming (see TokenBucket.would_allow).

        Commits no state: the clock reading is not stored, so a peek
        at a future reading cannot mint after a step back.
        """
        cost = self._validate_cost(cost)
        with self._lock:
            now = max(_now(self._clock), self._last_seen)
            debt = self._debt_at_time(self._debt, self._debt_at, now)
            return debt - (self.burst - cost) <= self._eps_tokens

    def retry_after(self, cost: int = 1) -> float:
        """Seconds until a `cost` request would be admitted."""
        cost = self._validate_cost(cost)
        with self._lock:
            raw = _now(self._clock)
            now = max(raw, self._last_seen)
            debt = self._debt_at_time(self._debt, self._debt_at, now)
            excess = debt - (self.burst - cost)
            # 0 exactly when would_allow() is True (epsilon included),
            # so a 429 hint never contradicts an admissible request.
            return 0.0 if excess <= self._eps_tokens else \
                _skew_adjusted_hint(
                    _float_of(excess / self._rate_exact), raw, now)



# ----------------------------------------------------------- sliding window ctr
class SlidingWindowCounter(_LimiterState):
    """Weighted sliding-window counter (Cloudflare-style approximation).

    estimate = prev_count * (fraction of prev window still overlapping)
             + curr_count
    O(1) memory per key (two counters), no boundary double-burst like a
    fixed window -- but it is an ESTIMATE, not a hard cap. It assumes the
    previous window's requests were spread uniformly; if they were all
    at its end, the estimate under-counts and admissions in some
    window-length interval can reach 2x the limit (each epoch window
    admits at most `limit`, a window-length span touches at most two
    of them, and the bound is achievable: limit 5/60s, all 5 at
    t=59.999, then greedy admits at ~60/72/84/96/108 = 10 in one
    60 s span; pinned by a test). Use it
    only for soft per-client quotas; use token bucket / GCRA / exact log
    where the cap must hold. Window boundaries are epoch-aligned, so
    all keys roll together -- add per-key phase jitter in production if
    synchronised rollover matters.
    """

    def __init__(self, limit: int, window_sec: float, clock=time.monotonic):
        limit = _positive_int(limit, "limit")
        window_sec = _snapshot_number(window_sec)
        if window_sec is None or not _finite_number(window_sec):
            raise ValueError("limit >= 1 and finite window > 0 required")
        self.limit = limit
        self.window = float(window_sec)
        # Float-first: Decimal('1e-400') > 0 but converts to 0.0 and
        # divided by zero here instead of raising ValueError.
        if self.window <= 0 or not math.isfinite(1.0 / self.window):
            raise ValueError("limit >= 1 and finite window > 0 required")
        self._clock = _check_clock(clock)
        now = _now(clock)
        if not math.isfinite(now / self.window):
            raise ValueError("window too small for clock magnitude")
        # Window start as an exact rational: float floor(now/window)
        # * window misaligns by a whole tick when now/window is huge
        # (t=1e12, window=0.001: computed start == now a full window
        # after the previous start, estimate stuck at the limit,
        # retry hint promised admission that rejected).
        self._window_exact = Fraction(self.window)
        self._window_start = math.floor(
            Fraction(now) / self._window_exact) * self._window_exact
        if not -_FLOAT_MAX <= self._window_start <= _FLOAT_MAX:
            raise ValueError("window too small for clock magnitude")
        self._last_seen = now  # skew clamp: time never moves backwards
        self._curr = 0
        self._prev = 0
        self._lock = threading.RLock()

    def _rolled(self, now: float):
        """(window_start, curr, prev) as of `now`; pure (peek-safe)."""
        # A clock jump after construction can overflow now/window to
        # inf even when construction was fine (tiny window, clock
        # jumps to 1e10). That is unambiguously many windows later,
        # so reset like every other limiter does on a huge jump --
        # raising ValueError denied forever instead. Epoch alignment
        # is unrepresentable at that magnitude anyway (float spacing
        # at `now` exceeds the window), so start the window at `now`.
        ratio = now / self.window
        if not math.isfinite(ratio):
            # Reset once per clock reading: after committing
            # window_start=now, repeat calls at the same reading
            # must see the current counts, not reset every time.
            if now <= self._window_start:
                return self._window_start, self._curr, self._prev
            return Fraction(now), 0, 0
        start = math.floor(Fraction(now) / self._window_exact) \
            * self._window_exact
        if start <= self._window_start:
            # Same window, or clock stepped backwards: ignore.
            return self._window_start, self._curr, self._prev
        # Exactly one window later: curr becomes prev; older: both
        # reset. Exact rational diff: float diff/window misfired on
        # decimal windows at large clock values (window=2.3, t=1000)
        # and overflowed across the whole float range.
        diff = start - self._window_start
        if diff > self._window_exact * 3 / 2:
            return start, 0, 0
        windows_later = round(diff / self._window_exact)
        return start, 0, self._curr if windows_later == 1 else 0

    def _estimate_at(self, now: float, rolled) -> float:
        start, curr, prev = rolled
        elapsed_frac = min(1.0, max(0.0, float(
            (Fraction(now) - start) / self._window_exact)))
        if elapsed_frac < 1e-12:
            # Boundary epsilon: exact alignment can put a float
            # boundary reading a hair past the exact boundary,
            # making estimate a hair below the limit and admitting
            # at the boundary instant. Treat <1e-12 of a window
            # past the boundary as still at it (retry_after's delta
            # is window*4e-12, comfortably past this snap, so its
            # promise still admits).
            elapsed_frac = 0.0
        return prev * (1.0 - elapsed_frac) + curr

    def estimate(self) -> float:
        """Current weighted sliding-window estimate. O(1).

        Peek: commits no roll/clamp state, so estimating at a future
        clock reading cannot mint after a step back.
        """
        with self._lock:
            now = max(_now(self._clock), self._last_seen)
            return self._estimate_at(now, self._rolled(now))

    def allow(self) -> bool:
        """Return True and consume one token if available. O(1)."""
        with self._lock:
            now = max(_now(self._clock), self._last_seen)
            self._last_seen = now
            rolled = self._rolled(now)
            self._window_start, self._curr, self._prev = rolled
            if self._estimate_at(now, rolled) < self.limit:
                self._curr += 1
                return True
            return False

    def retry_after(self) -> float:
        """Seconds until allow() would admit again (0 if it would now).

        The estimate decays linearly as the previous window slides out;
        if the current window alone is at the limit, admission waits
        for the rollover and then for that window's weight to decay.
        Approximate like the counter itself: a hint for 429 responses,
        not a hard-cap guarantee.
        """
        with self._lock:
            raw = _now(self._clock)
            now = max(raw, self._last_seen)
            start, curr, prev = self._rolled(now)  # peek: no commit
            estimate = self._estimate_at(now, (start, curr, prev))
            if estimate < self.limit:
                return 0.0
            window_left = float(start + self._window_exact
                                - Fraction(now))
            # The estimate must drop strictly *below* the limit, by
            # more than float spacing at the limit's magnitude: a flat
            # +1e-9s is unrepresentable next to a 1e16s window (spacing
            # 2s) and the promised retry still rejected. Scale the
            # extra delta with the window (relative 1e-12).
            # Also at least one clock tick: at a huge clock reading
            # (1e18, spacing 256s) with a small window, a sub-tick
            # delta advances the reading by nothing and the promised
            # retry rejects again, inviting a hammering loop.
            # 4e-12, not 1e-12: a delta of exactly window*1e-12
            # landed elapsed_frac a hair under the 1e-12 boundary
            # snap in _estimate_at (float rounding of now+hint at
            # e.g. now=-1e9, window=1e6), the estimate snapped back
            # to the limit, and the promised retry rejected.
            delta = max(_EPS, self.window * 4e-12, math.ulp(now))
            # Cap at float max: window == float max made window_left
            # + delta overflow to an inf Retry-After.
            # Skew-adjust: advancing the raw (stepped-back) clock
            # by the hint must admit; see _skew_adjusted_hint.
            skew = now - raw
            if curr < self.limit and prev > 0:
                decay = (estimate - self.limit) * self.window / prev
                if decay < window_left:
                    return min(_FLOAT_MAX, decay + delta + skew)
                return min(_FLOAT_MAX,
                           max(0.0, window_left) + delta + skew)
            # curr == limit (it can never exceed it): wait for rollover,
            # then curr becomes prev and decays from the limit.
            return min(_FLOAT_MAX,
                       max(0.0, window_left) + delta + skew)


# ------------------------------------------------------------- exact window log
class SlidingWindowLog(_LimiterState):
    """Exact sliding-window log: list of admission timestamps + head
    offset (deque indexing is not O(1) for a resumed prefix scan).

    Admits iff fewer than `limit` admissions in (now-window, now].
    Pruning expired entries from the left is O(1) amortised per request
    (each entry is appended and passed by the head once, with periodic
    compaction); memory O(limit), so the
    limit is capped -- this is for small per-key quotas where exactness
    beats the counter's estimate, never for the 100M/min global cap.

    Timestamps are virtual (accumulated elapsed time as a compensated
    hi+lo pair, rebased to 0 whenever the log empties), not raw clock
    values: with a huge clock and a small window, ``now - window``
    rounds back to ``now`` and every entry would prune itself
    instantly, admitting without limit; and plain-float virtual time
    after a huge elapsed jump would round small advances away and
    never expire entries. Peeks commit nothing.
    """

    def __init__(self, limit: int, window_sec: float, clock=time.monotonic):
        limit = _positive_int(limit, "limit", maximum=_MAX_LOG_LIMIT)
        window_sec = _snapshot_number(window_sec)
        if window_sec is None or not _finite_number(window_sec):
            raise ValueError("limit >= 1 and finite window > 0 required")
        self.limit = limit
        self.window = float(window_sec)
        if self.window <= 0:  # Decimal('1e-400') -> 0.0 admitted forever
            raise ValueError("limit >= 1 and finite window > 0 required")
        self._clock = _check_clock(clock)
        self._last_seen = _now(clock)
        self._vnow_hi, self._vnow_lo = 0.0, 0.0
        self._log: list[tuple[float, float]] = []
        self._log_head = 0  # entries before this index are pruned
        self._lock = threading.RLock()
        # Expired-prefix cache for peeks: len()/retry_after() commit
        # nothing, so without this every peek rescanned the whole
        # expired prefix (200k entries = ~30ms per peek, repeatable
        # forever -- a CPU DoS through a read-only API). The cache
        # records how many leading entries were expired at a clock
        # reading; a later peek at a >= reading with unchanged log
        # contents resumes the scan there instead of restarting.
        # A peek at an earlier reading (clock stepped back after a
        # future peek) cannot reuse it and rescans, without
        # overwriting the cache.
        self._log_version = 0  # bumped when log contents change
        self._peek_cached_now = -math.inf
        self._peek_cached_expired = 0
        self._peek_cached_version = -1

    def _peek_state(self, now=None):
        """(vnow pair, expired count, clamped now, raw now); pure
        except for the expired-prefix cache described in __init__."""
        raw = _now(self._clock) if now is None else now
        if now is None:
            now = max(raw, self._last_seen)
        live = len(self._log) - self._log_head
        elapsed = now - self._last_seen
        if elapsed <= 0:
            vnow = (self._vnow_hi, self._vnow_lo)
        elif not math.isfinite(elapsed) or elapsed >= self.window:
            # Every entry is at most vnow old, so all expire. (Elapsed
            # can overflow to inf across the float range; that must
            # expire the log, not poison virtual time with inf.)
            return (self._vnow_hi, self._vnow_lo), live, now, raw
        else:
            vnow = _dd_add(self._vnow_hi, self._vnow_lo, elapsed)
        cutoff_hi, cutoff_lo = _dd_add(vnow[0], vnow[1], -self.window)
        expired = 0
        if self._peek_cached_version == self._log_version \
                and now >= self._peek_cached_now:
            # Entries expired at the cached reading stay expired:
            # virtual time only advances with the clamped clock.
            expired = min(self._peek_cached_expired, live)
        for index in range(self._log_head + expired, len(self._log)):
            entry_hi, entry_lo = self._log[index]
            if (entry_hi - cutoff_hi) + (entry_lo - cutoff_lo) <= 0:
                expired += 1
            else:
                break
        if now >= self._peek_cached_now \
                or self._peek_cached_version != self._log_version:
            self._peek_cached_now = now
            self._peek_cached_expired = expired
            self._peek_cached_version = self._log_version
        return vnow, expired, now, raw

    def _advance(self) -> tuple[float, float]:
        """Commit virtual time/pruning; return the vnow pair."""
        now = max(_now(self._clock), self._last_seen)
        vnow, expired, _now_reading, _raw = self._peek_state(now)
        if expired:
            self._log_head += expired
            self._log_version += 1
            if self._log_head >= len(self._log):
                self._log.clear()
                self._log_head = 0
            elif self._log_head > 1024 \
                    and self._log_head * 2 >= len(self._log):
                del self._log[:self._log_head]  # amortised compaction
                self._log_head = 0
        self._last_seen = now
        if len(self._log) == self._log_head:
            self._vnow_hi, self._vnow_lo = 0.0, 0.0  # rebase
        else:
            self._vnow_hi, self._vnow_lo = vnow
        return self._vnow_hi, self._vnow_lo

    def allow(self, cost: int = 1) -> bool:
        """Return True and record `cost` admissions if they fit. O(1)*."""
        cost = _positive_int(cost, "cost")
        if cost > self.limit:
            raise ValueError("cost must be <= limit")
        with self._lock:
            vnow = self._advance()
            if len(self._log) - self._log_head + cost <= self.limit:
                self._log.extend([vnow] * cost)
                self._log_version += 1
                return True
            return False

    def retry_after(self, cost: int = 1) -> float:
        """Seconds until `cost` admissions would fit (0 if they fit).

        Peek (commits nothing); scans only the expired prefix.
        """
        cost = _positive_int(cost, "cost")
        if cost > self.limit:
            raise ValueError("cost must be <= limit")
        with self._lock:
            vnow, expired, now, raw = self._peek_state()
            excess = (len(self._log) - self._log_head - expired) \
                + cost - self.limit
            if excess <= 0:
                return 0.0
            # The excess-th oldest live entry must expire.
            entry_hi, entry_lo = \
                self._log[self._log_head + expired + excess - 1]
            # Exact rational wait from the float pair values: float
            # grouping ((entry - vnow + window) + lo-diff) cancelled
            # against a huge window (age 2**54-1 in a 2**54 window
            # hinted 5e-324 instead of the true 1s), and even grouped
            # well its rounding left the promised retry rejecting in
            # ~24% of seeded trials. _retry_hint adds the delta that
            # makes advancing by the hint actually admit.
            wait = Fraction(entry_hi) + Fraction(entry_lo) \
                - Fraction(vnow[0]) - Fraction(vnow[1]) \
                + Fraction(self.window)
            if wait <= 0:
                # Expiry scan's float comparison disagreed with the
                # exact wait by a hair; never hint 0 while rejecting.
                return _skew_adjusted_hint(5e-324, raw, now)
            return _skew_adjusted_hint(_float_of(wait), raw, now)

    def __len__(self) -> int:
        with self._lock:
            _vnow, expired, _now_reading, _raw = self._peek_state()
            return len(self._log) - self._log_head - expired



# --------------------------------------------------------- per-key GCRA registry
class KeyedGCRALimiter(_LimiterState):
    """Per-client GCRA quotas for many keys, with bounded memory.

    The design's per-client layer needs this and the single-key classes
    alone do not provide it. Defences, all O(1) per request:
    - keys are length-capped and stored as SHA-256 digests (bounded entry
      size, no raw API keys in memory/logs, hash-flooding resistant;
      ``"key"`` and ``b"key"`` are the same key by design; keys are
      compared as exact UTF-8 bytes, so canonicalise caller-side
      (NFC normalisation, case) if your client identity needs it --
      composed and decomposed forms are distinct keys here);
    - state is sharded by digest across `shards` locks (less contention
      than one global lock; Python's GIL aside, this is the shape a
      compiled gateway uses). Per-entry state is token debt (see
      GCRALimiter) as an exact rational, so neither a huge clock
      value nor a huge burst can round increments away and admit
      without limit;
    - the registry is hard-capped at `max_keys` entries *in total*
      (a per-shard ceil cap alone would allow shards-1 extra entries,
      and would let keys targeted at one shard block new clients while
      the registry is nearly empty -- the shard cap is only the
      eviction trigger, the global count is the hard bound);
    - a new key when full first evicts expired entries found in a
      bounded scan of the shard's LRU end (expired = TAT already past,
      state equivalent to a fresh key, so eviction grants nothing;
      scanning only the LRU head would let one active entry shield
      expired entries behind it), then a second bounded scan across
      the other shards -- scanning only its own shard left a new key
      rejected forever when every expired entry lived in another
      shard (its own shard empty, registry full of dead entries,
      retry_after promising admission that never came). Total scan
      budget is capped (_EVICT_SCAN + _EVICT_SCAN_ELSEWHERE
      entries) so key spraying
      against a full registry stays O(1) CPU. If no room is found
      the NEW key is rejected (fail closed) rather than evicting an
      active client
      -- evicting active state would reset that client's limit and is
      a classic evasion. Trade-off stated plainly: an attacker spraying
      fresh keys can fill the registry and block genuinely new clients
      until entries age out (<= burst/rate seconds). Size max_keys for
      real clients and layer per-IP limits in front; no free lunch.
    """

    # Entry layout: [debt, debt_at, refundable_cost]
    # where debt is GCRA token debt at debt_at and refundable_cost
    # is the cost of the most recent admission only (single-use
    # rollback, see refund).
    def __init__(self, rate_per_sec: float, burst: int,
                 max_keys: int = 100_000, shards: int = 16,
                 clock=time.monotonic):
        # Reuse GCRALimiter's rate/burst validation once, but with a
        # dummy clock: probing with the real clock read it here and
        # again for _last_seen below, and a clock that read high for
        # the probe, low for _last_seen, then high again minted a
        # second full burst (the GCRA construction-skew bug, via the
        # probe). The real clock is read exactly once, below.
        probe = GCRALimiter(rate_per_sec, burst, clock=lambda: 0.0)
        self.rate, self.burst = probe.rate, probe.burst
        self._eps_tokens = probe._eps_tokens
        self._rate_exact = probe._rate_exact
        self.max_keys = _positive_int(max_keys, "max_keys")
        shards = _positive_int(shards, "shards", maximum=1024)
        self._clock = _check_clock(clock)
        self._last_seen = _now(clock)
        self._shard_cap = -(-self.max_keys // shards)  # eviction trigger
        self._shards: list[OrderedDict[bytes, list]] = \
            [OrderedDict() for _ in range(shards)]
        self._locks = [threading.RLock() for _ in range(shards)]
        self._seen_lock = threading.RLock()
        self._total = 0
        self._nonempty: set[int] = set()  # shards holding entries
        self._total_lock = threading.RLock()  # always taken after a shard lock

    def _digest(self, key) -> bytes:
        # Length through the base class *before* snapshotting: a str
        # subclass overriding __len__ (returning 1 for a 2MB key) and
        # encode() bypassed the length cap, and snapshotting first
        # copied the whole oversized key before rejecting it.
        if isinstance(key, str):
            if not 1 <= str.__len__(key) <= _MAX_KEY_LEN:
                raise ValueError(
                    f"key must be str/bytes of 1..{_MAX_KEY_LEN} "
                    "chars/bytes")
            if type(key) is not str:
                key = str.__str__(key)
        elif isinstance(key, bytes):
            if not 1 <= bytes.__len__(key) <= _MAX_KEY_LEN:
                raise ValueError(
                    f"key must be str/bytes of 1..{_MAX_KEY_LEN} "
                    "chars/bytes")
            if type(key) is not bytes:
                key = bytes.__bytes__(key)
        if not isinstance(key, (str, bytes)) or not key \
                or len(key) > _MAX_KEY_LEN:
            raise ValueError(
                f"key must be str/bytes of 1..{_MAX_KEY_LEN} chars/bytes")
        try:
            raw = key.encode("utf-8") if isinstance(key, str) else key
        except UnicodeEncodeError:
            raise ValueError("key must be encodable as UTF-8") from None
        return hashlib.sha256(raw).digest()

    def _shard_for(self, digest: bytes) -> int:
        return int.from_bytes(digest[:4], "little") % len(self._shards)

    def _now_clamped(self) -> float:
        now = _now(self._clock)
        with self._seen_lock:
            self._last_seen = max(self._last_seen, now)
            return self._last_seen

    def _peek_now(self) -> float:
        return self._peek_times()[1]

    def _peek_times(self) -> tuple[float, float]:
        # Peek variant: read the clamp without committing it, so
        # would_allow/retry_after at a future clock reading cannot
        # mint a burst when the clock steps back. Returns
        # (raw, clamped) so retry hints can include the skew.
        raw = _now(self._clock)
        with self._seen_lock:
            return raw, max(self._last_seen, raw)

    def _validate_cost(self, cost) -> int:
        cost = _positive_int(cost, "cost")
        if cost > self.burst:
            raise ValueError("cost must be <= burst")
        return cost

    def _debt_now(self, entry: list, now: float) -> Fraction:
        return GCRALimiter._debt_at_time(self, entry[0], entry[1], now)

    def _expired(self, debt: Fraction) -> bool:
        # Within the admission epsilon counts as expired: an entry
        # with 1e-16 token of residual debt (float rounding at the
        # exact expiry instant) blocked new keys in a full registry
        # while its own key would have admitted a full burst.
        # Evicting it grants at most _eps_tokens extra, the same
        # epsilon every admission already tolerates. Fast paths
        # first: Fraction <= Fraction is ~microseconds (richcmp +
        # cross-multiplication) and scans test hundreds of entries
        # per sprayed key; eps is at most 1e-9, so debt >= 1 is
        # never expired and debt == 0 always is.
        if debt.numerator <= 0:
            return True
        if debt.numerator >= debt.denominator:
            return False
        return debt <= self._eps_tokens

    def _expired_at(self, entry: list, now: float) -> bool:
        """Expired check float-screened, exact near the boundary.

        Spray rejection scans up to 160 entries; computing each
        one's exact-rational decay made a sprayed key cost ~150us
        at default config (15x an existing-key request) -- a CPU
        amplification through the anti-spray defence itself. The
        float screen decides all but a 1e-9-relative band around
        the boundary, where the exact debt decides.
        """
        debt, debt_at = entry[0], entry[1]
        if debt.numerator <= 0:
            return True
        if debt.numerator < debt.denominator \
                and debt <= self._eps_tokens:
            return True
        elapsed = now - debt_at
        if elapsed <= 0:
            return False
        if not math.isfinite(elapsed):
            return True
        try:
            debt_float = float(debt)
        except OverflowError:
            debt_float = math.inf
        decay_float = elapsed * self.rate
        if math.isfinite(debt_float) and debt_float > 0 \
                and math.isfinite(decay_float):
            if decay_float > debt_float * 1.000000001:
                return True
            if decay_float < debt_float * 0.999999999:
                return False
        return self._expired(self._debt_now(entry, now))

    def _scan_lru(self, shard: OrderedDict, now: float,
                  budget: int = _EVICT_SCAN, exact: bool = False):
        """First `budget` LRU entries with their current debts.

        With exact=False (eviction/would_allow scans, which only
        test expiry) debts are screened: Fraction(0) for expired,
        Fraction(1) for live -- never use them as magnitudes.
        retry_after passes exact=True; it needs the minimum debt.
        """
        scanned = []
        for digest, entry in shard.items():
            if len(scanned) >= budget:
                break
            if exact:
                scanned.append((digest, self._debt_now(entry, now)))
            else:
                scanned.append((digest, _FRACTION_ZERO
                                if self._expired_at(entry, now)
                                else _FRACTION_ONE))
        return scanned

    def _evict_expired(self, idx: int, now: float) -> int:
        """Evict expired entries in shard `idx`; caller holds its lock.

        Bounded scan from the LRU end; each entry is evicted once and
        the scan is capped, so this stays O(1) even under key spraying
        against a full shard (an unbounded scan would be a CPU DoS).
        Returns how many entries were evicted.
        """
        shard = self._shards[idx]
        scanned = self._scan_lru(shard, now)
        expired = [d for d, debt in scanned if self._expired(debt)]
        if expired:
            for digest in expired:
                del shard[digest]
            with self._total_lock:
                self._total -= len(expired)
                if not shard:
                    self._nonempty.discard(idx)
        elif len(scanned) == _EVICT_SCAN and len(shard) > _EVICT_SCAN:
            # No expired entry in the scan window, but unscanned
            # entries exist behind it: >_EVICT_SCAN active "shield"
            # entries at the LRU end hid expired entries behind them
            # forever, so new keys were rejected (with a long
            # retry hint) while dead state sat in the registry.
            # Rotate the scanned live entries to the MRU end so the
            # next scan window exposes deeper entries; repeated
            # new-key attempts cycle through the shard in bounded
            # O(_EVICT_SCAN) steps. Only on the commit path --
            # peeks never mutate LRU order.
            for digest, _debt in scanned:
                shard.move_to_end(digest)
        return len(expired)

    def _claim_slot(self, idx: int) -> bool:
        """Atomically reserve one registry slot, if below the cap."""
        with self._total_lock:
            if self._total >= self.max_keys:
                return False
            self._total += 1
            self._nonempty.add(idx)
            return True

    def _scan_elsewhere(self, idx: int, now: float, evict: bool,
                        exact: bool = False):
        """Bounded scan of the *other* non-empty shards.

        Caller must hold no shard lock; each shard is locked in turn
        (never nested, so no lock-ordering deadlock). Total entries
        scanned across all other shards is capped at
        _EVICT_SCAN_ELSEWHERE (a full-registry spray must stay cheap;
        the LRU heads scanned first are the likeliest expired, and
        retry_after's earliest-scanned-expiry promise still holds).
        Shard order rotates from `idx` so low shards are not always
        scanned first.
        Returns (debts_seen, evicted_count); stops early once an
        expired entry is found/evicted. Peek (would_allow/retry_after)
        and commit (allow) use the same scan, so they agree when the
        registry is quiescent.
        """
        with self._total_lock:
            nonempty = self._nonempty - {idx}
        n = len(self._shards)
        others = [i for i in [(idx + k) % n for k in range(1, n)]
                  if i in nonempty]
        debts: list[Fraction] = []
        evicted = 0
        budget = _EVICT_SCAN_ELSEWHERE
        for other in others:
            if budget <= 0:
                break
            with self._locks[other]:
                shard = self._shards[other]
                scanned = self._scan_lru(shard, now, budget, exact=exact)
                budget -= len(scanned)
                debts.extend(debt for _d, debt in scanned)
                if evict:
                    expired = [d for d, debt in scanned
                               if self._expired(debt)]
                    if expired:
                        for digest in expired:
                            del shard[digest]
                        evicted += len(expired)
                        with self._total_lock:
                            self._total -= len(expired)
                            if not shard:
                                self._nonempty.discard(other)
                    elif scanned and len(shard) > len(scanned):
                        # Rotate live shields (see _evict_expired) so
                        # expired entries deeper in this shard are
                        # exposed to a later scan.
                        for digest, _debt in scanned:
                            shard.move_to_end(digest)
            if any(self._expired(debt) for debt in debts):
                break
        return debts, evicted

    def allow(self, key, cost: int = 1) -> bool:
        """Admit `key` for `cost` tokens if its quota allows. O(1)."""
        cost = self._validate_cost(cost)
        digest = self._digest(key)
        idx = self._shard_for(digest)
        # The clock is read *inside* the shard lock. Reading it before
        # acquiring the lock let a preempted thread insert/touch an
        # entry stamped with a stale `now`; the next call then saw a
        # huge elapsed time, the offset decayed to nothing, and a
        # second full burst was minted at the same instant
        # (concurrency overshoot). Every other limiter already reads
        # its clock under its lock.
        for _attempt in range(3):
            with self._locks[idx]:
                now = self._now_clamped()
                shard = self._shards[idx]
                entry = shard.get(digest)
                if entry is not None:
                    shard.move_to_end(digest)
                    debt = self._debt_now(entry, now)
                    if debt - (self.burst - cost) <= self._eps_tokens:
                        entry[0] = _bound_up(debt + cost)
                        entry[1], entry[2] = now, cost
                        return True
                    entry[0], entry[1] = debt, now
                    return False
                scanned_own_shard = len(shard) >= self._shard_cap
                if scanned_own_shard:
                    self._evict_expired(idx, now)
                if self._claim_slot(idx):
                    shard[digest] = [Fraction(cost), now, cost]
                    return True
                # Registry full: evict expired from this shard and
                # retry -- unless the scan above just did exactly
                # that at the same reading (rescanning 128 entries
                # per sprayed key was pure CPU amplification; if it
                # evicted some and the claim still failed, a racing
                # thread took the slots and the elsewhere scan /
                # retry loop below re-checks).
                if not scanned_own_shard \
                        and self._evict_expired(idx, now) \
                        and self._claim_slot(idx):
                    shard[digest] = [Fraction(cost), now, cost]
                    return True
            # Still full: expired entries may live in other shards.
            # Scan them without holding this shard's lock, then retry
            # (a racing thread may take the freed slot or create this
            # very key; the loop re-checks both).
            _debts, evicted = self._scan_elsewhere(idx, now, evict=True)
            if not evicted:
                return False  # full of active keys: fail closed
        return False

    def would_allow(self, key, cost: int = 1) -> bool:
        """Peek without consuming or creating state for a new key."""
        cost = self._validate_cost(cost)
        digest = self._digest(key)
        idx = self._shard_for(digest)
        with self._locks[idx]:
            now = self._peek_now()
            shard = self._shards[idx]
            entry = shard.get(digest)
            if entry is not None:
                debt = self._debt_now(entry, now)
                return debt - (self.burst - cost) <= self._eps_tokens
            with self._total_lock:
                if self._total < self.max_keys:
                    return True
            # allow() evicts expired entries from its bounded scans
            # (own shard, then elsewhere), so it finds room iff those
            # scans see an expired entry. Same scans here: peek and
            # commit agree.
            if any(self._expired(debt)
                   for _d, debt in self._scan_lru(shard, now)):
                return True
        debts, _evicted = self._scan_elsewhere(idx, now, evict=False)
        return any(self._expired(debt) for debt in debts)

    def refund(self, key, cost: int = 1) -> float:
        """Undo the most recent admission for `key` (rollback).

        Single-use and bounded by that admission's cost: refunding
        repeatedly, or refunding admissions from long ago, mints
        nothing. Returns the debt actually removed (less than `cost`
        if the debt already decayed -- reporting the full cost then
        would let a caller credit another layer for a refund that
        never happened). Trusted internal primitive (it cannot tell
        an unserved rollback from refunding a served request); only
        valid under the caller's serialisation immediately after
        allow(), as in HierarchicalLimiter.
        """
        cost = self._validate_cost(cost)
        digest = self._digest(key)
        idx = self._shard_for(digest)
        with self._locks[idx]:
            now = self._now_clamped()  # inside the lock: see allow()
            entry = self._shards[idx].get(digest)
            if entry is None or entry[2] <= 0:
                return 0.0
            refunded = min(cost, entry[2])
            debt = self._debt_now(entry, now)
            removed = min(Fraction(refunded), debt)
            entry[0] = debt - removed  # clamped >= 0: see GCRALimiter
            entry[1] = now
            entry[2] -= refunded
            # Float report capped at the cost asked for (float
            # rounding at huge bursts reported more than refunded).
            return min(float(cost), _float_cap(removed))

    def retry_after(self, key, cost: int = 1) -> float:
        """Seconds until `key` would be admitted for `cost`.

        For a new key rejected because the registry is full of active
        entries this is the time until the earliest entry in the
        eviction scans expires -- never 0 while allow() would reject,
        so a 429 built from it does not invite an immediate retry.
        """
        cost = self._validate_cost(cost)
        digest = self._digest(key)
        idx = self._shard_for(digest)
        with self._locks[idx]:
            raw, now = self._peek_times()
            shard = self._shards[idx]
            entry = shard.get(digest)
            if entry is not None:
                debt = self._debt_now(entry, now)
                excess = debt - (self.burst - cost)
                return 0.0 if excess <= self._eps_tokens else \
                    _skew_adjusted_hint(
                        _float_of(excess / self._rate_exact), raw, now)
            with self._total_lock:
                if self._total < self.max_keys:
                    return 0.0
            scanned = [debt for _d, debt
                       in self._scan_lru(shard, now, exact=True)]
            if any(self._expired(debt) for debt in scanned):
                return 0.0
        debts, _evicted = self._scan_elsewhere(idx, now, evict=False,
                                               exact=True)
        if any(self._expired(debt) for debt in debts):
            return 0.0
        seen = scanned + debts
        if seen:
            # Earliest scanned entry to expire: debt / rate seconds.
            # The hint delta matters here: advancing by the exact
            # quotient left residual debt ~1e-16 token, the entry
            # was not yet "expired", and the next hint was smaller
            # than one clock tick -- rejection forever.
            return _skew_adjusted_hint(
                _float_of(min(seen) / self._rate_exact), raw, now)
        # Full elsewhere: max entry age.
        return _skew_adjusted_hint(self.burst / self.rate, raw, now)

    def __len__(self) -> int:
        with self._total_lock:
            return self._total

# ------------------------------------------------------------- layered limits
class HierarchicalLimiter(_LimiterState):
    """Global bucket AND per-key quota as one atomic decision.

    Checking layers sequentially and consuming as you go is a fairness
    bug: if the global layer admits then the per-key layer rejects, the
    global token is wasted (one abusive key burns everyone's budget);
    reversed, a global rejection wastes the client's own quota. Here a
    serialising lock + peek-then-commit (with refund rollback if a race
    with outside users of the same objects slips through) makes a
    rejection by either layer consume nothing from the other. Do not
    share the two limiters with other callers concurrently.
    """

    def __init__(self, global_bucket: TokenBucket,
                 per_key: KeyedGCRALimiter):
        if not isinstance(global_bucket, TokenBucket) \
                or not isinstance(per_key, KeyedGCRALimiter):
            raise ValueError("need a TokenBucket and a KeyedGCRALimiter")
        self._global = global_bucket
        self._per_key = per_key
        self._lock = threading.RLock()

    def _validate_cost(self, cost) -> int:
        cost = _positive_int(cost, "cost")
        if cost > self._per_key.burst \
                or cost > self._global._burst_value:
            raise ValueError("cost must be <= both layers' bursts")
        return cost

    def allow(self, key, cost: int = 1) -> bool:
        """Admit iff both layers admit; consume from both or neither."""
        cost = self._validate_cost(cost)
        with self._lock:
            if not self._per_key.would_allow(key, cost):
                return False
            if not self._global.allow(cost):
                return False  # per-key quota untouched
            try:
                admitted = self._per_key.allow(key, cost)
            except Exception:
                # A broken per-key clock raised after the global token
                # was consumed: roll back, or the atomic decision
                # silently wastes global quota on every failure.
                self._global._rollback(cost)
                raise
            if not admitted:
                self._global._rollback(cost)  # rollback: consume neither
                return False
            return True

    def retry_after(self, key, cost: int = 1) -> float:
        """Seconds until both layers would admit (max of the two).

        Taken under the same lock as allow(): without it, a racing
        allow() through this limiter could exhaust the global layer
        between the two layer reads and the hint returned 0.0 for a
        request that then rejected -- a lying Retry-After produced
        by the limiter's own traffic, not just external staleness.
        """
        cost = self._validate_cost(cost)
        with self._lock:
            return max(self._global.retry_after(cost),
                       self._per_key.retry_after(key, cost))


# ------------------------------------------------- distributed leased buckets
class CentralLeaseStore(_LimiterState):
    """Atomic central token source — the role of Redis + Lua in production.

    In production one Lua script does refill-check-decrement atomically on
    a single Redis key (single-threaded script execution = no race). Here
    a lock gives the same atomicity semantics for the simulation.

    Invariant: total tokens ever granted up to time t, minus tokens
    returned via return_tokens(), <= burst + rate * (t - t0).

    Only whole tokens are leased; a fractional burst therefore strands
    its fractional part (< 1 token) -- size burst as an integer.

    Partial grants and the retry hint (audit fix): under saturation the
    bucket refills as a trickle, so a naive lease grants 1 token at a
    time and the node leases again on the very next request -- central
    load equals the admission rate and chunking buys nothing exactly
    when the limit is doing its job (measured: 10,000 lease calls for
    10,000 admissions at chunk=1000). lease_with_hint() therefore also
    returns when the node should next ask: the time for a full chunk
    to accumulate, slotted so that contending nodes are spaced one
    chunk-refill apart instead of all waking at the same instant and
    re-hammering the centre. The node caps the wait (bounded staleness
    for returned tokens) and adds jitter. Total central calls then stay
    ~ admissions/chunk plus one slotted retry per chunk per node.

    Slots are tracked per node identity (LeasedNodeLimiter passes one):
    an anonymous slot queue cannot tell a new contender from the same
    node retrying early at its staleness cap, and treating every early
    retry as a new contender pushed _next_slot one chunk-period
    further out each time -- hints inflated without bound and the
    spacing collapsed. A known node retrying before its slot gets its
    existing slot back, unextended; a node arriving at/after its slot
    and still getting a partial grant (tokens taken by others) joins
    the back of the queue. The registry is capped; at the cap the
    oldest slot is evicted (expired slots first) so a spray of node
    ids cannot push legitimate nodes into anonymous slotting, where
    their own early retries inflated their hints without bound.
    Virtual/slot times are compensated hi+lo pairs: plain float
    virtual time after a 1e16 elapsed jump rounded hints to 0, and
    a slot queue beyond float range overflowed to inf and poisoned
    Slots are advisory, not
    reservations: a node that asks early can still take accumulated
    tokens ahead of a slotted node (trusted-node assumption; making
    slots hard reservations would strand tokens behind dead nodes).
    Direct lease() calls do not slot at all: their caller discards
    the hint, so counting them as contenders only poisoned the
    queue -- 1,000 anonymous lease() calls at an empty centre pushed
    a legitimate node's hint to ~10,000s, still rejecting it long
    after the centre refilled. Anonymous lease_with_hint() callers
    and sprayed distinct node_ids still extend the queue (they are
    indistinguishable from real contenders); the node's staleness
    cap bounds the delay that can cause.
    """

    def __init__(self, rate_per_sec: float, burst: float, clock=time.monotonic):
        self._bucket = TokenBucket(rate_per_sec, burst, clock=clock)
        self._clock = self._bucket._clock
        self.granted_total = 0
        self.returned_total = 0
        self.lease_calls = 0
        self._outstanding = 0  # granted, not yet returned (return cap)
        self._vnow_hi, self._vnow_lo = 0.0, 0.0  # virtual time pair
        # Same reading the bucket was constructed at, not a second
        # clock read: a step between the two reads offset virtual
        # time from the bucket epoch and doubled slot hints.
        self._last_raw = self._bucket._last
        self._next_slot: tuple[float, float] | None = None
        # node_id -> assigned slot pair, oldest first (eviction order)
        self._slots: OrderedDict = OrderedDict()
        self._lock = threading.RLock()

    def _advance_vnow(self) -> tuple[float, float, float]:
        """Advance virtual time; return (vnow pair, raw reading).

        The raw reading is the lease's single clock read: balance
        floor and debit use it too, instead of re-reading the clock
        twice more and letting a step between reads desync the
        slot hint from the balance it was computed from.
        """
        raw = _now(self._clock)
        if raw > self._last_raw:
            elapsed = raw - self._last_raw
            self._last_raw = raw
            if math.isfinite(elapsed):
                self._vnow_hi, self._vnow_lo = _dd_add(
                    self._vnow_hi, self._vnow_lo, elapsed)
            else:
                # Clock crossed the whole float range: elapsed is
                # inf, every slot is long past. Rebase instead of
                # poisoning virtual time (and every hint) with inf.
                self._vnow_hi, self._vnow_lo = 0.0, 0.0
                self._next_slot = None
                self._slots.clear()
        return self._vnow_hi, self._vnow_lo, raw

    def lease(self, chunk: int) -> int:
        """Grant up to `chunk` tokens atomically; may grant fewer, or 0.

        Direct callers looping on partial grants re-create the central
        hammering described above; nodes should use lease_with_hint()
        and honour the hint, as LeasedNodeLimiter does. lease() does
        not register a retry slot (see class docstring): a caller
        that discards the hint is not a queued contender.
        """
        return self._lease(chunk, None, slot=False)[0]

    def _forget_node(self, node_id) -> None:
        """Drop a node's slot (node shutdown/release)."""
        with self._lock:
            self._slots.pop(node_id, None)

    def lease_with_hint(self, chunk: int,
                        node_id=None) -> tuple[int, float]:
        """Grant up to `chunk` tokens; also return a retry hint.

        The hint is 0 for a full grant. For a partial/zero grant it is
        the seconds until this node should ask again (a full chunk
        accumulated, slotted against other contending nodes).
        `node_id` (int or short str/bytes) identifies the node so an
        early retry returns its existing slot instead of extending
        the queue; anonymous callers always extend it.
        """
        # Size through the base class before snapshotting, so an
        # oversized subclass id is rejected without copying it;
        # then snapshot subclasses (lying __len__/__hash__/__eq__ on
        # a node_id could store an unbounded key or hijack another
        # node's slot); the registry only ever holds plain values.
        if isinstance(node_id, bool):
            pass  # rejected by the validation below
        elif isinstance(node_id, int):
            if int.bit_length(node_id) > 63:
                raise ValueError(
                    "node_id must be an int or short str/bytes")
            node_id = int.__int__(node_id)
        elif isinstance(node_id, str):
            if str.__len__(node_id) > _MAX_KEY_LEN:
                raise ValueError(
                    "node_id must be an int or short str/bytes")
            if type(node_id) is not str:
                node_id = str.__str__(node_id)
        elif isinstance(node_id, bytes):
            if bytes.__len__(node_id) > _MAX_KEY_LEN:
                raise ValueError(
                    "node_id must be an int or short str/bytes")
            if type(node_id) is not bytes:
                node_id = bytes.__bytes__(node_id)
        if node_id is not None and not (
                (isinstance(node_id, int)
                 and not isinstance(node_id, bool)
                 and abs(node_id) <= (1 << 63) - 1)
                or (isinstance(node_id, (str, bytes))
                    and 1 <= len(node_id) <= _MAX_KEY_LEN)):
            raise ValueError("node_id must be an int or short str/bytes")
        return self._lease(chunk, node_id, slot=True)

    def _lease(self, chunk: int, node_id, slot: bool) -> tuple[int, float]:
        chunk = _positive_int(chunk, "chunk")
        with self._lock:  # read-balance + debit as one atomic step
            vnow_hi, vnow_lo, raw = self._advance_vnow()
            self.lease_calls += 1
            whole, fraction = self._bucket._floor_and_fraction(raw)
            # Epsilon admission: a balance within _EPS below a whole
            # token can lease it (debt carried in the bucket).
            available = whole + (1 if fraction >= 1.0 - _EPS else 0)
            grant = min(chunk, max(0, available))
            if grant > self._bucket._burst_exact:
                # Fractional burst within epsilon of the next whole
                # token (burst 1.9999999995): leasing that token
                # exceeds the configured burst and bucket.allow()
                # raised ValueError out of lease(). Grant only the
                # whole tokens the burst actually contains.
                grant -= 1
            if grant > 0 and self._bucket._allow_at(grant, raw):
                self.granted_total += grant
                self._outstanding += grant
            else:
                grant = 0
            if grant >= chunk:
                if node_id is not None:
                    self._slots.pop(node_id, None)
                return grant, 0.0
            if not slot:
                return grant, 0.0  # lease(): hint discarded, no slot
            # Partial/zero: slot the next attempt. Target is a full
            # chunk, or the whole burst when chunk > burst.
            target = min(chunk, max(1, int(self._bucket.burst)))
            # Post-grant balance derived from the pre-grant reading,
            # not a second _floor_and_fraction(): that re-read the
            # clock after debiting, and a broken clock there raised
            # with the grant already taken -- tokens stranded in
            # granted/outstanding, never reaching the node. Refill
            # during the debit makes this deficit a slight
            # overestimate (hint a touch long), never an overshoot.
            whole -= grant
            if whole >= target:
                wait = 0.0
            else:
                deficit = (target - whole) - fraction
                wait = max(0.0, deficit / self._bucket.rate)
            existing = self._slots.get(node_id) \
                if node_id is not None else None
            if existing is not None:
                hint = (existing[0] - vnow_hi) + (existing[1] - vnow_lo)
                if hint > 0:
                    # Same node retrying before its slot (staleness
                    # cap): hand its slot back, do not extend queue.
                    self._slots.move_to_end(node_id)
                    return grant, hint
            slot_hi, slot_lo = _dd_add(vnow_hi, vnow_lo, wait)
            if self._next_slot is not None and \
                    (self._next_slot[0] - slot_hi) \
                    + (self._next_slot[1] - slot_lo) > 0:
                slot_hi, slot_lo = self._next_slot
            period = target / self._bucket.rate
            if not math.isfinite(period):
                period = 1.7976931348623157e308  # float max
            self._next_slot = _dd_add(slot_hi, slot_lo, period)
            if node_id is not None:
                if node_id not in self._slots \
                        and len(self._slots) >= _MAX_SLOT_NODES:
                    # Registry full (sprayed ids / dead nodes): drop
                    # expired slots from the oldest end, then evict
                    # the oldest, rather than forcing this node into
                    # anonymous slotting where early retries inflate.
                    while self._slots:
                        _old_id, old_slot = next(iter(self._slots.items()))
                        if (old_slot[0] - vnow_hi) \
                                + (old_slot[1] - vnow_lo) > 0:
                            break
                        self._slots.popitem(last=False)
                    if len(self._slots) >= _MAX_SLOT_NODES:
                        self._slots.popitem(last=False)
                self._slots[node_id] = (slot_hi, slot_lo)
                self._slots.move_to_end(node_id)
            hint = (slot_hi - vnow_hi) + (slot_lo - vnow_lo)
            if not hint >= wait:
                # Slot arithmetic rounded the wait away at saturated
                # virtual time (~2*float-max: hint computed as 0 or
                # NaN while a full chunk needed `wait` seconds to
                # refill -- a lying immediate-retry invitation).
                # The refill wait is the honest floor for the hint.
                hint = wait
            return grant, hint

    def return_tokens(self, amount: int) -> int:
        """Take back unused leased tokens; returns amount credited.

        Bounded by tokens actually granted and not yet returned, and
        by the bucket's credit bound (consumed-not-yet-refilled), so
        returning tokens never granted -- or returning the same tokens
        twice -- mints nothing. Crediting is also capped at burst, so
        a return racing with refill can lose tokens to the cap --
        under-admission only, never overshoot; the returned amount is
        consumed from the outstanding balance either way, so a lost
        return cannot be replayed after the next refill. Trusted
        centre-internal primitive: it cannot tell unused tokens from
        spent ones, so production must authenticate the node, track
        outstanding per node, and fence expired leases (the Lua script
        in the design doc deliberately has no return endpoint; reclaim
        is by lease TTL). LeasedNodeLimiter.release() is the safe path
        in this prototype because the node returns only its balance.
        """
        amount = _snapshot_number(amount)
        if amount is None:
            raise ValueError("amount must be a non-negative integer")
        if amount == 0:
            return 0
        amount = _positive_int(amount, "amount")
        with self._lock:
            amount = min(amount, self._outstanding)
            # Credit first: if the clock is broken, credit raises
            # before outstanding is consumed, so the return can be
            # retried instead of silently losing the tokens. Exact
            # credited amount, not credit()'s float report: at
            # 2**54 that report rounded 2**54-1 credited up to
            # 2**54 returned, overstating returned_total. The
            # epsilon rounds an epsilon-debt return up to the whole
            # token it effectively restored.
            credited = min(amount, int(
                self._bucket._credit_exact(Fraction(amount))
                + Fraction(_EPS)))
            self._outstanding -= amount
            self.returned_total += credited
            return credited

    def retry_after(self) -> float:
        """Seconds until at least one whole token can be leased."""
        return self._bucket.retry_after(1)


class LeasedNodeLimiter(_LimiterState):
    """One edge node: admits from its local lease, refills by leasing.

    Hot path is a local integer decrement — no network, no lock contention
    across nodes. Central calls happen once per `chunk` admissions, so
    central load = admissions / chunk.

    Rejection/partial path (audit fix): when a lease grants less than
    a full chunk (zero under exhaustion, or a trickle partial grant
    under saturation) the node negative-caches the store's slotted
    retry hint (capped at `lease_retry_cap_sec`, plus optional
    `retry_jitter_sec` of uniform jitter to desynchronise nodes) and
    rejects locally until then once its balance is spent. Without
    this, every rejected request -- and, via partial grants, every
    admitted one under saturation -- made a central call: central load
    equalled the *attack* rate exactly when the limit was doing its
    job. The cap bounds how long returned/refilled tokens can go
    unnoticed by this node; it is a staleness bound, not a rate bound
    (the hint itself, slotted by the centre, is what spaces retries).
    Set jitter > 0 in production so N nodes do not retry in lockstep.

    release() returns the unused balance (node shutdown / going idle)
    instead of stranding it until refill replaces it. In production the
    equivalent is a lease TTL with fencing: the centre reclaims only
    after expiry and the node must stop admitting from an expired
    lease, otherwise reclaim + continued use double-spends tokens.
    """

    def __init__(self, store: CentralLeaseStore, chunk: int, clock=None,
                 lease_retry_cap_sec: float = 1.0,
                 retry_jitter_sec: float = 0.0, rng: random.Random | None = None):
        if not isinstance(store, CentralLeaseStore):
            raise ValueError("store must be a CentralLeaseStore")
        self._store = store
        self._node_id = next(_NODE_IDS)
        self._chunk = _positive_int(chunk, "chunk")
        lease_retry_cap_sec = _snapshot_number(lease_retry_cap_sec)
        retry_jitter_sec = _snapshot_number(retry_jitter_sec)
        if lease_retry_cap_sec is None or retry_jitter_sec is None \
                or not _finite_number(lease_retry_cap_sec) \
                or not _finite_number(retry_jitter_sec):
            raise ValueError("lease_retry_cap_sec must be finite and > 0; "
                             "retry_jitter_sec must be finite and >= 0")
        # Float-first: Decimal('1e-400') cap converts to 0.0, which
        # would disable the negative cache and hammer the centre.
        self._retry_cap = float(lease_retry_cap_sec)
        self._jitter = float(retry_jitter_sec)
        if self._retry_cap <= 0 or self._jitter < 0:
            raise ValueError("lease_retry_cap_sec must be finite and > 0; "
                             "retry_jitter_sec must be finite and >= 0")
        self._rng = _check_rng(rng) if rng is not None else random.Random()
        # Default to the store's clock: node and centre must agree on
        # time for the negative cache, and tests inject one fake clock.
        # Passing a different clock is caller error: a node clock ahead
        # of the centre retries early, behind it rejects too long.
        self._clock = _check_clock(clock) if clock is not None \
            else store._clock
        self._last_seen = _now(self._clock)
        # Virtual time as a compensated pair, so huge clock values
        # and huge elapsed jumps cannot round the retry wait away.
        self._vnow_hi, self._vnow_lo = 0.0, 0.0
        self._next_lease_v: tuple[float, float] | None = None
        self._balance = 0
        self._leasing = False  # one lease in flight (see allow())
        self.admitted = 0
        self.rejected = 0
        self._lock = threading.RLock()

    def _now_clamped(self) -> tuple[float, float]:
        """Advance virtual time by clamped elapsed; return the pair."""
        now = max(_now(self._clock), self._last_seen)
        elapsed = now - self._last_seen
        self._last_seen = now
        if math.isfinite(elapsed):
            if elapsed > 0:
                self._vnow_hi, self._vnow_lo = _dd_add(
                    self._vnow_hi, self._vnow_lo, elapsed)
                if self._next_lease_v is not None and \
                        math.isinf(self._next_lease_v[0]):
                    # Saturated-wait sentinel (see allow()): the
                    # clock advanced, so one fresh lease attempt is
                    # due; if the centre is still empty the wait is
                    # recomputed and re-saturated. This bounds
                    # central calls to one per clock advance at
                    # saturated virtual time, not one per rejection.
                    self._next_lease_v = None
        else:
            # Elapsed overflowed across the float range: rebase and
            # clear the negative cache instead of setting virtual
            # time to inf (which leased on every rejection forever).
            self._vnow_hi, self._vnow_lo = 0.0, 0.0
            self._next_lease_v = None
        return self._vnow_hi, self._vnow_lo

    def allow(self) -> bool:
        """Return True and consume one token if available. O(1).

        Re-entrancy: a clock/rng callback that calls allow() while
        this node's lease is in flight must not nest a second lease
        -- the inner lease granted a full chunk, the outer granted
        another, and one node stranded up to 2*chunk (starving other
        nodes, breaking the N*chunk stranding bound); on an empty
        centre each re-entrant rejection also made its own central
        call. While leasing, a re-entrant allow() admits from any
        balance already granted, else rejects locally; the outer
        call completes the lease for its own request.
        """
        with self._lock:
            if self._leasing:
                if self._balance > 0:
                    self._balance -= 1
                    self.admitted += 1
                    return True
                self.rejected += 1
                return False
            if self._balance == 0:
                vnow_hi, vnow_lo = self._now_clamped()
                # Re-check balance: a re-entrant clock callback may
                # have leased and admitted while _now_clamped() ran;
                # leasing again and assigning (not +=) would strand
                # the inner lease's remaining balance.
                if self._balance == 0 and (self._next_lease_v is None or \
                        (vnow_hi - self._next_lease_v[0]) \
                        + (vnow_lo - self._next_lease_v[1]) >= 0):
                    self._leasing = True
                    try:
                        grant, hint = self._store.lease_with_hint(
                            self._chunk, node_id=self._node_id)
                        self._balance += grant
                        if grant < self._chunk:
                            # Sanitise the hint: a non-finite hint (slot
                            # arithmetic at absurd virtual times) must not
                            # poison _next_lease_v into NaN/inf and reject
                            # forever; fall back to the staleness cap.
                            wait = min(hint, self._retry_cap) \
                                if math.isfinite(hint) else self._retry_cap
                            wait = max(0.0, wait)
                            if self._jitter:
                                wait += _uniform(self._rng, 0.0, self._jitter)
                            next_v = _dd_add(vnow_hi, vnow_lo, wait)
                            if wait > 0 and next_v == (vnow_hi, vnow_lo):
                                # Virtual time saturated (~2*float-max after
                                # clock steps across the float range): the
                                # wait rounded to nothing, so the cache
                                # expired immediately and every rejection
                                # leased again. Sentinel: block until the
                                # clock next advances (see _now_clamped).
                                next_v = (math.inf, 0.0)
                            self._next_lease_v = next_v
                    finally:
                        self._leasing = False
            if self._balance > 0:
                self._balance -= 1
                self.admitted += 1
                return True
            self.rejected += 1
            return False

    def release(self) -> int:
        """Return the unused leased balance to the centre. Idempotent.

        Also clears the negative cache and the centre-side slot when
        tokens were actually returned: a node that released a partial
        lease and is then reused used to keep rejecting locally until
        its old retry hint expired, even though the tokens it just
        returned were sitting in the centre. A zero-balance release
        clears neither: release()/allow() in a loop otherwise
        bypassed the negative cache and hammered the centre once per
        rejected request, exactly what the cache exists to prevent
        (and evaded its slotted retry spacing).
        """
        with self._lock:
            if self._leasing:
                # Re-entrant release from a clock/rng callback during
                # this node's own lease: returning the just-granted
                # balance here left the outer allow() to set its
                # negative cache over tokens sitting back in the
                # centre, rejecting until the hint expired. No-op;
                # the outer call completes, a later release() works.
                return 0
            amount = self._balance
            # Zero the balance *before* returning, restore it if the
            # return raises (broken clock): leaving it in place
            # during return_tokens() let a re-entrant clock callback
            # admit from the very tokens being returned, then the
            # full amount was credited back -- a double-spend mint.
            # Zeroing without restore lost the tokens on a raised
            # return (the earlier bug). On success the balance is
            # left as-is: a re-entrant admission may have leased a
            # fresh chunk into it meanwhile.
            self._balance = 0
            try:
                credited = self._store.return_tokens(amount) \
                    if amount else 0
            except Exception:
                self._balance += amount
                raise
            if amount:
                self._next_lease_v = None
                self._store._forget_node(self._node_id)
            return credited

    close = release  # shutdown alias

    def __enter__(self) -> "LeasedNodeLimiter":
        return self

    def __exit__(self, *exc) -> None:
        self.release()

    @property
    def stranded(self) -> int:
        """Leased-but-unused tokens held by this node right now."""
        with self._lock:
            return self._balance


@dataclass
class SimulationResult:
    admitted: int
    rejected: int
    granted: int
    lease_calls: int
    stranded: int


def simulate_distributed(
    nodes: int,
    requests_per_node: int,
    rate_per_sec: float,
    burst: float,
    chunk: int,
    clock=time.monotonic,
) -> SimulationResult:
    """Fire requests_per_node at each of `nodes` leased limiters.

    Runs on a bounded thread pool (<= 64 workers however many nodes),
    propagates worker exceptions instead of silently under-counting,
    and caps total size so a bad argument cannot allocate unbounded
    threads/memory. Nodes still race on the one central store.
    """
    nodes = _positive_int(nodes, "nodes", maximum=_MAX_SIM_NODES)
    requests_per_node = _snapshot_number(requests_per_node)
    if requests_per_node is None:
        raise ValueError("requests_per_node must be an integer >= 0")
    if requests_per_node == 0:
        requests_per_node = 0
    else:
        requests_per_node = _positive_int(
            requests_per_node, "requests_per_node",
            maximum=_MAX_SIM_REQUESTS_PER_NODE)
    if nodes * requests_per_node > _MAX_SIM_TOTAL_REQUESTS:
        raise ValueError("simulation too large: nodes*requests_per_node "
                         f"> {_MAX_SIM_TOTAL_REQUESTS}")
    chunk = _positive_int(chunk, "chunk")
    store = CentralLeaseStore(rate_per_sec, burst, clock=clock)
    limiters = [LeasedNodeLimiter(store, chunk) for _ in range(nodes)]

    def hammer(lim: LeasedNodeLimiter) -> None:
        for _ in range(requests_per_node):
            lim.allow()

    with ThreadPoolExecutor(max_workers=min(nodes, 64)) as pool:
        futures = [pool.submit(hammer, lim) for lim in limiters]
        for future in futures:
            future.result()  # re-raises worker errors, no silent loss
    return SimulationResult(
        admitted=sum(l.admitted for l in limiters),
        rejected=sum(l.rejected for l in limiters),
        granted=store.granted_total,
        lease_calls=store.lease_calls,
        stranded=sum(l.stranded for l in limiters),
    )


# --------------------------------------------------------------------- helpers
@dataclass
class ChunkRecommendation:
    chunk: int | None        # None when constraints are infeasible
    feasible: bool
    min_chunk_for_central_load: int
    max_chunk_for_stranding: int
    central_lease_calls_per_sec: float | None
    worst_case_stranded: int | None


def recommend_chunk(rate_per_sec: float, nodes: int, burst: float,
                    max_central_lease_qps: float,
                    max_stranded_fraction: float = 0.01
                    ) -> ChunkRecommendation:
    """Pick a lease chunk from explicit constraints instead of guessing.

    Central load ~= rate/chunk lease calls/s, so chunk >=
    rate/max_central_lease_qps. Worst-case stranding ~= nodes*chunk, so
    chunk <= max_stranded_fraction*burst/nodes. If the lower bound
    exceeds the upper bound the constraints are infeasible at this node
    count -- say so (feasible=False) rather than silently violating one:
    shard the budget, accept more central load, or accept more
    stranding. Otherwise returns the smallest feasible chunk (least
    stranding that still meets the central-load budget).
    """
    nodes = _positive_int(nodes, "nodes")
    converted = {}
    for name, value in (("rate_per_sec", rate_per_sec), ("burst", burst),
                        ("max_central_lease_qps", max_central_lease_qps),
                        ("max_stranded_fraction", max_stranded_fraction)):
        value = _snapshot_number(value)
        if value is None or not _finite_number(value):
            raise ValueError(f"{name} must be finite and > 0")
        converted[name] = float(value)  # Decimal('1e-400') -> 0.0: reject
        if converted[name] <= 0:
            raise ValueError(f"{name} must be finite and > 0")
    rate_per_sec = converted["rate_per_sec"]
    burst = converted["burst"]
    max_central_lease_qps = converted["max_central_lease_qps"]
    max_stranded_fraction = converted["max_stranded_fraction"]
    if max_stranded_fraction > 1:
        raise ValueError("max_stranded_fraction must be <= 1")
    if burst < 1:
        raise ValueError("burst must be >= 1")
    ratio = rate_per_sec / max_central_lease_qps
    if not math.isfinite(ratio):
        # Finite inputs whose ratio overflows: no representable chunk
        # meets the central-load bound. Say so, do not crash in ceil().
        raise ValueError("rate/max_central_lease_qps out of range")
    min_chunk = max(1, math.ceil(ratio))
    stranded_budget = max_stranded_fraction * burst
    # float // huge-int converts the int to float and OverflowErrors;
    # more nodes than the whole stranding budget means max_chunk 0.
    max_chunk = 0 if nodes > stranded_budget \
        else int(stranded_budget // nodes)
    if max_chunk < min_chunk:
        return ChunkRecommendation(None, False, min_chunk, max_chunk,
                                   None, None)
    chunk = min_chunk
    return ChunkRecommendation(
        chunk=chunk, feasible=True,
        min_chunk_for_central_load=min_chunk,
        max_chunk_for_stranding=max_chunk,
        central_lease_calls_per_sec=rate_per_sec / chunk,
        worst_case_stranded=nodes * chunk,
    )


def jittered_retry_after(base_sec: float, rng: random.Random | None = None,
                         max_jitter_sec: float = 1.0) -> float:
    """Retry-After value with added uniform jitter.

    A bare Retry-After synchronises every rejected client into a retry
    thundering herd at the same instant; adding jitter spreads them.
    Never returns less than the base (clients must not retry early).
    """
    base_sec = _snapshot_number(base_sec)
    max_jitter_sec = _snapshot_number(max_jitter_sec)
    if base_sec is None or max_jitter_sec is None \
            or not _finite_number(base_sec) \
            or not _finite_number(max_jitter_sec):
        raise ValueError("base_sec and max_jitter_sec must be finite, >= 0")
    base_positive = base_sec > 0  # exact: Decimal('1e-400') > 0
    base_sec = float(base_sec)
    max_jitter_sec = float(max_jitter_sec)
    if base_sec < 0 or max_jitter_sec < 0:
        raise ValueError("base_sec and max_jitter_sec must be finite, >= 0")
    rng = _check_rng(rng) if rng is not None else random
    spread = min(base_sec, max_jitter_sec)
    # _uniform sanitises broken-rng output so the result can never
    # drop below base_sec or become NaN; cap the sum at float max
    # so a huge base + jitter cannot overflow to inf either.
    result = base_sec + _uniform(rng, 0.0, spread)
    if result == 0.0 and base_positive:
        # float(Decimal('1e-400')) == 0.0 returned a Retry-After
        # below the base, breaking the never-retry-early bound;
        # the smallest subnormal is the representable floor.
        return 5e-324
    return result if math.isfinite(result) \
        else 1.7976931348623157e308
