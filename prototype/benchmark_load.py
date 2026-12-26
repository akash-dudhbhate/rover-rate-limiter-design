"""Load/stress/spike/soak/scalability harness (local, single process).

Measures allow() latency percentiles (p50/p95/p99) and throughput
under: steady load, thread concurrency (1/8/32), key-count
scalability (1k/10k/100k keys), a rejection spike (key spray against
a full registry), and a short soak. HONEST SCOPE: single-process
Python on this machine; production 100M/min is a sharding argument
in the design doc, not proven here.

Run: python3 benchmark_load.py
"""

import threading
import time

from rate_limiter import KeyedGCRALimiter, TokenBucket


def percentile(samples, pct):
    ordered = sorted(samples)
    index = min(len(ordered) - 1, int(len(ordered) * pct / 100))
    return ordered[index] * 1e6


def report(name, samples, elapsed):
    n = len(samples)
    print(f"{name:34s} ops={n:7,}  {n / elapsed:10,.0f} ops/s  "
          f"p50={percentile(samples, 50):7.2f}us  "
          f"p95={percentile(samples, 95):7.2f}us  "
          f"p99={percentile(samples, 99):7.2f}us")


def steady():
    bucket = TokenBucket(10 ** 9, 10 ** 9)
    samples = []
    start = time.perf_counter()
    for _ in range(200_000):
        t0 = time.perf_counter()
        bucket.allow()
        samples.append(time.perf_counter() - t0)
    report("steady token-bucket allow", samples,
           time.perf_counter() - start)


def concurrency(threads):
    keyed = KeyedGCRALimiter(10 ** 9, 10 ** 9, max_keys=100_000)
    keys = [f"client-{i}" for i in range(10_000)]
    per_thread = 25_000
    samples = []
    lock = threading.Lock()

    def run(offset):
        local = []
        for i in range(per_thread):
            t0 = time.perf_counter()
            keyed.allow(keys[(offset + i) % len(keys)])
            local.append(time.perf_counter() - t0)
        with lock:
            samples.extend(local)

    start = time.perf_counter()
    pool = [threading.Thread(target=run, args=(t * 997,))
            for t in range(threads)]
    for t in pool:
        t.start()
    for t in pool:
        t.join()
    report(f"keyed allow x{threads} threads", samples,
           time.perf_counter() - start)


def scalability():
    for n_keys in (1_000, 10_000, 100_000):
        keyed = KeyedGCRALimiter(10 ** 9, 10 ** 9, max_keys=n_keys)
        keys = [f"client-{i}" for i in range(n_keys)]
        for key in keys:
            keyed.allow(key)
        samples = []
        start = time.perf_counter()
        for i in range(50_000):
            t0 = time.perf_counter()
            keyed.allow(keys[i % n_keys])
            samples.append(time.perf_counter() - t0)
        report(f"keyed allow, {n_keys:,} keys resident", samples,
               time.perf_counter() - start)


def spike():
    # Rejection spike: spray fresh keys at a full registry.
    keyed = KeyedGCRALimiter(1, 1, max_keys=10_000, shards=16)
    for i in range(10_000):
        keyed.allow(f"resident-{i}")
    samples = []
    start = time.perf_counter()
    rejected = 0
    for i in range(50_000):
        t0 = time.perf_counter()
        rejected += keyed.allow(f"spray-{i}") is False
        samples.append(time.perf_counter() - t0)
    report(f"key-spray rejection spike ({rejected:,} rejected)",
           samples, time.perf_counter() - start)


def soak(seconds=5):
    bucket = TokenBucket(10 ** 9, 10 ** 9)
    samples = []
    start = time.perf_counter()
    ops = 0
    while time.perf_counter() - start < seconds:
        t0 = time.perf_counter()
        bucket.allow()
        if ops % 100 == 0:
            samples.append(time.perf_counter() - t0)
        ops += 1
    elapsed = time.perf_counter() - start
    print(f"{'soak token-bucket (' + str(seconds) + 's)':34s} "
          f"ops={ops:7,}  {ops / elapsed:10,.0f} ops/s  "
          f"p50={percentile(samples, 50):7.2f}us  "
          f"p95={percentile(samples, 95):7.2f}us  "
          f"p99={percentile(samples, 99):7.2f}us  (sampled 1/100)")


def main():
    steady()
    for threads in (1, 8, 32):
        concurrency(threads)
    scalability()
    spike()
    soak()
    print("scope: single-process Python; not production capacity proof.")


if __name__ == "__main__":
    main()
