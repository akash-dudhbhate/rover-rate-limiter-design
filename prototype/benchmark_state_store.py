"""Local state-store speed harness (SQLite model of limiter state).

Models the per-key state store a production deployment would put in
Redis (GCRA debt per key) or Postgres: one row per key
(key_hash PRIMARY KEY, debt, updated_at), an index on updated_at for
expiry sweeps. Measures lookup / insert / update / transactional
check-and-update (BEGIN IMMEDIATE + SELECT + UPDATE, the SQLite
analogue of the Redis Lua script's atomicity) at a stated dataset
size, with p50/p95/p99 latency and throughput.

HONEST SCOPE: this is a local SQLite file on this machine. It is
NOT production Redis/Postgres/Kafka proof -- no network, no
replication, no failover, single writer. It only shows the shape
and rough local cost of the state operations.

Run: python3 benchmark_state_store.py
"""

import hashlib
import os
import sqlite3
import statistics
import tempfile
import time

DATASET_KEYS = 100_000
OPS = 20_000


def percentile(samples, pct):
    ordered = sorted(samples)
    index = min(len(ordered) - 1, int(len(ordered) * pct / 100))
    return ordered[index] * 1e6  # microseconds


def bench(name, fn, ops=OPS):
    samples = []
    start = time.perf_counter()
    for i in range(ops):
        t0 = time.perf_counter()
        fn(i)
        samples.append(time.perf_counter() - t0)
    elapsed = time.perf_counter() - start
    print(f"{name:28s} ops={ops:6,}  {ops / elapsed:10,.0f} ops/s  "
          f"p50={percentile(samples, 50):8.1f}us  "
          f"p95={percentile(samples, 95):8.1f}us  "
          f"p99={percentile(samples, 99):8.1f}us")
    return ops / elapsed


def main():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    try:
        conn = sqlite3.connect(path)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute(
            "CREATE TABLE limiter_state ("
            " key_hash BLOB PRIMARY KEY, debt REAL NOT NULL,"
            " updated_at REAL NOT NULL)")
        conn.execute(
            "CREATE INDEX idx_limiter_updated ON limiter_state(updated_at)")
        keys = [hashlib.sha256(f"client-{i}".encode()).digest()
                for i in range(DATASET_KEYS)]
        start = time.perf_counter()
        conn.executemany(
            "INSERT INTO limiter_state VALUES (?, 0.0, 0.0)",
            [(k,) for k in keys])
        conn.commit()
        print(f"dataset: {DATASET_KEYS:,} keys inserted in "
              f"{time.perf_counter() - start:.2f}s "
              f"(db file {os.path.getsize(path) / 1e6:.1f} MB, WAL, "
              f"synchronous=NORMAL)")

        cur = conn.cursor()
        bench("lookup (PK select)",
              lambda i: cur.execute(
                  "SELECT debt FROM limiter_state WHERE key_hash=?",
                  (keys[i % DATASET_KEYS],)).fetchone())
        bench("lookup miss",
              lambda i: cur.execute(
                  "SELECT debt FROM limiter_state WHERE key_hash=?",
                  (hashlib.sha256(f"miss-{i}".encode()).digest(),)
                  ).fetchone())
        bench("update (debt += 1)",
              lambda i: (cur.execute(
                  "UPDATE limiter_state SET debt=debt+1, updated_at=?"
                  " WHERE key_hash=?",
                  (float(i), keys[i % DATASET_KEYS])),
                  conn.commit()))
        new_keys = [hashlib.sha256(f"new-{i}".encode()).digest()
                    for i in range(OPS)]
        bench("insert new key",
              lambda i: (cur.execute(
                  "INSERT INTO limiter_state VALUES (?, 1.0, ?)",
                  (new_keys[i], float(i))), conn.commit()))

        def txn_check_update(i):
            cur.execute("BEGIN IMMEDIATE")
            row = cur.execute(
                "SELECT debt FROM limiter_state WHERE key_hash=?",
                (keys[i % DATASET_KEYS],)).fetchone()
            if row is not None and row[0] < 1e9:
                cur.execute(
                    "UPDATE limiter_state SET debt=debt+1"
                    " WHERE key_hash=?", (keys[i % DATASET_KEYS],))
            conn.commit()

        bench("txn check-and-update", txn_check_update)
        bench("expiry sweep (index range)",
              lambda i: cur.execute(
                  "SELECT COUNT(*) FROM limiter_state"
                  " WHERE updated_at < ?", (float(i),)).fetchone(),
              ops=2_000)
        conn.close()
        print("scope: local SQLite model only -- NOT production "
              "Redis/Postgres/Kafka proof (no network/replication/"
              "failover, single writer).")
    finally:
        for suffix in ("", "-wal", "-shm"):
            try:
                os.unlink(path + suffix)
            except OSError:
                pass


if __name__ == "__main__":
    main()
