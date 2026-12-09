"""Sharded, replicated search service made of worker processes.

The SQLite file is the durable source of truth. Each replica loads its shard from it,
so a replica that dies is replaced by another immediately and rebuilt afterwards.
"""
from __future__ import annotations

import multiprocessing as mp
import sqlite3

import numpy as np

from .indexes import IVF, top_k


def _worker(db_path: str, shard: int, shards: int, conn) -> None:
    db = sqlite3.connect(db_path)
    rows = db.execute("SELECT id, vec FROM items WHERE id % ? = ? ORDER BY id", (shards, shard)).fetchall()
    db.close()
    ids = np.array([r[0] for r in rows])
    x = np.stack([np.frombuffer(r[1], dtype=np.float32) for r in rows])
    index = IVF(x, nlist=max(1, int(len(x) ** 0.5)))
    conn.send("ready")
    while True:
        msg = conn.recv()
        if msg is None:
            return
        q, k, nprobe, allowed = msg
        local = index.search(q, k, {"nprobe": nprobe}, None if allowed is None else allowed[ids])
        conn.send((ids[local], x[local] @ q))


class Replica:
    def __init__(self, ctx, db_path, shard, shards):
        self.conn, child = ctx.Pipe()
        self.process = ctx.Process(target=_worker, args=(db_path, shard, shards, child), daemon=True)
        self.process.start()
        child.close()
        if not self.conn.poll(120) or self.conn.recv() != "ready":
            raise RuntimeError(f"replica of shard {shard} failed to start")

    def request(self, payload, timeout: float):
        self.conn.send(payload)
        if not self.conn.poll(timeout):
            raise TimeoutError("replica did not answer")
        return self.conn.recv()

    def stop(self):
        try:
            self.conn.send(None)
        except (BrokenPipeError, OSError):
            pass
        self.process.join(2)
        if self.process.is_alive():
            self.process.kill()
        self.conn.close()


class ShardedSearch:
    def __init__(self, db_path: str, shards: int = 2, replicas: int = 2, timeout: float = 10.0):
        self.ctx = mp.get_context("spawn")
        self.db_path, self.shards, self.timeout = db_path, shards, timeout
        self.groups = [[Replica(self.ctx, db_path, s, shards) for _ in range(replicas)] for s in range(shards)]
        self._turn = 0
        self.failovers = 0

    def search(self, q, k: int = 10, nprobe: int = 8, allowed: np.ndarray | None = None) -> np.ndarray:
        self._turn += 1
        ids, scores = [], []
        for s, group in enumerate(self.groups):
            for attempt in range(len(group)):
                replica = group[(self._turn + attempt) % len(group)]  # round-robin reads
                try:
                    i, sc = replica.request((q, k, nprobe, allowed), self.timeout)
                    ids.append(i)
                    scores.append(sc)
                    break
                except (BrokenPipeError, EOFError, OSError, TimeoutError):
                    self.failovers += 1
            else:
                raise RuntimeError(f"all replicas of shard {s} are down")
        return top_k(np.concatenate(ids), np.concatenate(scores), k)

    def heal(self) -> int:
        """Replace dead replicas by rebuilding them from SQL. Returns how many."""
        replaced = 0
        for s, group in enumerate(self.groups):
            for r, replica in enumerate(group):
                if not replica.process.is_alive():
                    replica.stop()
                    group[r] = Replica(self.ctx, self.db_path, s, self.shards)
                    replaced += 1
        return replaced

    def close(self):
        for group in self.groups:
            for replica in group:
                replica.stop()
