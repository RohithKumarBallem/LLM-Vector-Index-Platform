"""Row-level access policies held in SQL, and the strategies that enforce them."""
from __future__ import annotations

import sqlite3

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS items (id INTEGER PRIMARY KEY, tenant INTEGER NOT NULL, level INTEGER NOT NULL, vec BLOB NOT NULL);
CREATE INDEX IF NOT EXISTS items_access ON items (tenant, level);
CREATE TABLE IF NOT EXISTS grants (role TEXT NOT NULL, tenant INTEGER NOT NULL, max_level INTEGER NOT NULL, PRIMARY KEY (role, tenant));
"""

ALLOWED_SQL = """
SELECT i.id FROM grants g JOIN items i ON i.tenant = g.tenant AND i.level <= g.max_level WHERE g.role = ?
"""


class Catalog:
    def __init__(self, path: str = ":memory:"):
        self.db = sqlite3.connect(path)
        self.db.executescript(SCHEMA)
        self._masks: dict[str, np.ndarray] = {}
        self._n: int | None = None

    def add_items(self, ids, vectors, tenants, levels) -> None:
        rows = [(int(i), int(t), int(lv), np.asarray(v, np.float32).tobytes()) for i, v, t, lv in zip(ids, vectors, tenants, levels)]
        with self.db:
            self.db.executemany("INSERT OR REPLACE INTO items VALUES (?,?,?,?)", rows)
        self._masks.clear()
        self._n = None

    def grant(self, role: str, tenant: int, max_level: int) -> None:
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO grants VALUES (?,?,?)", (role, tenant, max_level))
        self._masks.pop(role, None)

    def revoke(self, role: str, tenant: int) -> None:
        with self.db:
            self.db.execute("DELETE FROM grants WHERE role=? AND tenant=?", (role, tenant))
        self._masks.pop(role, None)

    def mask(self, role: str) -> np.ndarray:
        """Boolean mask of ids the role may read (ids are 0..n-1). Cached until policies change."""
        if role not in self._masks:
            if self._n is None:
                self._n = self.db.execute("SELECT COALESCE(MAX(id), -1) + 1 FROM items").fetchone()[0]
            m = np.zeros(self._n, dtype=bool)
            ids = [r[0] for r in self.db.execute(ALLOWED_SQL, (role,))]
            m[ids] = True
            self._masks[role] = m
        return self._masks[role]


def search_with_policy(index, vectors: np.ndarray, q: np.ndarray, k: int, effort: dict, mask: np.ndarray, strategy: str) -> np.ndarray:
    """Never returns an id outside ``mask``, whatever the strategy.

    prefilter  - restrict candidates inside the index
    postfilter - over-fetch, drop forbidden ids, widen until k survive
    adaptive   - scan exactly when few rows are visible, otherwise prefilter
    """
    if strategy == "adaptive":
        visible = np.flatnonzero(mask) if mask.mean() < effort.get("scan_below", 0.15) else None
        if visible is None:
            return index.search(q, k, effort, mask)
        if not len(visible):
            return visible
        scores = vectors[visible] @ q
        part = np.argpartition(-scores, min(k, len(visible)) - 1)[:k]
        return visible[part][np.argsort(-scores[part])]
    if strategy == "prefilter":
        return index.search(q, k, effort, mask)
    if strategy == "postfilter":
        fetch = k * effort.get("overfetch", 4)
        while True:
            ids = index.search(q, fetch, effort, None)
            kept = ids[mask[ids]]
            if len(kept) >= k or fetch >= len(mask):
                return kept[:k]
            if len(ids) < fetch:  # the index has no more candidates: fall back to prefiltering
                return index.search(q, k, effort, mask)
            fetch *= 4
    raise ValueError(f"unknown strategy {strategy}")
