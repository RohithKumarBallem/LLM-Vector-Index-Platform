"""Vector indexes over L2-normalised float32 vectors (inner product similarity).

Every index implements ``search(q, k, effort, allowed)`` where ``allowed`` is an
optional boolean mask applied while scoring (pre-filtering).
"""
from __future__ import annotations

import numpy as np


def normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(n == 0, 1, n)


def top_k(ids: np.ndarray, scores: np.ndarray, k: int) -> np.ndarray:
    if len(ids) > k:
        part = np.argpartition(-scores, k - 1)[:k]
        ids, scores = ids[part], scores[part]
    return ids[np.argsort(-scores, kind="stable")]


def kmeans(x: np.ndarray, k: int, iters: int, rng: np.random.Generator, spherical: bool = True):
    cent = x[rng.choice(len(x), size=k, replace=len(x) < k)].copy()
    assign = np.zeros(len(x), dtype=np.int64)
    for _ in range(iters):
        if spherical:
            assign = np.argmax(x @ cent.T, axis=1)
        else:  # squared L2, for product-quantiser codebooks
            assign = np.argmin((x * x).sum(1)[:, None] - 2 * x @ cent.T + (cent * cent).sum(1)[None], axis=1)
        sums = np.zeros_like(cent)
        np.add.at(sums, assign, x)
        counts = np.bincount(assign, minlength=k)
        live = counts > 0
        cent[live] = sums[live] / counts[live, None]
        if spherical:
            cent = normalize(cent)
    return cent, assign


class Flat:
    def __init__(self, x: np.ndarray, seed: int = 0):
        self.x = x

    def candidates(self, q, effort):
        return np.arange(len(self.x))

    def search(self, q, k, effort=None, allowed=None):
        ids = self.candidates(q, effort or {})
        if allowed is not None:
            ids = ids[allowed[ids]]
        if not len(ids):
            return ids
        vecs = self.x if len(ids) == len(self.x) else self.x[ids]
        return top_k(ids, vecs @ q, k)


class IVF:
    """Inverted file: probe the ``nprobe`` nearest of ``nlist`` clusters."""

    def __init__(self, x, nlist: int = 128, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.x = x
        nlist = min(nlist, len(x))
        self.centroids, _ = kmeans(x, nlist, 8, rng)
        assign = np.argmax(x @ self.centroids.T, axis=1)
        self.lists = [np.flatnonzero(assign == c) for c in range(nlist)]

    def candidates(self, q, effort):
        nprobe = min(effort.get("nprobe", 8), len(self.lists))
        sims = self.centroids @ q
        probe = np.argpartition(-sims, nprobe - 1)[:nprobe]
        return np.concatenate([self.lists[c] for c in probe])

    def _filtered(self, q, effort, allowed):
        ids = self.candidates(q, effort)
        return ids if allowed is None else ids[allowed[ids]]

    def search(self, q, k, effort=None, allowed=None):
        ids = self._filtered(q, effort or {}, allowed)
        if not len(ids):
            return ids
        return top_k(ids, self.x[ids] @ q, k)


class IVFSQ8(IVF):
    """IVF with 8-bit scalar-quantised vectors and exact re-ranking."""

    def __init__(self, x, nlist: int = 128, seed: int = 0):
        super().__init__(x, nlist, seed)
        self.lo = x.min(axis=0)
        self.step = np.maximum(x.max(axis=0) - self.lo, 1e-9) / 255.0
        self.codes = np.round((x - self.lo) / self.step).astype(np.uint8)

    def search(self, q, k, effort=None, allowed=None):
        effort = effort or {}
        ids = self._filtered(q, effort, allowed)
        if not len(ids):
            return ids
        # q . decode(code) = q . lo + (q * step) . code
        approx = self.codes[ids].astype(np.float32) @ (q * self.step)
        short = top_k(ids, approx, max(k, k * effort.get("rerank", 4)))
        return top_k(short, self.x[short] @ q, k)


class IVFPQ(IVF):
    """IVF with product quantisation (table-lookup scoring) and exact re-ranking."""

    def __init__(self, x, nlist: int = 128, m: int = 8, seed: int = 0):
        super().__init__(x, nlist, seed)
        rng = np.random.default_rng(seed + 1)
        self.bounds = np.linspace(0, x.shape[1], min(m, x.shape[1]) + 1).astype(int)
        train = x[rng.choice(len(x), size=min(len(x), 4000), replace=False)]
        self.books, codes = [], []
        for a, b in zip(self.bounds[:-1], self.bounds[1:]):
            book, _ = kmeans(train[:, a:b], min(256, len(train)), 6, rng, spherical=False)
            sub = x[:, a:b]
            d = -2 * sub @ book.T + (book * book).sum(1)[None]
            self.books.append(book)
            codes.append(np.argmin(d, axis=1))
        self.codes = np.stack(codes, axis=1).astype(np.uint8)
        self.col = np.arange(self.codes.shape[1])

    def search(self, q, k, effort=None, allowed=None):
        effort = effort or {}
        ids = self._filtered(q, effort, allowed)
        if not len(ids):
            return ids
        table = np.zeros((len(self.books), 256), dtype=np.float32)
        for i, (a, b) in enumerate(zip(self.bounds[:-1], self.bounds[1:])):
            table[i, : len(self.books[i])] = self.books[i] @ q[a:b]
        approx = table[self.col, self.codes[ids]].sum(axis=1)
        short = top_k(ids, approx, max(k, k * effort.get("rerank", 8)))
        return top_k(short, self.x[short] @ q, k)


class LSH:
    """Random-hyperplane hashing with multi-probe over the least certain bits."""

    def __init__(self, x, tables: int = 8, bits: int = 10, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.x = x
        self.mean = x.mean(axis=0)
        self.planes = rng.standard_normal((tables, bits, x.shape[1])).astype(np.float32)
        self.pow = 1 << np.arange(bits)
        self.buckets = []
        for t in range(tables):
            keys = ((x - self.mean) @ self.planes[t].T > 0) @ self.pow
            order = np.argsort(keys, kind="stable")
            uniq, start = np.unique(keys[order], return_index=True)
            self.buckets.append({int(u): s for u, s in zip(uniq, np.split(order, start[1:]))})

    def candidates(self, q, effort):
        probes = effort.get("probes", 2)
        proj = self.planes @ (q - self.mean)
        found = []
        for t, p in enumerate(proj):
            key = int((p > 0) @ self.pow)
            flips = np.argsort(np.abs(p))[:probes]
            for k in [key] + [key ^ int(self.pow[b]) for b in flips]:
                if k in self.buckets[t]:
                    found.append(self.buckets[t][k])
        return np.unique(np.concatenate(found)) if found else np.arange(0)

    def search(self, q, k, effort=None, allowed=None):
        ids = self.candidates(q, effort or {})
        if allowed is not None:
            ids = ids[allowed[ids]]
        if not len(ids):
            return ids
        return top_k(ids, self.x[ids] @ q, k)


class KNNGraph:
    """Navigable k-nearest-neighbour graph searched best-first with beam width ``ef``."""

    def __init__(self, x, degree: int = 16, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.x = x
        n = len(x)
        degree = min(degree, n - 1)
        near = max(1, degree * 3 // 4)
        nbrs = np.empty((n, degree), dtype=np.int64)
        for s in range(0, n, 1024):
            sims = x[s : s + 1024] @ x.T
            sims[np.arange(len(sims)), np.arange(s, s + len(sims))] = -np.inf
            nbrs[s : s + 1024, :near] = np.argpartition(-sims, near - 1, axis=1)[:, :near]
        # a few random long-range links keep separate clusters reachable
        nbrs[:, near:] = rng.integers(0, n, size=(n, degree - near))
        self.nbrs = nbrs
        self.entries = rng.choice(n, size=min(n, 64), replace=False)

    def search(self, q, k, effort=None, allowed=None):
        ef = max(k, (effort or {}).get("ef", 64))
        seen = np.zeros(len(self.x), dtype=bool)
        beam = self.entries
        seen[beam] = True
        scores = self.x[beam] @ q
        expanded = np.zeros(len(beam), dtype=bool)
        while True:
            if len(beam) > ef:
                keep = np.argpartition(-scores, ef - 1)[:ef]
                beam, scores, expanded = beam[keep], scores[keep], expanded[keep]
            todo = np.flatnonzero(~expanded)
            if not len(todo):
                break
            pick = todo[np.argsort(-scores[todo])[:8]]  # expand several nodes per round
            expanded[pick] = True
            new = np.unique(self.nbrs[beam[pick]].ravel())
            new = new[~seen[new]]
            seen[new] = True
            beam = np.concatenate([beam, new])
            scores = np.concatenate([scores, self.x[new] @ q])
            expanded = np.concatenate([expanded, np.zeros(len(new), dtype=bool)])
        if allowed is not None:  # traverse everything, return only permitted rows
            ok = allowed[beam]
            beam, scores = beam[ok], scores[ok]
        return top_k(beam, scores, k)


FAMILIES = {"flat": Flat, "ivf": IVF, "ivf_sq8": IVFSQ8, "ivf_pq": IVFPQ, "lsh": LSH, "graph": KNNGraph}
