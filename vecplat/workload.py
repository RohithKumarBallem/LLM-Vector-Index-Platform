"""Datasets, access-controlled query workloads and the evaluation of one configuration."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .indexes import FAMILIES, normalize
from .policy import Catalog, search_with_policy

K = 10
RECALL_TARGET = 0.95


def synthetic(n: int = 20000, dim: int = 64, clusters: int = 64, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal((clusters, dim))
    x = centres[rng.integers(0, clusters, n)] + 0.55 * rng.standard_normal((n, dim))
    return normalize(x)


@dataclass
class Workload:
    vectors: np.ndarray
    catalog: Catalog
    queries: np.ndarray
    roles: list[str]
    truth: list[np.ndarray]

    @classmethod
    def build(cls, vectors: np.ndarray, n_queries: int = 200, seed: int = 1, labels=None) -> "Workload":
        """``labels`` = (tenants, levels) per vector; random but fixed when omitted."""
        rng = np.random.default_rng(seed)
        n = len(vectors)
        cat = Catalog()
        if labels is None:  # item metadata depends only on a fixed seed so tune and holdout sets share policies
            meta = np.random.default_rng(1234)
            labels = (meta.integers(0, 10, n), meta.integers(0, 3, n))
        cat.add_items(range(n), vectors, labels[0], labels[1])
        for t in range(10):
            cat.grant("admin", t, 2)          # sees everything
            if t < 5:
                cat.grant("analyst", t, 1)    # about a third
        cat.grant("intern", 0, 0)             # a few percent
        picks = rng.integers(0, n, n_queries)
        queries = normalize(vectors[picks] + 0.25 / np.sqrt(vectors.shape[1]) * rng.standard_normal((n_queries, vectors.shape[1])))
        roles = [("admin", "analyst", "intern")[i] for i in rng.choice(3, n_queries, p=[0.5, 0.35, 0.15])]
        truth = []
        for q, role in zip(queries, roles):
            ids = np.flatnonzero(cat.mask(role))
            truth.append(ids[np.argsort(-(vectors[ids] @ q))[:K]])
        return cls(vectors, cat, queries, roles, truth)


@dataclass
class Score:
    recall: float
    p50_ms: float
    p95_ms: float
    qps: float
    violations: int

    @property
    def feasible(self) -> bool:
        return self.violations == 0 and self.recall >= RECALL_TARGET

    def objective(self) -> float:
        """Lower is better. Any feasible config beats every infeasible one."""
        if self.feasible:
            return self.p50_ms
        return 1e6 * (1 + self.violations) + 1e5 * max(0.0, RECALL_TARGET - self.recall)

    @property
    def mean_ms(self) -> float:
        return 1000.0 / self.qps


class IndexCache:
    def __init__(self, vectors: np.ndarray):
        self.vectors, self._built = vectors, {}

    def get(self, family: str, build: dict):
        key = (family, tuple(sorted(build.items())))
        if key not in self._built:
            self._built[key] = FAMILIES[family](self.vectors, **build)
        return self._built[key]


def count_hits(vectors: np.ndarray, q: np.ndarray, ids: np.ndarray, truth: np.ndarray) -> int:
    """Tie-aware: a result counts if it is as similar as the k-th true neighbour, so
    returning a duplicate of a true neighbour is not scored as a miss."""
    if not len(truth) or not len(ids):
        return 0
    threshold = float((vectors[truth] @ q).min()) - 1e-5
    return min(len(truth), int(((vectors[ids] @ q) >= threshold).sum()))


def evaluate(wl: Workload, index, effort: dict, strategy: str, repeats: int = 1) -> Score:
    latencies = np.full(len(wl.queries), np.inf)
    hits = total = violations = 0
    for rep in range(repeats):
        for i, (q, role) in enumerate(zip(wl.queries, wl.roles)):
            mask = wl.catalog.mask(role)
            t0 = time.perf_counter()
            ids = search_with_policy(index, wl.vectors, q, K, effort, mask, strategy)
            latencies[i] = min(latencies[i], (time.perf_counter() - t0) * 1000)  # best of repeats damps noise
            if rep == 0:
                violations += int((~mask[ids]).sum())
                hits += count_hits(wl.vectors, q, ids, wl.truth[i])
                total += len(wl.truth[i])
    return Score(hits / max(total, 1), float(np.median(latencies)), float(np.percentile(latencies, 95)),
                 float(1000.0 / latencies.mean()), violations)
