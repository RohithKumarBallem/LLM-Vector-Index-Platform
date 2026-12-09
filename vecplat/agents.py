"""31 autonomous tuning agents.

Each agent owns an index family, a search strategy over that family's knobs and an
access-policy filter strategy: 5 families x 3 searchers x 2 filters = 30, plus an
exact-search baseline. An agent proposes a configuration, observes the measured
score, and proposes again until its trial budget is spent.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SPACE: dict[str, dict[str, dict[str, list[int]]]] = {
    "ivf": {"build": {"nlist": [64, 128, 256]}, "effort": {"nprobe": [4, 8, 16, 32, 64]}},
    "ivf_sq8": {"build": {"nlist": [64, 128, 256]}, "effort": {"nprobe": [4, 8, 16, 32, 64], "rerank": [2, 4, 8]}},
    "ivf_pq": {"build": {"nlist": [64, 128, 256], "m": [8, 16]}, "effort": {"nprobe": [4, 8, 16, 32, 64], "rerank": [4, 8, 16, 32]}},
    "lsh": {"build": {"tables": [8, 16], "bits": [8, 10, 12]}, "effort": {"probes": [1, 2, 4, 6, 8]}},
    "graph": {"build": {"degree": [16, 32]}, "effort": {"ef": [32, 64, 128, 256, 512]}},
}
SEARCHERS = ("random", "hillclimb", "bisect")
FILTERS = ("adaptive", "postfilter")


@dataclass
class Trial:
    build: dict
    effort: dict
    objective: float = float("inf")
    score: object = None


@dataclass
class Agent:
    name: str
    family: str
    searcher: str
    strategy: str
    seed: int
    proposer: object = None  # optional LLM proposer
    history: list[Trial] = field(default_factory=list)

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)
        self._lo, self._hi = 0.0, 1.0

    def _space(self):
        return SPACE.get(self.family, {"build": {}, "effort": {}})

    def _pick(self, group: str) -> dict:
        return {k: v[self.rng.integers(len(v))] for k, v in self._space()[group].items()}

    def best(self) -> Trial | None:
        return min(self.history, key=lambda t: t.objective, default=None)

    def propose(self) -> Trial:
        if self.family == "flat":
            return Trial({}, {})
        if self.proposer is not None:
            suggestion = self.proposer.propose(self.family, self._space(), self.history)
            if suggestion is not None:
                return suggestion
        if self.searcher == "random" or not self.history:
            if self.searcher == "bisect":
                return self._at(0.5, self._pick("build"))
            return Trial(self._pick("build"), self._pick("effort"))
        if self.searcher == "hillclimb":
            return self._mutate(self.best())
        # bisect: binary search the smallest effort level that meets the recall target
        last = self.history[-1]
        mid = (self._lo + self._hi) / 2
        if last.score is not None and last.score.feasible:
            self._hi = mid
        else:
            self._lo = mid
        build = self.best().build
        if self._hi - self._lo < 0.12:  # converged: try another build configuration
            self._lo, self._hi, build = 0.0, 1.0, self._pick("build")
        return self._at((self._lo + self._hi) / 2, build)

    def _at(self, level: float, build: dict) -> Trial:
        """Map a level in [0, 1] to every effort knob (higher = more accurate)."""
        effort = {k: v[min(len(v) - 1, int(level * len(v)))] for k, v in self._space()["effort"].items()}
        return Trial(dict(build), effort)

    def _mutate(self, best: Trial) -> Trial:
        build, effort = dict(best.build), dict(best.effort)
        knobs = [("build", k) for k in build] + [("effort", k) for k in effort] * 3  # effort is cheap to change
        group, key = knobs[self.rng.integers(len(knobs))]
        values = self._space()[group][key]
        target = build if group == "build" else effort
        i = values.index(target[key]) if target[key] in values else 0
        if best.score is not None and not best.score.feasible and group == "effort":
            step = 1
        else:
            step = int(self.rng.choice([-1, 1]))
        target[key] = values[int(np.clip(i + step, 0, len(values) - 1))]
        return Trial(build, effort)

    def observe(self, trial: Trial, score) -> None:
        trial.score, trial.objective = score, score.objective()
        self.history.append(trial)


def make_agents(seed: int = 0, proposer=None) -> list[Agent]:
    agents = [Agent("exact-scan-baseline", "flat", "none", "prefilter", seed)]
    i = 1
    for family in SPACE:
        for searcher in SEARCHERS:
            for strategy in FILTERS:
                agents.append(Agent(f"{family}-{searcher}-{strategy}", family, searcher, strategy, seed + i, proposer))
                i += 1
    return agents
