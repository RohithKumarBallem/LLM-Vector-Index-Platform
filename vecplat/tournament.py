"""Run the agents, then re-measure the leaders on queries none of them tuned on."""
from __future__ import annotations

import json

from .agents import make_agents
from .workload import IndexCache, Workload, evaluate


def run(vectors, trials: int = 8, n_queries: int = 200, finalists: int = 8, seed: int = 0, proposer=None, log=print,
        labels=None) -> dict:
    tune = Workload.build(vectors, n_queries, seed=seed + 1, labels=labels)
    holdout = Workload.build(vectors, n_queries, seed=seed + 1000, labels=labels)
    cache = IndexCache(tune.vectors)
    agents = make_agents(seed, proposer)
    for n, agent in enumerate(agents, 1):
        tried = {}
        for _ in range(1 if agent.family == "flat" else trials):
            trial = agent.propose()
            key = json.dumps([trial.build, trial.effort], sort_keys=True)
            if key not in tried:  # do not pay twice for the same configuration
                index = cache.get(agent.family, trial.build)
                tried[key] = evaluate(tune, index, trial.effort, agent.strategy)
            agent.observe(trial, tried[key])
        b = agent.best()
        log(f"[{n:2d}/{len(agents)}] {agent.name:32s} recall={b.score.recall:.3f} p50={b.score.p50_ms:.3f}ms "
            f"{'ok' if b.score.feasible else 'MISSED TARGET'}")

    ranked = sorted(agents, key=lambda a: a.best().objective)
    final = []
    for agent in ranked[:finalists] + [a for a in ranked[finalists:] if a.family == "flat"]:
        b = agent.best()
        score = evaluate(holdout, cache.get(agent.family, b.build), b.effort, agent.strategy, repeats=5)
        final.append({"agent": agent.name, "family": agent.family, "strategy": agent.strategy, "build": b.build,
                      "effort": b.effort, "recall": score.recall, "p50_ms": score.p50_ms, "p95_ms": score.p95_ms,
                      "mean_ms": score.mean_ms, "qps": score.qps, "violations": score.violations,
                      "feasible": score.feasible, "objective": score.objective()})
    final.sort(key=lambda r: r["objective"])
    leaderboard = [{"agent": a.name, "tuning_recall": a.best().score.recall, "tuning_p50_ms": a.best().score.p50_ms,
                    "feasible": a.best().score.feasible} for a in ranked]
    return {"agents": len(agents), "n_vectors": len(vectors), "dim": int(vectors.shape[1]),
            "winner": final[0] if final[0]["feasible"] else None, "finalists": final, "leaderboard": leaderboard,
            "llm_calls": getattr(proposer, "calls", 0), "llm_failures": getattr(proposer, "failures", 0)}
