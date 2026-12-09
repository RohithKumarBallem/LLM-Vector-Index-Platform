from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from .indexes import normalize
from .tournament import run
from .workload import synthetic


def main() -> None:
    ap = argparse.ArgumentParser(prog="vecplat")
    ap.add_argument("command", choices=["tournament"])
    ap.add_argument("--aasld", action="store_true", help="use the bundled AASLD guideline embeddings and metadata-derived access policies")
    ap.add_argument("--npy", help="use your own embeddings (N x D float array) instead of synthetic data")
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--trials", type=int, default=8)
    ap.add_argument("--queries", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--llm", action="store_true", help="let Claude propose configurations (needs credentials)")
    ap.add_argument("--out", default="results/tournament.json")
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)

    labels = None
    if a.aasld:
        here = Path(__file__).resolve().parent.parent / "data"
        vectors = normalize(np.load(here / "aasld_embeddings.npy"))
        policy = np.load(here / "aasld_policy.npz")
        labels = (policy["tenant"], policy["level"])
    else:
        vectors = normalize(np.load(a.npy)) if a.npy else synthetic(a.n, a.dim, seed=a.seed)
    proposer = None
    if a.llm:
        from .llm import ClaudeProposer

        proposer = ClaudeProposer()
    report = run(vectors, a.trials, a.queries, seed=a.seed, proposer=proposer, labels=labels)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print("\nfinalists on held-out queries:")
    for r in report["finalists"]:
        print(f"  {r['agent']:32s} recall={r['recall']:.3f} p50={r['p50_ms']:.3f}ms p95={r['p95_ms']:.3f}ms "
              f"leaks={r['violations']} {'ok' if r['feasible'] else 'MISSED TARGET'}")
    w = report["winner"]
    print(f"\nwinner: {w['agent']} build={w['build']} effort={w['effort']}" if w else "\nno finalist met the target")


if __name__ == "__main__":
    main()
