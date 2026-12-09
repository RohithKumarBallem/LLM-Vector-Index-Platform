# LLM Vector Index Platform

A vector search platform in Python and SQL: several index families built from scratch, row-level
access policies enforced during search, replicated shards that survive process failures, and a
pipeline of 31 autonomous agents that competes to find the best query configuration.

## Components

| Area | What it does | Source |
|---|---|---|
| Vector indexes | Exact scan, IVF, IVF with 8-bit scalar quantisation, IVF with product quantisation, multi-probe LSH, k-NN graph search | `vecplat/indexes.py` |
| Access policies | Tenant and clearance grants in SQL; `prefilter`, `postfilter` and `adaptive` enforcement | `vecplat/policy.py` |
| Fault tolerance | Sharded, replicated worker processes; round-robin reads, failover, rebuild of dead replicas from SQL | `vecplat/cluster.py` |
| Agents | 31 agents: 5 index families x 3 search strategies x 2 filter strategies, plus an exact baseline | `vecplat/agents.py` |
| LLM proposals | Claude proposes the next configuration as schema-constrained JSON; invalid output falls back to the agent's own search | `vecplat/llm.py` |
| Evaluation | Tie-aware recall@10 against exact filtered search, latency percentiles, policy-violation count; finalists re-measured on held-out queries | `vecplat/workload.py`, `vecplat/tournament.py` |

## Run

```bash
pip install -e ".[dev]"
pytest
python -m vecplat tournament                          # synthetic clustered vectors
python -m vecplat tournament --aasld                  # bundled AASLD guideline embeddings and policies
python -m vecplat tournament --npy embeddings.npy     # your own embeddings
pip install -e ".[llm]" && python -m vecplat tournament --llm   # LLM-proposed configurations
```

For stable latency comparisons set `OMP_NUM_THREADS=1`. The report is written to `results/`.

## How the agents compete

1. Every agent owns an index family, a search strategy (`random`, `hillclimb` or `bisect`) and a
   filter strategy.
2. It proposes a configuration, observes recall and latency on the tuning queries, and proposes again
   until its trial budget is spent.
3. A configuration is eligible only if it returns **no row the caller may not read** and reaches the
   recall target. Among eligible configurations, lower median latency wins.
4. The leaders are re-run on queries none of them tuned on, which decides the winner.

Without `--llm` the agents use their own search strategies and need no model or API key.

## Bundled data

`data/aasld_embeddings.npy` holds 12,788 sentence-embedding vectors (768 dimensions) of AASLD practice
guideline sections. `data/aasld_policy.npz` derives each vector's access labels from the guideline
metadata: the tenant is the source guideline and the clearance level is the section heading depth (h2 → 0, h3 → 1, deeper → 2).
`scripts/extract_aasld_policy.py` regenerates it.

## Design notes

- Shards and replicas are processes on one machine.
- The indexes are written in NumPy to be readable and comparable with each other, not to replace a
  native vector database.
