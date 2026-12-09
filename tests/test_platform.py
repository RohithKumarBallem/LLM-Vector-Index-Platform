import json
import types

import numpy as np
import pytest

from vecplat.agents import make_agents
from vecplat.cluster import ShardedSearch
from vecplat.indexes import FAMILIES, Flat
from vecplat.llm import ClaudeProposer
from vecplat.policy import Catalog, search_with_policy
from vecplat.tournament import run
from vecplat.workload import Workload, evaluate, synthetic

X = synthetic(3000, 32, clusters=24)


@pytest.fixture(scope="module")
def wl():
    return Workload.build(X, 60)


GENEROUS = {"nprobe": 64, "rerank": 32, "probes": 8, "ef": 512}


@pytest.mark.parametrize("family", list(FAMILIES))
def test_each_index_reaches_high_recall_with_enough_effort(wl, family):
    build = {"tables": 16, "bits": 8} if family == "lsh" else {"degree": 32} if family == "graph" else {}
    score = evaluate(wl, FAMILIES[family](X, **build), GENEROUS, "adaptive")
    assert score.recall >= 0.9, (family, score.recall)
    assert score.violations == 0


@pytest.mark.parametrize("strategy", ["prefilter", "postfilter", "adaptive"])
def test_no_strategy_leaks_forbidden_rows(wl, strategy):
    index = FAMILIES["ivf"](X)
    for q, role in zip(wl.queries, wl.roles):
        mask = wl.catalog.mask(role)
        ids = search_with_policy(index, X, q, 10, {"nprobe": 4}, mask, strategy)
        assert mask[ids].all()


def test_exact_search_matches_truth(wl):
    score = evaluate(wl, Flat(X), {}, "prefilter")
    assert score.recall == 1.0 and score.violations == 0


def test_sql_grants_and_revocation():
    cat = Catalog()
    cat.add_items(range(4), np.eye(4), [0, 0, 1, 1], [0, 2, 0, 2])
    cat.grant("r", 0, 1)
    assert cat.mask("r").tolist() == [True, False, False, False]
    cat.grant("r", 1, 2)
    assert cat.mask("r").tolist() == [True, False, True, True]
    cat.revoke("r", 1)
    assert cat.mask("r").tolist() == [True, False, False, False]
    assert not cat.mask("nobody").any()


def test_there_are_31_distinct_agents():
    agents = make_agents()
    assert len(agents) == 31 and len({a.name for a in agents}) == 31


def test_tournament_end_to_end():
    report = run(synthetic(1500, 24, clusters=12), trials=3, n_queries=30, finalists=3, log=lambda _: None)
    assert report["agents"] == 31 and len(report["leaderboard"]) == 31
    assert report["winner"] is not None and report["winner"]["violations"] == 0


def _client(payload, stop="end_turn"):
    def create(**kwargs):
        create.kwargs = kwargs
        return types.SimpleNamespace(stop_reason=stop, content=[types.SimpleNamespace(type="text", text=json.dumps(payload))])

    return types.SimpleNamespace(beta=types.SimpleNamespace(messages=types.SimpleNamespace(create=create))), create


def test_llm_proposer_accepts_valid_and_rejects_invalid():
    space = {"build": {"nlist": [64, 128]}, "effort": {"nprobe": [4, 8]}}
    client, create = _client({"build": {"nlist": 128}, "effort": {"nprobe": 8}})
    trial = ClaudeProposer(client).propose("ivf", space, [])
    assert trial.build == {"nlist": 128} and trial.effort == {"nprobe": 8}
    assert create.kwargs["model"] == "claude-opus-5-5"
    for bad in (_client({"build": {"nlist": 7}, "effort": {"nprobe": 8}}), _client({}, stop="refusal")):
        proposer = ClaudeProposer(bad[0])
        assert proposer.propose("ivf", space, []) is None and proposer.failures == 1


def test_cluster_fails_over_and_heals(tmp_path):
    db = str(tmp_path / "items.db")
    x = synthetic(1200, 16, clusters=8)
    Catalog(db).add_items(range(len(x)), x, np.zeros(len(x)), np.zeros(len(x)))
    cluster = ShardedSearch(db, shards=2, replicas=2)
    try:
        q = x[17]
        before = cluster.search(q, 5, nprobe=64)
        assert before[0] == 17
        cluster.groups[0][0].process.kill()
        cluster.groups[0][0].process.join()
        for _ in range(3):
            assert np.array_equal(cluster.search(q, 5, nprobe=64), before)
        assert cluster.failovers >= 1
        assert cluster.heal() == 1
        assert np.array_equal(cluster.search(q, 5, nprobe=64), before)
        allowed = np.arange(len(x)) % 2 == 0
        assert (cluster.search(q, 5, nprobe=64, allowed=allowed) % 2 == 0).all()
        for r in cluster.groups[1]:
            r.process.kill()
            r.process.join()
        with pytest.raises(RuntimeError):
            cluster.search(q, 5)
    finally:
        cluster.close()


def test_duplicate_vectors_do_not_lower_exact_recall():
    dup = np.concatenate([X[:500]] * 3)
    w = Workload.build(dup, 40)
    assert evaluate(w, Flat(dup), {}, "prefilter").recall == 1.0


def test_bundled_aasld_data_is_consistent():
    from pathlib import Path

    data = Path(__file__).resolve().parent.parent / "data"
    vectors, policy = np.load(data / "aasld_embeddings.npy", mmap_mode="r"), np.load(data / "aasld_policy.npz")
    assert len(vectors) == len(policy["tenant"]) == len(policy["level"]) == 12788
    assert set(np.unique(policy["level"])) <= {0, 1, 2} and policy["tenant"].max() < 10
