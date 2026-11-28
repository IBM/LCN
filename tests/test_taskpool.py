# Tests of the SLURM task pool (experiments/slurm/taskpool.py): claims,
# requeue after a dead or restarted job, priority order, and the manifest
# expansion. Pure file operations; no solver.

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "experiments", "slurm"))

import taskpool as tp  # noqa: E402


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _logs_in_tmp(tmp_path, monkeypatch):
    monkeypatch.setattr(tp, "LOG_ROOT", str(tmp_path / "logroot"))


def test_logs_live_off_the_repository(tmp_path):
    pool = _pool(tmp_path, "a.tasks", 1)
    logs = os.path.join(pool.state, "logs")
    assert os.path.islink(logs)
    assert os.path.realpath(logs).startswith(str(tmp_path / "logroot"))


def _pool(tmp_path, name, n):
    p = tmp_path / name
    p.write_text("".join(f"echo {name} {i}\n" for i in range(n)))
    return tp.Pool(str(p))


def test_claims_are_unique_and_ordered(tmp_path):
    pool = _pool(tmp_path, "a.tasks", 3)
    got = [pool.claim("1 0") for _ in range(4)]
    assert got == [0, 1, 2, None]
    assert set(pool.claims()) == {0, 1, 2}
    pool.mark_done(1, 0)
    assert pool.is_done(1) and 1 not in pool.claims()
    assert pool.counts() == {"tasks": 3, "done": 1, "running": 2, "left": 0}


def test_requeue_of_dead_claims(tmp_path):
    pool = _pool(tmp_path, "a.tasks", 2)
    assert pool.claim("7 0") == 0 and pool.claim("7 0") == 1
    pool.mark_done(1, 0)
    pool.requeue([0, 1])                 # 1 is done: not requeued
    assert pool.counts()["left"] == 1
    assert pool.claim("8 0") == 0
    assert pool.claim("8 0") is None


def test_recover_own_requeues_earlier_restarts(tmp_path, monkeypatch):
    pool = _pool(tmp_path, "a.tasks", 2)
    q = tmp_path / "queue.txt"
    q.write_text(pool.path + "\n")
    assert pool.claim("42 0") == 0
    monkeypatch.setenv("SLURM_JOB_ID", "42")
    monkeypatch.setenv("SLURM_RESTART_COUNT", "1")
    tp.recover_own(str(q))
    assert pool.claim("42 1") == 0       # back from the requeue list


def test_queue_priority(tmp_path):
    a = _pool(tmp_path, "a.tasks", 1)
    b = _pool(tmp_path, "b.tasks", 1)
    q = tmp_path / "queue.txt"
    q.write_text(f"{a.path}\n# comment\n{b.path}\n")
    pools = tp.read_queue(str(q))
    assert [p.path for p in pools] == [a.path, b.path]


def test_make_expands_one_task_per_instance(tmp_path):
    m = tmp_path / "m.txt"
    m.write_text("tree_small_fr cve 3\ntree_small_fr exact_scip p10\n"
                 "cg_lp cjt_scip_cut q\n")
    out = tmp_path / "t.tasks"
    counts = tp.make([str(m)], str(out))
    lines = out.read_text().splitlines()
    n_tree = len([f for f in os.listdir(os.path.join(_ROOT, "benchmarks",
                                                     "tree_small_fr"))
                  if f.endswith(".lcn")])
    assert counts[0][3] == n_tree and len(lines) == sum(c[3] for c in counts)
    assert "--evidence-atoms 3" in lines[0] and f"--shard 0/{n_tree}" in lines[0]
    assert any("--evidence-frac 0.1" in ln for ln in lines)
    assert any("--evidence-sidecar" in ln for ln in lines)


def _claim_all(args):
    path, tag = args
    pool = tp.Pool(path)
    got = []
    while True:
        i = pool.claim(tag, spread=64)
        if i is None:
            return got
        got.append(i)
        pool.mark_done(i, 0)


def test_spread_claims_cover_every_task(tmp_path):
    pool = _pool(tmp_path, "a.tasks", 50)
    got = [pool.claim("1 0", spread=16) for _ in range(51)]
    assert got[-1] is None and sorted(got[:-1]) == list(range(50))


def test_concurrent_claims_never_duplicate(tmp_path):
    # Lock-free claims (flock does not exclude across GPFS nodes): many
    # processes race on one pool; every task is claimed exactly once.
    import multiprocessing as mp
    pool = _pool(tmp_path, "a.tasks", 400)
    with mp.get_context("spawn").Pool(16) as workers:
        res = workers.map(_claim_all, [(pool.path, f"{k} 0")
                                       for k in range(16)])
    got = [i for r in res for i in r]
    assert sorted(got) == list(range(400))
    assert pool.counts() == {"tasks": 400, "done": 400, "running": 0,
                             "left": 0}


def test_orphans_are_requeued(tmp_path):
    # A task below `next` that is neither claimed, done nor requeued (a
    # worker died between claim and run, or the old lock-based state) is
    # found by orphans() and requeued by the feeder.
    pool = _pool(tmp_path, "a.tasks", 4)
    for _ in range(3):
        pool.claim("5 0")
    pool.mark_done(0, 0)
    os.remove(os.path.join(pool.state, "claim", "1"))   # lost claim
    assert pool.orphans() == [1]
    q = tmp_path / "queue.txt"
    q.write_text(pool.path + "\n")
    assert tp.recover_dead(str(q), alive={"5"}) == 1
    assert pool.claim("6 0") == 1
    assert pool.orphans() == []


def test_requeue_marker_of_held_task_is_spent(tmp_path):
    # A stale marker for a task another worker holds must not hand it out
    # twice; the marker is dropped and the next fresh task is returned.
    pool = _pool(tmp_path, "a.tasks", 2)
    assert pool.claim("1 0") == 0
    open(os.path.join(pool.state, "requeued", "0"), "w").close()
    assert pool.claim("2 0") == 1
    assert pool.claim("3 0") is None
    assert not os.listdir(os.path.join(pool.state, "requeued"))
