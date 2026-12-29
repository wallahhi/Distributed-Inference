"""Tests for orchestrator/planner.py. Needs no cluster and no packages.

    python tests/test_planner.py
"""

import itertools
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "orchestrator"))

from planner import (  # noqa: E402
    ORCH, Link, Node, NoPlan, Request, best_spare, evaluate, plan_chain, split_layers,
)


def brute_force(nodes, links, req, min_nodes):
    """Try every order of every group; no dynamic programming."""
    best = None
    for size in range(min_nodes, len(nodes) + 1):
        for order in itertools.permutations(nodes, size):
            group = sorted(order, key=lambda n: n.id)
            counts = split_layers(group, req.n_layers)
            if counts is None:
                continue
            by_id = {n.id: k for n, k in zip(group, counts)}
            try:
                p = evaluate(list(order), [by_id[n.id] for n in order], links, req)
            except NoPlan:
                continue
            key = (not p.meets_target, p.request_ms)
            if best is None or key < best:
                best = key
    return best


def test_against_brute_force(rounds: int = 400) -> None:
    rng = random.Random(7)
    planned = impossible = multi = missed = 0
    for _ in range(rounds):
        n = rng.randint(1, 5)
        nodes = [Node(i + 1, d := rng.uniform(0.2, 12), d * rng.uniform(1, 20), rng.randint(0, 9),
                      rng.choice([0, rng.uniform(0, 10)]))
                 for i in range(n)]
        links = {(a, b): Link(rng.uniform(0.1, 40), rng.uniform(5, 1000))
                 for a in range(n + 1) for b in range(n + 1)
                 if a != b and rng.random() > 0.1}   # 10% of links don't work
        req = Request(n_layers=rng.randint(1, 12), bytes_per_token=3072, target_tps=rng.choice([1, 20, 60]))
        min_nodes = rng.randint(1, 2)
        expected = brute_force(nodes, links, req, min_nodes)
        try:
            p = plan_chain(nodes, links, req, min_nodes)
        except NoPlan:
            assert expected is None, "planner gave up although a chain exists"
            impossible += 1
            continue
        assert expected is not None
        assert (not p.meets_target) == expected[0]
        assert math.isclose(p.request_ms, expected[1], rel_tol=1e-9)
        caps = {x.id: x.max_layers for x in nodes}
        assert sum(p.layers) == req.n_layers and len(set(p.chain)) == len(p.chain) >= min_nodes
        assert all(1 <= k <= caps[i] for i, k in zip(p.chain, p.layers))
        planned += 1
        multi += len(p.chain) > 1
        missed += not p.meets_target
    assert min(planned, impossible, multi, missed) >= 20, (planned, impossible, multi, missed)
    print(f"PASS: same result as brute force on {planned} random clusters "
          f"({multi} with several nodes), {impossible} correctly impossible")


def test_split_is_optimal() -> None:
    """No other split makes the slowest node faster."""
    rng = random.Random(3)
    for _ in range(200):
        nodes = [Node(i, rng.uniform(0.5, 10), 1, rng.randint(1, 8), rng.uniform(0, 5)) for i in range(3)]
        total = rng.randint(3, 12)
        got = split_layers(nodes, total)
        options = [c for c in itertools.product(*(range(1, n.max_layers + 1) for n in nodes)) if sum(c) == total]
        assert (got is None) == (not options)
        if got:
            slowest = lambda c: max(n.step_ms(k) for k, n in zip(c, nodes))  # noqa: E731
            assert math.isclose(slowest(got), min(map(slowest, options)))
    print("PASS: layer split keeps the slowest node as fast as possible")


def full_mesh(ids, latency=5.0, mbps=100.0):
    pts = [ORCH, *ids]
    return {(a, b): Link(latency, mbps) for a in pts for b in pts if a != b}


def test_examples() -> None:
    a, b, c = Node(1, 2, 20, 99), Node(2, 4, 40, 99), Node(3, 8, 80, 99)
    links = full_mesh([1, 2, 3])
    req = Request(n_layers=12, bytes_per_token=3072)
    assert split_layers([a, b, c], 12) == [8, 3, 1]
    assert plan_chain([a, b, c], links, req).chain == [1], "one fast node beats a chain"
    assert len(plan_chain([a, b, c], links, req, min_nodes=3).chain) == 3
    # An extra node must save more than it costs, even when links are almost free.
    twins = [Node(1, 4, 40, 99, 5), Node(2, 3.9, 39, 5, 5)]
    slow_ok = Request(n_layers=12, bytes_per_token=3072, target_tps=1)
    assert plan_chain(twins, full_mesh([1, 2], latency=0.01), slow_ok).chain == [1]
    small = Node(1, 2, 20, 5)
    p = plan_chain([small, b, c], links, req)
    assert sorted(p.chain) == [1, 2] and dict(zip(p.chain, p.layers))[1] == 5, "memory limit respected"
    # Two groups on fast links, joined by slow ones: cross the slow part only once.
    ids = [1, 2, 3, 4]
    links = full_mesh(ids, latency=50)
    for x, y in [(1, 3), (2, 4)]:
        links[x, y] = links[y, x] = Link(1, 1000)
    p = plan_chain([Node(i, 1, 10, 3) for i in ids], links, req)
    assert {frozenset(p.chain[:2]), frozenset(p.chain[2:])} == {frozenset({1, 3}), frozenset({2, 4})}, p.chain
    print("PASS: worked examples (fast node alone, minimum size, memory limit, slow links)")


def test_best_spare() -> None:
    nodes = {4: Node(4, 1, 1, 2), 5: Node(5, 9, 90, 12), 6: Node(6, 2, 20, 12)}
    req = Request(n_layers=12, bytes_per_token=3072)
    links = full_mesh([1, 2, 4, 5, 6])
    assert best_spare([4, 5, 6, 7], 4, 1, 2, nodes, links, req) == 6   # 4 is faster but too small
    assert best_spare([4, 7], 4, 1, 2, nodes, links, req) == 7         # unmeasured beats too small
    assert best_spare([4], 4, 1, 2, nodes, links, req) is None
    print("PASS: spare chosen by speed, links and memory")


if __name__ == "__main__":
    test_split_is_optimal()
    test_against_brute_force()
    test_examples()
    test_best_spare()
    print("\nAll checks passed.")
