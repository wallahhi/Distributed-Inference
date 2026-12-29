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


def whole(id, layer_ms, prefill_ms, layers, stage_ms=0.0) -> Node:
    """A node with room for `layers` layers of 1 MB, attention and FFN being equal."""
    return Node(id, layer_ms / 2, layer_ms / 2, prefill_ms / 2, prefill_ms / 2, layers, stage_ms)


def request(n_layers=12, target_tps=20.0, attn_mb=0.5, ffn_mb=0.5) -> Request:
    return Request(n_layers, 3072, attn_mb, ffn_mb, target_tps=target_tps)


def random_links(rng, n):
    return {(a, b): Link(rng.uniform(0.1, 40), rng.uniform(5, 1000))
            for a in range(n + 1) for b in range(n + 1)
            if a != b and rng.random() > 0.1}   # 10% of links don't work


def brute_force(nodes, links, req, min_nodes):
    """Whole layers: try every order of every group; no dynamic programming."""
    best = None
    for size in range(min_nodes, len(nodes) + 1):
        for order in itertools.permutations(nodes, size):
            group = sorted(order, key=lambda n: n.id)
            counts = split_layers(group, req)
            if counts is None:
                continue
            by_id = {n.id: 2 * k for n, k in zip(group, counts)}
            try:
                p = evaluate(list(order), [by_id[n.id] for n in order], links, req)
            except NoPlan:
                continue
            key = (not p.meets_target, p.request_ms)
            if best is None or key < best:
                best = key
    return best


def brute_force_cuts(nodes, links, req, min_nodes):
    """Half layers: every order of every group with every possible split."""
    best, end = None, 2 * req.n_layers
    for size in range(min_nodes, len(nodes) + 1):
        for order in itertools.permutations(nodes, size):
            for inner in itertools.combinations(range(1, end), size - 1):
                edges = [0, *inner, end]
                counts = [b - a for a, b in zip(edges, edges[1:])]
                if not all(req.fits(n, (b + 1) // 2 - (a + 1) // 2, b // 2 - a // 2)
                           for n, a, b in zip(order, edges, edges[1:])):
                    continue
                try:
                    p = evaluate(list(order), counts, links, req)
                except NoPlan:
                    break
                key = (not p.meets_target, sum(e % 2 for e in inner), p.request_ms)
                if best is None or key < best:
                    best = key
    return best


def test_against_brute_force(rounds: int = 400) -> None:
    rng = random.Random(7)
    planned = impossible = multi = missed = 0
    for _ in range(rounds):
        n = rng.randint(1, 5)
        nodes = [whole(i + 1, d := rng.uniform(0.2, 12), d * rng.uniform(1, 20), rng.randint(0, 9),
                       rng.choice([0, rng.uniform(0, 10)])) for i in range(n)]
        links = random_links(rng, n)
        req = request(rng.randint(2, 12), rng.choice([1, 20, 60]))
        min_nodes = rng.randint(1, 2)
        expected = brute_force(nodes, links, req, min_nodes)
        if expected is None:
            impossible += 1
            continue  # cutting layers is tested below
        p = plan_chain(nodes, links, req, min_nodes)
        assert (not p.meets_target) == expected[0] and not p.notes
        assert math.isclose(p.request_ms, expected[1], rel_tol=1e-9)
        assert sum(p.layers) == req.n_layers and len(set(p.chain)) == len(p.chain) >= min_nodes
        assert all(k == int(k) for k in p.layers), "whole layers fit, so no layer may be cut"
        planned += 1
        multi += len(p.chain) > 1
        missed += not p.meets_target
    assert min(planned, multi, missed) >= 20, (planned, multi, missed)
    print(f"PASS: whole layers: same result as brute force on {planned} random clusters ({multi} with several nodes)")


def test_cuts_against_brute_force(rounds: int = 1500) -> None:
    rng = random.Random(11)
    cut = impossible = missed = 0
    for _ in range(rounds):
        n = rng.randint(1, 4)
        req = request(rng.randint(1, 5), rng.choice([1, 20, 200]), attn_mb=rng.uniform(1, 3), ffn_mb=rng.uniform(1, 6))
        nodes = [Node(i + 1, *(rng.uniform(0.2, 9) for _ in range(4)), rng.uniform(0, 14), rng.uniform(0, 3))
                 for i in range(n)]
        links, min_nodes = random_links(rng, n), rng.randint(1, 2)
        if brute_force(nodes, links, req, min_nodes) is not None:
            continue
        expected = brute_force_cuts(nodes, links, req, min_nodes)
        try:
            p = plan_chain(nodes, links, req, min_nodes)
        except NoPlan:
            assert expected is None, "planner gave up although a chain exists"
            impossible += 1
            continue
        assert expected is not None
        assert (not p.meets_target) == expected[0]
        assert sum(sum(p.layers[:i]) % 1 > 0 for i in range(len(p.layers))) == expected[1], "too many cuts"
        assert math.isclose(p.request_ms, expected[2], rel_tol=1e-9)
        cut += 1
        missed += not p.meets_target
    assert min(cut, impossible, missed) >= 10, (cut, impossible, missed)
    print(f"PASS: cut layers: same result as brute force on {cut} clusters where whole layers don't fit, "
          f"{impossible} correctly impossible")


def test_split_is_optimal() -> None:
    """No other split makes the slowest node faster."""
    rng = random.Random(3)
    for _ in range(200):
        nodes = [whole(i, rng.uniform(0.5, 10), 1, rng.randint(1, 8), rng.uniform(0, 5)) for i in range(3)]
        req = request(rng.randint(3, 12))
        got = split_layers(nodes, req)
        options = [c for c in itertools.product(*(range(1, req.whole_layers(n) + 1) for n in nodes))
                   if sum(c) == req.n_layers]
        assert (got is None) == (not options)
        if got:
            slowest = lambda c: max(n.step_ms(k, k) for k, n in zip(c, nodes))  # noqa: E731
            assert math.isclose(slowest(got), min(map(slowest, options)))
    print("PASS: layer split keeps the slowest node as fast as possible")


def full_mesh(ids, latency=5.0, mbps=100.0):
    pts = [ORCH, *ids]
    return {(a, b): Link(latency, mbps) for a in pts for b in pts if a != b}


def test_examples() -> None:
    a, b, c = whole(1, 2, 20, 99), whole(2, 4, 40, 99), whole(3, 8, 80, 99)
    links, req = full_mesh([1, 2, 3]), request()
    assert split_layers([a, b, c], req) == [8, 3, 1]
    assert plan_chain([a, b, c], links, req).chain == [1], "one fast node beats a chain"
    assert len(plan_chain([a, b, c], links, req, min_nodes=3).chain) == 3
    # An extra node must save more than it costs, even when links are almost free.
    twins = [whole(1, 4, 40, 99, 5), whole(2, 3.9, 39, 5, 5)]
    assert plan_chain(twins, full_mesh([1, 2], latency=0.01), request(target_tps=1)).chain == [1]
    p = plan_chain([whole(1, 2, 20, 5), b, c], links, req)
    assert sorted(p.chain) == [1, 2] and dict(zip(p.chain, p.layers))[1] == 5, "memory limit respected"
    # Two groups on fast links, joined by slow ones: cross the slow part only once.
    ids = [1, 2, 3, 4]
    links = full_mesh(ids, latency=50)
    for x, y in [(1, 3), (2, 4)]:
        links[x, y] = links[y, x] = Link(1, 1000)
    p = plan_chain([whole(i, 1, 10, 3) for i in ids], links, req)
    assert {frozenset(p.chain[:2]), frozenset(p.chain[2:])} == {frozenset({1, 3}), frozenset({2, 4})}, p.chain
    # 5.5 + 6.5 layers of room: 5 + 6 whole layers are not enough, one cut is.
    p = plan_chain([whole(1, 1, 10, 5.5), whole(2, 1, 10, 6.5)], full_mesh([1, 2]), req)
    assert dict(zip(p.chain, p.layers)) == {1: 5.5, 2: 6.5} and "cut" in p.notes[0], p
    print("PASS: worked examples (one fast node, minimum size, memory, slow links, one cut)")


def test_best_spare() -> None:
    nodes = {4: whole(4, 1, 1, 2), 5: whole(5, 9, 90, 12), 6: whole(6, 2, 20, 12)}
    req, links = request(), full_mesh([1, 2, 4, 5, 6])
    assert best_spare([4, 5, 6, 7], 4, 4, 1, 2, nodes, links, req) == 6   # 4 is faster but too small
    assert best_spare([4, 7], 4, 4, 1, 2, nodes, links, req) == 7         # unmeasured beats too small
    assert best_spare([4], 4, 4, 1, 2, nodes, links, req) is None
    assert best_spare([4, 6], 0, 1, 1, 2, nodes, links, req) == 4         # a single FFN fits
    print("PASS: spare chosen by speed, links and memory")


if __name__ == "__main__":
    test_split_is_optimal()
    test_against_brute_force()
    test_cuts_against_brute_force()
    test_examples()
    test_best_spare()
    print("\nAll checks passed.")
