"""Choose which nodes form the chain, in what order, and how many layers each gets.

This file is only the algorithm: measurements in, plan out. It opens no sockets,
so it can be tested without a cluster (tests/test_planner.py).

Steps:
  1. Look at every group of nodes.
  2. Split the layers inside the group by speed, without exceeding any node's memory.
  3. Drop groups that can't hold the model or can't reach the target tokens/s.
  4. For each group, find the order with the cheapest links (dynamic programming).
  5. Keep the group with the lowest total time: compute + links. Compute includes
     a fixed cost per node, so a longer chain has to be worth it.
"""

import math
from dataclasses import dataclass, field

ORCH = 0          # stands for the orchestrator in link keys (node IDs start at 1)
MAX_EXACT = 12    # 2^12 groups; above this only the fastest nodes are considered


@dataclass(frozen=True)
class Node:
    id: int
    decode_ms: float    # time for one layer to process one new token
    prefill_ms: float   # time for one layer to process a prompt of Request.prompt_tokens
    max_layers: int     # how many layers fit in the memory this node offers
    stage_ms: float = 0.0  # fixed cost per step of using this node at all

    def step_ms(self, layers: int) -> float:
        """One new token through this node."""
        return self.stage_ms + layers * self.decode_ms

    @property
    def speed(self) -> float:
        """Layers per second, one token at a time."""
        return 1000.0 / self.decode_ms


@dataclass(frozen=True)
class Link:
    latency_ms: float
    mbps: float

    def ms(self, n_bytes: int) -> float:
        return self.latency_ms + n_bytes * 8 / (self.mbps * 1000.0)


@dataclass(frozen=True)
class Request:
    """The typical request a chain is optimised for."""
    n_layers: int
    bytes_per_token: int          # size of one token's activation
    prompt_tokens: int = 128
    new_tokens: int = 64
    target_tps: float = 20.0      # throughput the slowest node must allow


@dataclass
class Plan:
    chain: list[int]
    layers: list[int]
    token_ms: float               # one new token, through the whole chain and back
    prompt_ms: float              # the whole prompt, through the chain and back
    max_tps: float                # limit set by the slowest node, with many conversations
    request_ms: float             # what was minimised
    meets_target: bool
    notes: list[str] = field(default_factory=list)


class NoPlan(Exception):
    pass


def split_layers(nodes: list[Node], n_layers: int) -> list[int] | None:
    """Layers per node, in proportion to speed. None if the group can't hold them.

    Every node gets one layer; each further layer goes to the node that would
    finish it first (on a tie, to the faster one). That keeps the slowest node
    as fast as possible.
    """
    if len(nodes) > n_layers or any(n.max_layers < 1 for n in nodes):
        return None
    if sum(n.max_layers for n in nodes) < n_layers:
        return None
    counts = [1] * len(nodes)
    for _ in range(n_layers - len(nodes)):
        i = min((i for i, n in enumerate(nodes) if counts[i] < n.max_layers),
                key=lambda i: (nodes[i].step_ms(counts[i] + 1), nodes[i].decode_ms, i))
        counts[i] += 1
    return counts


def link_cost(link: Link | None, req: Request) -> float:
    """Time one link adds to a whole request (prompt once, then every new token)."""
    if link is None:
        return math.inf
    return link.ms(req.prompt_tokens * req.bytes_per_token) + req.new_tokens * link.ms(req.bytes_per_token)


def evaluate(chain: list[Node], layers: list[int], links: dict[tuple[int, int], Link],
             req: Request) -> Plan:
    """Predicted times for one exact chain."""
    ids = [n.id for n in chain]
    hops = [links.get(pair) for pair in zip([ORCH] + ids, ids + [ORCH])]
    if any(h is None for h in hops):
        raise NoPlan(f"chain {ids} uses a link that doesn't work")
    token = sum(n.step_ms(k) for k, n in zip(layers, chain)) + sum(h.ms(req.bytes_per_token) for h in hops)
    prompt = (sum(n.stage_ms + k * n.prefill_ms for k, n in zip(layers, chain))
              + sum(h.ms(req.prompt_tokens * req.bytes_per_token) for h in hops))
    max_tps = 1000.0 / max(n.step_ms(k) for k, n in zip(layers, chain))
    return Plan(ids, layers, token, prompt, max_tps, prompt + req.new_tokens * token,
                max_tps >= req.target_tps)


def plan_chain(nodes: list[Node], links: dict[tuple[int, int], Link], req: Request,
               min_nodes: int = 1) -> Plan:
    """The fastest chain. Raises NoPlan (with the reason) if none is possible."""
    notes = []
    usable = [n for n in nodes if n.max_layers >= 1]
    if len(usable) > MAX_EXACT:
        usable = sorted(usable, key=lambda n: n.decode_ms)[:MAX_EXACT]
        notes.append(f"Only the {MAX_EXACT} fastest nodes were considered.")
    usable.sort(key=lambda n: n.id)
    n = len(usable)
    if min_nodes > req.n_layers:
        raise NoPlan(f"{min_nodes} nodes is more than the model's {req.n_layers} layers")
    if n < min_nodes or n == 0:
        raise NoPlan(f"{max(1, min_nodes)} nodes needed, but only {n} can hold a layer")
    if sum(x.max_layers for x in usable) < req.n_layers:
        raise NoPlan(f"the nodes can hold {sum(x.max_layers for x in usable)} layers together, "
                     f"but the model has {req.n_layers}")

    # best[group][last] = (cheapest link cost: orchestrator -> all of group -> last, previous node)
    cost = [[link_cost(links.get((a.id, b.id)), req) if a is not b else math.inf for b in usable]
            for a in usable]
    first = [link_cost(links.get((ORCH, a.id)), req) for a in usable]
    back = [link_cost(links.get((a.id, ORCH)), req) for a in usable]
    best = [[(math.inf, -1)] * n for _ in range(1 << n)]
    for i in range(n):
        best[1 << i][i] = (first[i], -1)
    for group in range(1, 1 << n):
        for last in range(n):
            so_far = best[group][last][0]
            if so_far == math.inf:
                continue
            for nxt in range(n):
                if group >> nxt & 1:
                    continue
                c = so_far + cost[last][nxt]
                if c < best[group | 1 << nxt][nxt][0]:
                    best[group | 1 << nxt][nxt] = (c, last)

    winner = None  # (misses target, request time, number of nodes, group, last, layers by index)
    for group in range(1, 1 << n):
        members = [i for i in range(n) if group >> i & 1]
        if len(members) < min_nodes:
            continue
        counts = split_layers([usable[i] for i in members], req.n_layers)
        if counts is None:
            continue
        last = min(members, key=lambda i: best[group][i][0] + back[i])
        links_ms = best[group][last][0] + back[last]
        if links_ms == math.inf:
            continue
        compute = sum(usable[i].stage_ms + k * usable[i].prefill_ms + req.new_tokens * usable[i].step_ms(k)
                      for i, k in zip(members, counts))
        slowest = max(usable[i].step_ms(k) for i, k in zip(members, counts))
        key = (1000.0 / slowest < req.target_tps, compute + links_ms, len(members))
        if winner is None or key < winner[0]:
            winner = (key, group, last, dict(zip(members, counts)))
    if winner is None:
        raise NoPlan("no group of nodes can both hold the model and reach each other")

    _, group, last, by_index = winner
    order = []
    while last != -1:
        order.append(last)
        group, last = group & ~(1 << last), best[group][last][1]
    order.reverse()
    plan = evaluate([usable[i] for i in order], [by_index[i] for i in order], links, req)
    plan.notes = notes
    return plan


def tier(node: Node, nodes: list[Node]) -> int:
    """1-10 label for display: speed compared with the fastest node here (= 10)."""
    return max(1, round(10 * node.speed / max(n.speed for n in nodes)))


def best_spare(candidates: list[int], n_layers: int, prev_id: int, next_id: int,
               nodes: dict[int, Node], links: dict[tuple[int, int], Link], req: Request) -> int | None:
    """Best replacement for one stage: fits in memory, then lowest compute + link time.

    Nodes that were never measured come after measured ones, lowest ID first.
    """
    def cost(nid: int) -> tuple[float, int]:
        if nid not in nodes:
            return (math.inf, nid)
        x = nodes[nid]
        return (x.stage_ms + n_layers * x.prefill_ms + req.new_tokens * x.step_ms(n_layers)
                + link_cost(links.get((prev_id, nid)), req)
                + link_cost(links.get((nid, next_id)), req), nid)

    fits = [nid for nid in candidates if nid not in nodes or nodes[nid].max_layers >= n_layers]
    return min(fits, key=cost, default=None)
