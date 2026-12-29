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
  6. Only if no chain of whole layers exists: allow cuts between a layer's
     attention and its FFN, and use as few of them as possible.

Work is counted in blocks (see instructions.py): 2 per layer, attention then FFN.
"""

import math
from dataclasses import dataclass, field

ORCH = 0          # stands for the orchestrator in link keys (node IDs start at 1)
MAX_EXACT = 12    # 2^12 groups; above this only the fastest nodes are considered
MAX_SPLIT = 8     # same, when layers have to be cut (a larger search)


@dataclass(frozen=True)
class Node:
    id: int
    attn_ms: float           # one new token through one attention block
    ffn_ms: float            # one new token through one FFN block
    attn_prefill_ms: float   # a prompt of Request.prompt_tokens through one attention block
    ffn_prefill_ms: float    # the same through one FFN block
    memory_mb: float         # what this node offers for weights and KV cache
    stage_ms: float = 0.0    # fixed cost per step of using this node at all

    @property
    def decode_ms(self) -> float:
        """One new token through one whole layer."""
        return self.attn_ms + self.ffn_ms

    @property
    def speed(self) -> float:
        """Layers per second, one token at a time."""
        return 1000.0 / self.decode_ms

    def step_ms(self, attn: int, ffn: int) -> float:
        """One new token through this node, if it runs that many blocks of each kind."""
        return self.stage_ms + attn * self.attn_ms + ffn * self.ffn_ms

    def prompt_ms(self, attn: int, ffn: int) -> float:
        return self.stage_ms + attn * self.attn_prefill_ms + ffn * self.ffn_prefill_ms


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
    attn_mb: float                # memory of one attention block: weights + full KV cache
    ffn_mb: float                 # memory of one FFN block: weights only
    prompt_tokens: int = 128
    new_tokens: int = 64
    target_tps: float = 20.0      # throughput the slowest node must allow

    def whole_layers(self, node: Node) -> int:
        """Whole layers that fit in a node's memory."""
        return max(0, int(node.memory_mb // (self.attn_mb + self.ffn_mb)))

    def fits(self, node: Node, attn: int, ffn: int) -> bool:
        return attn * self.attn_mb + ffn * self.ffn_mb <= node.memory_mb


@dataclass
class Plan:
    chain: list[int]
    layers: list[float]           # 5.5 = five layers and one more block
    token_ms: float               # one new token, through the whole chain and back
    prompt_ms: float              # the whole prompt, through the chain and back
    max_tps: float                # limit set by the slowest node, with many conversations
    request_ms: float             # what was minimised
    meets_target: bool
    notes: list[str] = field(default_factory=list)


class NoPlan(Exception):
    pass


def split_layers(nodes: list[Node], req: Request) -> list[int] | None:
    """Whole layers per node, in proportion to speed. None if the group can't hold them.

    Every node gets one layer; each further layer goes to the node that would
    finish it first (on a tie, to the faster one). That keeps the slowest node
    as fast as possible.
    """
    room = [req.whole_layers(n) for n in nodes]
    if len(nodes) > req.n_layers or min(room) < 1 or sum(room) < req.n_layers:
        return None
    counts = [1] * len(nodes)
    for _ in range(req.n_layers - len(nodes)):
        i = min((i for i in range(len(nodes)) if counts[i] < room[i]),
                key=lambda i: (nodes[i].step_ms(counts[i] + 1, counts[i] + 1), nodes[i].decode_ms, i))
        counts[i] += 1
    return counts


def link_cost(link: Link | None, req: Request) -> float:
    """Time one link adds to a whole request (prompt once, then every new token)."""
    if link is None:
        return math.inf
    return link.ms(req.prompt_tokens * req.bytes_per_token) + req.new_tokens * link.ms(req.bytes_per_token)


def request_ms(node: Node, attn: int, ffn: int, req: Request) -> float:
    """Compute time of one node for a whole request."""
    return node.prompt_ms(attn, ffn) + req.new_tokens * node.step_ms(attn, ffn)


def evaluate(chain: list[Node], blocks: list[int], links: dict[tuple[int, int], Link],
             req: Request) -> Plan:
    """Predicted times for one exact chain, given the number of blocks per node."""
    ids = [n.id for n in chain]
    hops = [links.get(pair) for pair in zip([ORCH] + ids, ids + [ORCH])]
    if any(h is None for h in hops):
        raise NoPlan(f"chain {ids} uses a link that doesn't work")
    parts, pos = [], 0
    for count in blocks:
        ffn = (pos + count) // 2 - pos // 2     # FFNs are the odd blocks
        parts.append((count - ffn, ffn))
        pos += count
    steps = [n.step_ms(*part) for n, part in zip(chain, parts)]
    token = sum(steps) + sum(h.ms(req.bytes_per_token) for h in hops)
    prompt = (sum(n.prompt_ms(*part) for n, part in zip(chain, parts))
              + sum(h.ms(req.prompt_tokens * req.bytes_per_token) for h in hops))
    max_tps = 1000.0 / max(steps)
    return Plan(ids, [k / 2 for k in blocks], token, prompt, max_tps, prompt + req.new_tokens * token,
                max_tps >= req.target_tps)


def plan_chain(nodes: list[Node], links: dict[tuple[int, int], Link], req: Request,
               min_nodes: int = 1) -> Plan:
    """The fastest chain. Raises NoPlan (with the reason) if none is possible."""
    try:
        return plan_whole_layers(nodes, links, req, min_nodes)
    except NoPlan as whole:
        try:
            plan = plan_with_cuts(nodes, links, req, min_nodes)
        except NoPlan as cut:
            raise NoPlan(f"{whole}; cutting layers between attention and FFN doesn't help: {cut}") from None
        plan.notes.append(f"Whole layers are not possible ({whole}), so a layer is cut "
                          "between its attention and its FFN.")
        return plan


def plan_whole_layers(nodes: list[Node], links: dict[tuple[int, int], Link], req: Request,
                      min_nodes: int) -> Plan:
    notes = []
    usable = [n for n in nodes if req.whole_layers(n) >= 1]
    if len(usable) > MAX_EXACT:
        usable = sorted(usable, key=lambda n: n.decode_ms)[:MAX_EXACT]
        notes.append(f"Only the {MAX_EXACT} fastest nodes were considered.")
    usable.sort(key=lambda n: n.id)
    n = len(usable)
    if min_nodes > req.n_layers:
        raise NoPlan(f"{min_nodes} nodes is more than the model's {req.n_layers} layers")
    if n < min_nodes or n == 0:
        raise NoPlan(f"{max(1, min_nodes)} nodes needed, but only {n} can hold a whole layer")
    if sum(map(req.whole_layers, usable)) < req.n_layers:
        raise NoPlan(f"the nodes can hold {sum(map(req.whole_layers, usable))} whole layers together, "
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

    winner = None  # ((misses target, request time, number of nodes), group, last, layers by index)
    for group in range(1, 1 << n):
        members = [i for i in range(n) if group >> i & 1]
        if len(members) < min_nodes:
            continue
        counts = split_layers([usable[i] for i in members], req)
        if counts is None:
            continue
        last = min(members, key=lambda i: best[group][i][0] + back[i])
        links_ms = best[group][last][0] + back[last]
        if links_ms == math.inf:
            continue
        compute = sum(request_ms(usable[i], k, k, req) for i, k in zip(members, counts))
        slowest = max(usable[i].step_ms(k, k) for i, k in zip(members, counts))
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
    plan = evaluate([usable[i] for i in order], [2 * by_index[i] for i in order], links, req)
    plan.notes = notes
    return plan


def plan_with_cuts(nodes: list[Node], links: dict[tuple[int, int], Link], req: Request,
                   min_nodes: int) -> Plan:
    """Like plan_whole_layers, but a node may start or stop in the middle of a layer.

    How much fits now depends on whether a node starts with an attention or an
    FFN, so order and split are searched together: best[group][last, pos] is the
    best way for `group`, ending at `last`, to run blocks 0..pos-1. "Best" means
    fewest cut layers first, then the lowest time.
    """
    notes = []
    usable = [n for n in nodes if req.fits(n, 1, 0) or req.fits(n, 0, 1)]
    if len(usable) > MAX_SPLIT:
        usable = sorted(usable, key=lambda n: -n.memory_mb)[:MAX_SPLIT]
        notes.append(f"Only the {MAX_SPLIT} nodes with the most memory were considered.")
    n, end = len(usable), 2 * req.n_layers
    if n < min_nodes or n == 0:
        raise NoPlan(f"{max(1, min_nodes)} nodes needed, but only {n} can hold a block")
    size = [req.ffn_mb if b % 2 else req.attn_mb for b in range(end)]
    needed = [sum(size[pos:]) for pos in range(end + 1)]
    if sum(x.memory_mb for x in usable) < needed[0]:
        raise NoPlan(f"the model needs {needed[0]:.0f} MB and the nodes offer "
                     f"{sum(x.memory_mb for x in usable):.0f} MB")
    ids = [x.id for x in usable]
    cost = {(a, b): link_cost(links.get((x, y)), req) for a, x in enumerate(ids) for b, y in enumerate(ids) if a != b}
    first = [link_cost(links.get((ORCH, x)), req) for x in ids]
    back = [link_cost(links.get((x, ORCH)), req) for x in ids]
    everyone = (1 << n) - 1

    for slowest_ms in (1000.0 / req.target_tps, math.inf):  # reach the target if at all possible
        best: list[dict] = [{} for _ in range(1 << n)]
        best[0][-1, 0] = ((0, 0.0), None)
        winner = None
        for group in range(1 << n):
            rest = [i for i in range(n) if (everyone ^ group) >> i & 1]
            rest_mb = sum(usable[i].memory_mb for i in rest)
            for (last, pos), ((cuts, ms), _) in best[group].items():
                if pos == end:
                    done = (cuts, ms + back[last], bin(group).count("1"))
                    if done[2] >= min_nodes and done[1] < math.inf and (winner is None or done < winner[0]):
                        winner = (done, group, last)
                    continue
                if needed[pos] > rest_mb:
                    continue  # the other nodes can't hold what is left
                for nxt in rest:
                    hop = first[nxt] if last == -1 else cost[last, nxt]
                    if hop == math.inf:
                        continue
                    node, count = usable[nxt], [0, 0]
                    for stop in range(pos + 1, end + 1):
                        count[(stop - 1) % 2] += 1
                        if not req.fits(node, *count) or node.step_ms(*count) > slowest_ms:
                            break
                        value = (cuts + (stop % 2), ms + hop + request_ms(node, *count, req))
                        old = best[group | 1 << nxt].get((nxt, stop))
                        if old is None or value < old[0]:
                            best[group | 1 << nxt][nxt, stop] = (value, (last, pos))
        if winner is not None:
            break
    else:
        raise NoPlan("no order of nodes can hold the blocks and reach each other")

    _, group, last = winner
    pos, order, counts = end, [], []
    while last != -1:
        before = best[group][last, pos][1]
        order.append(last)
        counts.append(pos - before[1])
        group, (last, pos) = group & ~(1 << last), before
    plan = evaluate([usable[i] for i in reversed(order)], counts[::-1], links, req)
    plan.notes = notes
    return plan


def tier(node: Node, nodes: list[Node]) -> int:
    """1-10 label for display: speed compared with the fastest node here (= 10)."""
    return max(1, round(10 * node.speed / max(n.speed for n in nodes)))


def best_spare(candidates: list[int], attn: int, ffn: int, prev_id: int, next_id: int,
               nodes: dict[int, Node], links: dict[tuple[int, int], Link], req: Request) -> int | None:
    """Best replacement for a stage with that many blocks: fits in memory, then
    lowest compute + link time.

    Nodes that were never measured come after measured ones, lowest ID first.
    """
    def cost(nid: int) -> tuple[float, int]:
        if nid not in nodes:
            return (math.inf, nid)
        return (request_ms(nodes[nid], attn, ffn, req)
                + link_cost(links.get((prev_id, nid)), req)
                + link_cost(links.get((nid, next_id)), req), nid)

    fits = [nid for nid in candidates if nid not in nodes or req.fits(nodes[nid], attn, ffn)]
    return min(fits, key=cost, default=None)
