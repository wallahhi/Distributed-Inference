"""Measure every live node and link, plan the fastest chain, and set it.

Run by typing `chain auto` in the orchestrator terminal, or directly:

    python orchestrator/measure.py --min-nodes 2 --target 20

The measurements are saved in measurements.json, so that recovery can pick the
best spare and a run can compare its real speed with the prediction.
"""

import argparse
import json
import socket
import sqlite3
import struct
import sys
import time
from pathlib import Path
from typing import Any

from controller import HEADER_FMT, HEADER_SIZE, MsgType, NodeError, OrchestratorClient, recv_exact
from db import get_connection
from instructions import layer_instructions
from models import ATTN, FFN, ModelSpec, UnsupportedModel
from planner import ORCH, Link, Node, NoPlan, Plan, Request, plan_chain, tier
from use_model import current_spec

MEASUREMENTS_PATH = Path(__file__).resolve().parent / "measurements.json"
RESERVED_MB = 512  # kept free on every node for Python and PyTorch themselves


def model_request(spec: ModelSpec, context: int, target_tps: float = 20.0) -> Request:
    size = spec.block_mb(context)
    return Request(
        n_layers=spec.n_layers,
        bytes_per_token=4 * spec.width,
        attn_mb=size[ATTN],
        ffn_mb=size[FFN],
        target_tps=target_tps,
    )


def allocated_memory_mb(node_ids: list[int]) -> dict[int, tuple[int, int]]:
    """(RAM, GPU memory) each node offered when it registered, from cluster.db."""
    marks = ",".join("?" * len(node_ids))
    with get_connection() as conn:
        rows = conn.execute(
            f"SELECT id, allocated_ram_mb, allocated_vram_mb FROM nodes WHERE id IN ({marks})", node_ids
        ).fetchall()
    return {int(r["id"]): (int(r["allocated_ram_mb"]), int(r["allocated_vram_mb"])) for r in rows}


def usable_mb(device: str, ram_mb: int, vram_mb: int) -> int:
    """Memory for the model. A CUDA GPU has its own memory; a Mac's GPU shares the RAM."""
    return max(0, (vram_mb if device == "cuda" else ram_mb) - RESERVED_MB)


def probe_from_here(ip: str, port: int) -> Link:
    """Measure orchestrator -> node, the same way node.cpp measures node -> node."""
    def round_trip(sock: socket.socket, n_bytes: int) -> float:
        start = time.perf_counter()
        sock.sendall(struct.pack(HEADER_FMT, int(MsgType.BANDWIDTH_PROBE), n_bytes) + b"x" * n_bytes)
        _, length = struct.unpack(HEADER_FMT, recv_exact(sock, HEADER_SIZE))
        recv_exact(sock, length)
        return (time.perf_counter() - start) * 1000

    with socket.create_connection((ip, port), timeout=3) as sock:
        sock.settimeout(20)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        round_trip(sock, 1)
        rtt = sorted(round_trip(sock, 1) for _ in range(20))[10]
        mbps = 0.0
        for n_bytes in (1 << 20, 8 << 20):
            ms = round_trip(sock, n_bytes)
            mbps = n_bytes * 8 / (max(ms - rtt, 0.01) * 1000)
            if ms > 1000:
                break
    return Link(rtt / 2, mbps)


def measure(client: OrchestratorClient, live: list[dict[str, Any]], req: Request, spec: ModelSpec
            ) -> tuple[list[Node], dict[tuple[int, int], Link]]:
    """One measurement at a time: two at once would slow each other down."""
    addr = {int(n["id"]): (str(n["ip"]), int(n["port"])) for n in live}
    memory = allocated_memory_mb(list(addr))
    nodes: list[Node] = []
    links: dict[tuple[int, int], Link] = {}

    print("[Measure] Speed of each node...", flush=True)
    question = json.dumps({"instructions": layer_instructions(spec, 0, 0),
                           "prompt_tokens": req.prompt_tokens}).encode("utf-8")
    for nid in addr:
        try:
            r = client.ask_node(nid, question, MsgType.BENCHMARK, timeout=60)
        except NodeError as exc:
            print(f"  left out: {exc}")
            continue
        nodes.append(Node(nid, r["attn_ms"], r["ffn_ms"], r["attn_prefill_ms"], r["ffn_prefill_ms"],
                          usable_mb(r["device"], *memory.get(nid, (0, 0))), r["stage_ms"]))

    print("[Measure] Links...", flush=True)
    ids = [n.id for n in nodes]
    for nid in ids:
        try:
            link = probe_from_here(*addr[nid])
        except OSError as exc:
            print(f"  orchestrator can't reach node {nid} at {addr[nid][0]}:{addr[nid][1]} ({exc})")
            continue
        links[ORCH, nid] = links[nid, ORCH] = link
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            # Latency is measured both ways, which also shows whether each side
            # can open the connection. Bandwidth is measured once per pair.
            mbps = 0.0
            for src, dst in ((a, b), (b, a)):
                mode = "latency" if mbps else "full"
                ask = f"{addr[dst][0]} {addr[dst][1]} {mode}".encode("utf-8")
                try:
                    r = client.ask_node(src, ask, MsgType.PROBE_LINK, timeout=60)
                except NodeError as exc:
                    print(f"  no link {src} -> {dst}: {exc}")
                    continue
                mbps = mbps or float(r["mbps"])
                links[src, dst] = Link(float(r["latency_ms"]), mbps)
    return nodes, links


def show(nodes: list[Node], links: dict[tuple[int, int], Link], req: Request) -> None:
    print("\n  node  tier  layers/s  attention ms   FFN ms  ms per step   memory  whole layers")
    for n in nodes:
        print(f"  {n.id:>4}  {tier(n, nodes):>4}  {n.speed:>8.0f}  {n.attn_ms:>12.2f}  {n.ffn_ms:>7.2f}  "
              f"{n.stage_ms:>11.2f}  {n.memory_mb:>4.0f} MB  {req.whole_layers(n):>12}")
    print(f"\n  The model needs {req.n_layers * req.target_tps:.0f} layers/s "
          f"({req.n_layers} layers x {req.target_tps:g} tokens/s)")
    print("\n  link            latency      bandwidth")
    for (a, b), link in sorted(links.items()):
        if b == ORCH:
            continue  # measured once, same as the other direction
        name = f"{'orch' if a == ORCH else a} -> {b}"
        print(f"  {name:<12} {link.latency_ms:>7.2f} ms  {link.mbps:>8.0f} Mbps")


def save(live: list[dict[str, Any]], nodes: list[Node], links: dict[tuple[int, int], Link], plan: Plan,
         model: str) -> None:
    addr = {int(n["id"]): f"{n['ip']}:{n['port']}" for n in live}
    MEASUREMENTS_PATH.write_text(json.dumps({
        "measured_at": time.time(),
        "model": model,
        "nodes": [{**vars(n), "address": addr[n.id]} for n in nodes],
        "links": [[a, b, link.latency_ms, link.mbps] for (a, b), link in links.items()],
        "plan": {"chain": plan.chain, "layers": plan.layers, "token_ms": plan.token_ms},
    }, indent=1), encoding="utf-8")


def load(live: dict[int, dict[str, Any]], model: str) -> tuple[dict[int, Node], dict[tuple[int, int], Link], dict[str, Any]]:
    """Saved measurements of this model for nodes still at the same address; empty if there are none."""
    try:
        data = json.loads(MEASUREMENTS_PATH.read_text(encoding="utf-8"))
        if data["model"] != model:
            return {}, {}, {}
        nodes = {}
        for n in data["nodes"]:
            now = live.get(int(n["id"]))
            if now is not None and n.pop("address") == f"{now['ip']}:{now['port']}":
                nodes[int(n["id"])] = Node(**n)
        links = {(a, b): Link(ms, mbps) for a, b, ms, mbps in data["links"]
                 if all(x == ORCH or x in nodes for x in (a, b))}
        return nodes, links, data["plan"]
    except FileNotFoundError:
        return {}, {}, {}
    except (ValueError, KeyError, TypeError) as exc:
        print(f"[Measure] Ignoring unreadable {MEASUREMENTS_PATH.name}: {exc}")
        return {}, {}, {}


def auto_chain(min_nodes: int = 1, target_tps: float = 20.0) -> Plan:
    spec, context = current_spec()
    req = model_request(spec, context, target_tps)
    print(f"[Measure] Model: {spec.name}, up to {context} tokens per conversation", flush=True)
    with OrchestratorClient() as client:
        live = sorted((n for n in client.cluster_status()["nodes"]
                       if n["alive"] and n["status"].get("worker_ok", True)), key=lambda n: n["id"])
        if not live:
            raise RuntimeError("no live nodes (a node that has just joined needs a second)")
        started = time.monotonic()
        nodes, links = measure(client, live, req, spec)
        if not nodes:
            raise RuntimeError("no node could be measured")
        show(nodes, links, req)
        plan = plan_chain(nodes, links, req, min_nodes)
        client.set_chain(" ".join(f"{i}:{k:g}" for i, k in zip(plan.chain, plan.layers)))
        save(live, nodes, links, plan, spec.name)

    spares = sorted({n.id for n in nodes} - set(plan.chain))
    print(f"\n  Chosen: {' -> '.join(f'{i} ({k:g} layers)' for i, k in zip(plan.chain, plan.layers))}"
          f"   spares: {spares or 'none'}")
    print(f"  Predicted: {plan.token_ms:.1f} ms per token, {plan.prompt_ms:.0f} ms for a "
          f"{req.prompt_tokens}-token prompt (measured in {time.monotonic() - started:.0f} s)")
    if not plan.meets_target:
        print(f"  Warning: no chain reaches {req.target_tps:g} tokens/s. The slowest node in this "
              f"one allows {plan.max_tps:.1f}.")
    for note in plan.notes:
        print(f"  Note: {note}")
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Measure the cluster and set the fastest chain.")
    parser.add_argument("--min-nodes", type=int, default=1, help="Use at least this many nodes")
    parser.add_argument("--target", type=float, default=20.0,
                        help="Tokens per second the slowest node must allow (default 20)")
    args = parser.parse_args()
    if args.min_nodes < 1 or args.target <= 0:
        parser.error("--min-nodes and --target must be positive")
    try:
        auto_chain(args.min_nodes, args.target)
    except ConnectionRefusedError:
        sys.exit("Error: no orchestrator on 127.0.0.1:8079. Start ./orchestrator first.")
    except (RuntimeError, NoPlan, UnsupportedModel, OSError, sqlite3.Error) as exc:
        sys.exit(f"Error: {exc}")
