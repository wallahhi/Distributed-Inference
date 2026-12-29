"""Layers cut between attention and FFN must give exactly the same answers.

    python tests/test_blocks.py    # after compiling, see README.md

Part 1 (one process): every possible cut of a small model, with KV caches.
Part 2 (real cluster): nodes that hold only an FFN or only an attention, killing
nodes around them during a run, and an outdated node. Ports as in test_end_to_end.py.
"""

import contextlib
import io
import json
import socket
import struct
import time

import test_end_to_end as e2e
import torch
from controller import HEADER_FMT, HEADER_SIZE, MsgType, recv_exact
from instructions import block_weights, build_node_instructions, describe, even_split, ranges_from_counts
from operations import run_assigned_blocks
from test_end_to_end import Proc, driver

LAYERS = e2e.LAYERS
BLOCKS = 2 * LAYERS


def test_descriptions() -> None:
    assert even_split(12, 3) == [8, 8, 8] and even_split(12, 5) == [6, 6, 4, 4, 4], "whole layers if possible"
    assert even_split(2, 3) == [2, 1, 1], "more nodes than layers: cut layers"
    names = [describe(build_node_instructions(e2e.GPT2, a, b)) for a, b in ranges_from_counts([11, 1, 11, 1])]
    assert names == ["layers 0-4 + attention of layer 5", "FFN of layer 5",
                     "layers 6-10 + attention of layer 11", "FFN of layer 11"], names
    print("PASS: splitting and naming blocks")


def test_every_cut(sd: dict[str, torch.Tensor]) -> None:
    ends = driver.Ends(e2e.model_of(sd))

    def run(cuts: list[int]) -> list[torch.Tensor]:
        nodes = []
        for first, last in ranges_from_counts(cuts):
            inst = build_node_instructions(e2e.GPT2, first, last)
            weights: dict[int, dict[str, torch.Tensor]] = {}
            for layer, w in block_weights(inst):
                weights.setdefault(layer, {})[w["name"]] = sd[f"transformer.h.{layer}.{w['name']}"]
            nodes.append((inst, weights, {}))
        outputs, start = [], 0
        for tokens in ([5, 9, 200, 31], [7], [1234]):  # a prompt, then two single tokens
            x = ends.start(tokens, start)
            for inst, weights, cache in nodes:
                x = run_assigned_blocks(x, weights, inst, cache)
            outputs.append(x)
            start += len(tokens)
        return outputs

    whole = run([BLOCKS])
    splits = [[k, BLOCKS - k] for k in range(1, BLOCKS)] + [[1] * BLOCKS]
    for cuts in splits:
        assert all(torch.equal(a, b) for a, b in zip(whole, run(cuts))), cuts
    print(f"PASS: {len(splits)} different cuts, all bit-for-bit equal to the uncut model")


def refused_reason(profile: dict) -> str:
    """Register like a node would, and return the orchestrator's DISCONNECT text."""
    payload = json.dumps(profile).encode()
    with socket.create_connection(("127.0.0.1", 8080), timeout=10) as sock:
        sock.sendall(struct.pack(HEADER_FMT, int(MsgType.HARDWARE_INFO), len(payload)) + payload)
        kind, length = struct.unpack(HEADER_FMT, recv_exact(sock, HEADER_SIZE))
        assert kind == MsgType.DISCONNECT, kind
        return recv_exact(sock, length).decode()


def test_cluster(sd: dict[str, torch.Tensor]) -> None:
    driver.load_current_model = lambda: e2e.model_of(sd)
    reference = e2e.single_process_tokens(sd)
    procs: list[Proc] = []
    try:
        orch = Proc(["./orchestrator"])
        procs.append(orch)
        orch.wait_for("Orchestrator listening")

        assert "older version" in refused_reason({"node_name": "old", "listen_port": 8190})
        assert "newer version" in refused_reason({"node_name": "new", "listen_port": 8190, "protocol": 999})
        print("PASS: nodes with another version are refused")

        nodes: dict[int, Proc] = {}

        def start(i: int) -> int:
            procs.append(Proc(["./node", "--name", f"e2e-node{i}", "--port", str(8180 + i)]))
            nid = int(orch.wait_for(r"node_id=(\d+)").group(1))
            nodes[nid] = procs[-1]
            return nid

        a, b, c, d = (start(i) for i in range(1, 5))
        time.sleep(1.5)
        for bad in (f"chain {a}:2.3 {b}:3.7", f"chain {a}:0 {b}:6", f"chain {a}:2.5x"):
            orch.type(bad)
            orch.wait_for("Usage: chain")

        # Layers 0-1 + attention 2 | FFN 2 only | attention 3 only | FFN 3, layers 4-5
        orch.type(f"chain {a}:2.5 {b}:0.5 {c}:0.5 {d}:2.5")
        orch.wait_for(r"2\.5 layers.*0\.5 layers.*0\.5 layers.*2\.5 layers")
        result = driver.run_distributed_inference(e2e.PROMPT, n_layers=LAYERS, max_new_tokens=e2e.TOKENS)
        assert result["tokens"] == reference and result["recoveries"] == 0
        print("PASS: FFN-only and attention-only nodes, tokens match")

        def run_and_kill(*victims: int) -> tuple[dict, str]:
            """Kill nodes after the second token; also return what the driver printed."""
            steps = 0

            def kill(_hidden: torch.Tensor) -> None:
                nonlocal steps
                steps += 1
                if steps == 2:
                    for v in victims:
                        nodes[v].p.kill()
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                result = driver.run_distributed_inference(
                    e2e.PROMPT, n_layers=LAYERS, max_new_tokens=e2e.TOKENS, on_step=kill)
            assert result["tokens"] == reference, printed.getvalue()
            return result, printed.getvalue()

        orch.type(f"chain {a}:2.5 {b}:0.5 {c}:3")
        orch.wait_for("Chain: ")
        result, text = run_and_kill(b)
        assert result["chain"] == [a, d, c], result
        assert "replays" not in text and "re-prefill" not in text, text
        print("PASS: killed the FFN-only node: nothing replayed, tokens match")

        b = start(2)
        time.sleep(1.5)
        orch.type(f"chain {a}:2.5 {d}:0.5 {c}:3")
        orch.wait_for("Chain: ")
        result, text = run_and_kill(c)              # its cache is rebuilt from a, through d
        assert result["chain"] == [a, d, b], result
        assert f"Node {a} replays its log" in text and "re-prefill" not in text, text
        nodes[d].wait_for(r"\[Compute\].*\(replay\)", timeout=5)
        print("PASS: killed an attention node behind an FFN-only node: replay passed through, tokens match")

        c, e = start(3), start(5)
        time.sleep(1.5)
        orch.type(f"chain {a}:2.5 {d}:0.5 {b}:3")
        orch.wait_for("Chain: ")
        result, text = run_and_kill(d, b)
        assert set(result["chain"]) == {a, c, e}, result
        assert "re-prefill" not in text, text
        print("PASS: killed both at once: still no full re-prefill, tokens match")
    finally:
        e2e.stop_all(procs)


if __name__ == "__main__":
    weights = e2e.random_state_dict()
    test_descriptions()
    test_every_cut(weights)
    test_cluster(weights)
    print("\nAll checks passed.")
