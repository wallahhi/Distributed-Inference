"""End-to-end test: real orchestrator, real nodes on localhost, random GPT-2 weights.

    python tests/test_end_to_end.py    # after compiling, see README.md

Checks that:
  0. two nodes can't share a name,
  1. a run refuses to start until a chain is set,
  2. bad `chain` / `connect` commands change nothing,
  3. the chain runs in exactly the order typed, not in node-ID order,
  4. the tokens match the same model run in one process,
  5. killing a node mid-run brings in the spare and the tokens still match,
  6. the next run refuses the chain that contains the dead node.

It uses ports 8079, 8080, 8181-8185 and 9181-9185, so stop any running
cluster first. No downloaded weights are needed. Node IDs are read from the
orchestrator, so your existing cluster.db is fine (test nodes are added to it).
"""

import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NETWORK = ROOT / "network"
# Tests choose their own model, whatever use_model.py was last given.
os.environ["DINF_MODEL_CHOICE"] = str(Path(tempfile.mkdtemp()) / "current_model.json")
sys.path[:0] = [str(ROOT / "orchestrator"), str(ROOT / "node")]

import torch  # noqa: E402

import worker as driver  # noqa: E402  (orchestrator/worker.py)
from controller import random_weights  # noqa: E402
from instructions import block_weights, layer_instructions  # noqa: E402
from models import GPT2_SMALL_CONFIG, describe_model  # noqa: E402
from operations import run_assigned_blocks  # noqa: E402
from use_model import Gpt2Tokenizer, Model  # noqa: E402

GPT2 = describe_model(GPT2_SMALL_CONFIG, "gpt2")
LAYERS = 6
TOKENS = 6
PROMPT = "Hello AI"


class Proc:
    """A child process whose output we can wait on and whose stdin we can type into."""

    def __init__(self, args: list[str], **extra_env: str) -> None:
        env = {**os.environ, "DINF_PYTHON": sys.executable, "DINF_DEBUG_LAYER_DELAY_MS": "100", **extra_env}
        self.p = subprocess.Popen(args, cwd=NETWORK, env=env, text=True, bufsize=1,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.lines: queue.Queue[str] = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for line in self.p.stdout:
            self.lines.put(line.rstrip())

    def type(self, text: str) -> None:
        self.p.stdin.write(text + "\n")
        self.p.stdin.flush()

    def wait_for(self, pattern: str, timeout: float = 90.0) -> re.Match:
        deadline = time.monotonic() + timeout
        seen = []
        while time.monotonic() < deadline:
            try:
                line = self.lines.get(timeout=0.2)
            except queue.Empty:
                if self.p.poll() is not None:
                    break
                continue
            seen.append(line)
            if m := re.search(pattern, line):
                return m
        raise AssertionError(f"never saw {pattern!r}; last output:\n" + "\n".join(seen[-15:]))


def stop_all(procs: list[Proc]) -> None:
    for proc in reversed(procs):
        if proc.p.poll() is None:
            try:
                proc.type("quit")
                proc.p.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                proc.p.kill()


def random_state_dict() -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    c = GPT2_SMALL_CONFIG
    sd = random_weights(layer_instructions(GPT2, 0, LAYERS - 1), GPT2.layer_prefix)
    # Larger weights than the real initialisation, so that tokens vary.
    sd = {k: v * 4 for k, v in sd.items()}
    for i in range(LAYERS):
        for ln in ("ln_1", "ln_2"):
            sd[f"transformer.h.{i}.{ln}.weight"] = torch.ones(c["n_embd"])
            sd[f"transformer.h.{i}.{ln}.bias"] = torch.zeros(c["n_embd"])
    sd["transformer.wte.weight"] = torch.randn(c["vocab_size"], c["n_embd"]) * 0.08
    sd["transformer.wpe.weight"] = torch.randn(c["n_positions"], c["n_embd"]) * 0.08
    sd["transformer.ln_f.weight"] = torch.ones(c["n_embd"])
    sd["transformer.ln_f.bias"] = torch.zeros(c["n_embd"])
    return sd


def model_of(sd: dict[str, torch.Tensor]) -> Model:
    """What the driver would load, but with these GPT-2 weights."""
    return Model(GPT2, GPT2.max_positions, sd, Gpt2Tokenizer())


def single_process_tokens(sd: dict[str, torch.Tensor]) -> list[int]:
    """Same model in one process, without a KV cache (recomputes every token)."""
    inst = layer_instructions(GPT2, 0, LAYERS - 1)
    weights: dict[int, dict[str, torch.Tensor]] = {}
    for layer, w in block_weights(inst):
        weights.setdefault(layer, {})[w["name"]] = sd[f"transformer.h.{layer}.{w['name']}"]
    ends = driver.Ends(model_of(sd))
    tokens = Gpt2Tokenizer().encode(PROMPT)
    for _ in range(TOKENS):
        hidden = run_assigned_blocks(ends.start(tokens), weights, inst)
        tokens.append(ends.next_token(hidden))
    return tokens


def expect_error(text: str) -> None:
    try:
        driver.run_distributed_inference(PROMPT, n_layers=LAYERS, max_new_tokens=TOKENS)
    except RuntimeError as exc:
        assert text in str(exc), f"wrong error: {exc}"
        return
    raise AssertionError(f"the run should have failed with {text!r}")


def main() -> None:
    sd = random_state_dict()
    driver.load_current_model = lambda: model_of(sd)
    reference = single_process_tokens(sd)
    assert len(set(reference[-TOKENS:])) > 1, "test model is degenerate"

    procs: list[Proc] = []
    try:
        orch = Proc(["./orchestrator"])
        procs.append(orch)
        orch.wait_for("Orchestrator listening")
        nodes: dict[int, Proc] = {}
        for i in range(1, 5):
            node = Proc(["./node", "--name", f"e2e-node{i}", "--port", str(8180 + i)])
            procs.append(node)
            nodes[int(orch.wait_for(r"node_id=(\d+)").group(1))] = node
        a, b, c, spare = nodes
        time.sleep(1.5)  # let every node answer a first heartbeat

        twin = Proc(["./node", "--name", "e2e-node1", "--port", "8185"])
        procs.append(twin)
        twin.wait_for("already connected; choose another --name")
        twin.p.wait(timeout=20)
        print("PASS: a second node with the same name is refused")

        expect_error("No chain set")
        print("PASS: no run without a chain")

        orch.type(f"chain {a} 999999")
        orch.wait_for("not changed: node 999999 is not connected")
        orch.type(f"chain {a} {b} {a}")
        orch.wait_for("appears twice")
        orch.type(f"chain {a} x")
        orch.wait_for("Usage: chain")
        orch.type("chain")
        orch.wait_for(r"Chain: \(empty\)")
        orch.type(f"connect {a} {b}")
        orch.wait_for(f"Chain: {a} -> {b}$")
        orch.type(f"connect {c} {a}")
        orch.wait_for(f"Chain: {c} -> {a} -> {b}$")
        orch.type(f"connect {a} {spare}")
        orch.wait_for("does not extend")
        print("PASS: bad commands rejected, connect builds the chain")

        result = driver.run_distributed_inference(PROMPT, n_layers=LAYERS, max_new_tokens=TOKENS)
        assert result["chain"] == [c, a, b], result["chain"]
        assert result["tokens"] == reference
        print("PASS: ran in the typed order, tokens match one process")

        orch.type(f"chain {b} {c} {a}")
        orch.wait_for(f"Chain: {b} -> {c} -> {a}$")
        steps = 0

        def kill_middle_node(_hidden: torch.Tensor) -> None:
            nonlocal steps
            steps += 1
            if steps == 2:
                nodes[c].p.kill()

        result = driver.run_distributed_inference(
            PROMPT, n_layers=LAYERS, max_new_tokens=TOKENS, on_step=kill_middle_node)
        assert result["recoveries"] >= 1 and result["chain"] == [b, spare, a], result
        assert result["tokens"] == reference
        print("PASS: killed the middle node, spare took over, tokens match")

        expect_error("not live")
        print("PASS: a chain with a dead node is refused")
    finally:
        stop_all(procs)
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
