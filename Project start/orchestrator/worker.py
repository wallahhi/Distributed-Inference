"""Orchestrator-side driver: embeddings, next-token prediction, and fault recovery.

Normal path (no extra messages per token):
    Python -> node 1 -> node 2 -> ... -> last node -> orchestrator -> Python

While waiting for each step, the controller watches the cluster (heartbeat
status from orchestrator.cpp, node errors) and, when something fails:
    1. diagnoses which stage failed and how (dead, hung, broken link, ...),
    2. replaces the failed node with a spare and bumps the chain generation,
    3. rebuilds the replacement's KV cache by replaying the log of the nearest
       earlier node that has one (or, for stage 1, from Python's own tokens).
       A node with only FFN blocks has no cache, so this step is skipped for it,
    4. resends the step from stage 1. Every node cuts its cache back to the
       step's start, so the resend is always safe.
If that log is unusable, it falls back to a full re-prefill.
"""

import argparse
import statistics
import struct
import sys
import time
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from controller import (
    MsgType,
    NodeError,
    OrchestratorClient,
    node_id_of,
    pack_activation_tensor,
    send_weights_for_node,
    unpack_activation_tensor,
)
from instructions import (
    ATTN,
    BLOCKS_PER_LAYER,
    FFN,
    build_node_instructions,
    describe,
    even_split,
    ranges_from_counts,
)
from measure import model_request
from measure import load as load_measurements
from models import UnsupportedModel
from planner import ORCH, best_spare
from use_model import Model, load_current_model


class Ends:
    """The two ends of the model, which stay with the orchestrator: token IDs to
    hidden states, and hidden states to the next token ID."""

    def __init__(self, model: Model) -> None:
        spec, w = model.spec, model.weights
        self.embed = w[spec.embed].to(torch.float32)
        self.positions = w[spec.position_embed].to(torch.float32) if spec.position_embed else None
        self.output = self.embed if spec.output == spec.embed else w[spec.output].to(torch.float32)
        self.norm = spec.final_norm
        self.norm_weights = [w[x["name"]].to(torch.float32) for x in self.norm["weights"]]

    @torch.no_grad()
    def start(self, token_ids: list[int], first_position: int = 0) -> torch.Tensor:
        x = self.embed[torch.tensor([token_ids], dtype=torch.long)]  # [1, T, width]
        if self.positions is not None:
            x = x + self.positions[first_position : first_position + len(token_ids)]
        return x

    @torch.no_grad()
    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """Scores of every possible next token, from the last position. [1, vocab]"""
        x, eps = hidden[:, -1, :], self.norm["params"]["eps"]
        if self.norm["op"] == "rms_norm":
            x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * self.norm_weights[0]
        else:
            x = F.layer_norm(x, (x.shape[-1],), *self.norm_weights, eps=eps)
        return x @ self.output.T

    def next_token(self, hidden: torch.Tensor) -> int:
        return int(torch.argmax(self.logits(hidden), dim=-1).item())


@dataclass
class Failure:
    kind: str          # dead | hung | worker_down | link | node_error | state_mismatch | result_lost | stalled | deadline
    stage: int | None  # index in the chain (None = no single stage to blame)
    detail: str


class StepFailure(Exception):
    def __init__(self, failure: Failure) -> None:
        super().__init__(failure.detail)
        self.failure = failure


class Pipeline:
    """One conversation running on a chain of nodes, with fault recovery."""

    def __init__(
        self,
        client: OrchestratorClient,
        model: Model,
        insts: list[dict[str, Any]],
        chain: list[int],
        conv_id: int,
        hb_ms: int,
        hang_s: float,
        stall_s: float,
        step_deadline_s: float,
        max_recoveries: int,
    ) -> None:
        self.client = client
        self.model = model
        self.ends = Ends(model)
        self.insts = insts
        self.chain = chain
        self.conv_id = conv_id
        self.gen = 1
        self.hb_s = hb_ms / 1000.0
        self.hang_s = hang_s
        self.stall_s = stall_s
        self.step_deadline_s = step_deadline_s
        self.max_recoveries = max_recoveries
        self.banned: set[int] = set()
        self.link_failures: dict[int, int] = {}
        self.recoveries = 0
        self.tokens: list[int] = []
        # Stages replaced during recovery whose KV cache still has to be rebuilt.
        # Kept across attempts, because recovery itself can be interrupted.
        self.needs_rebuild: set[int] = set()
        self.token_ms: list[float] = []  # time of each decode step that had no failure

    # ---- setup ---------------------------------------------------------------
    def _nodes(self) -> dict[int, dict[str, Any]]:
        return {int(n["id"]): n for n in self.client.cluster_status()["nodes"]}

    def _check_reply(self, nid: int, what: str, rtype: MsgType, rmsg: str) -> None:
        """A command to a chain node was refused: that node is gone (a new failure)."""
        if rtype == MsgType.ACK:
            return
        if nid in self.chain:
            raise StepFailure(Failure("dead", self.chain.index(nid), f"{what} for node {nid} refused: {rmsg}"))
        raise RuntimeError(f"{what} for node {nid} rejected: {rmsg}")

    def _wait_acks(self, expected: dict[int, int]) -> None:
        """Wait for node ACKs; a chain node failing meanwhile becomes a new failure."""
        try:
            self.client.wait_acks_from(expected, ignore_error=self._is_leftover)
        except NodeError as exc:
            failure = self._failure_from_error(str(exc))
            if failure is None:
                raise
            raise StepFailure(failure) from exc

    def _assign(self, stage: int) -> int:
        """Send instructions + weights for `stage` to its node. Returns ACKs to expect."""
        nid, inst = self.chain[stage], self.insts[stage]
        rtype, rmsg = self.client.send_json(nid, inst, MsgType.ASSIGN_CHAIN)
        self._check_reply(nid, "ASSIGN_CHAIN", rtype, rmsg)
        count = self._send_weights(stage, nid, inst)
        print(f"[Setup] Node {nid}: {describe(inst)}, {count} weight messages")
        return 1 + count

    def _send_weights(self, stage: int, nid: int, inst: dict[str, Any]) -> int:
        try:
            return send_weights_for_node(self.client, nid, inst, self.model.weights, self.model.spec.layer_prefix)
        except NodeError as exc:
            raise StepFailure(Failure("dead", stage, str(exc))) from exc

    def _wire(self, nodes: dict[int, dict[str, Any]], expected: dict[int, int]) -> None:
        """Point every stage at the next one (the last at the orchestrator), with the current generation."""
        for s, nid in enumerate(self.chain):
            if nid not in nodes:
                raise StepFailure(Failure("dead", s, f"node {nid} is no longer connected"))
            if s + 1 < len(self.chain):
                if self.chain[s + 1] not in nodes:
                    raise StepFailure(Failure("dead", s + 1, f"node {self.chain[s + 1]} is no longer connected"))
                nxt = nodes[self.chain[s + 1]]
                payload = f"{nxt['ip']} {nxt['port']} {self.gen}"
            else:
                payload = f"ORCH {self.gen}"
            rtype, rmsg = self.client.send_bytes(nid, payload.encode("utf-8"), MsgType.JOIN_PEER)
            self._check_reply(nid, "JOIN_PEER", rtype, rmsg)
            expected[nid] = expected.get(nid, 0) + 1

    def _is_leftover(self, err: str) -> bool:
        """Errors caused by the failure being repaired (old links, replaced nodes)."""
        low = err.lower()
        return (node_id_of(err) not in self.chain or "no hop_ack" in low
                or "connection to next node lost" in low or "no next hop" in low)

    def setup(self) -> None:
        nodes = self._nodes()
        expected: dict[int, int] = {}
        for s in range(len(self.chain)):
            expected[self.chain[s]] = expected.get(self.chain[s], 0) + self._assign(s)
        self._wire(nodes, expected)
        self.client.wait_acks_from(expected)
        print(f"[Setup] Chain {self.chain} ready (generation {self.gen})")

    # ---- one step ------------------------------------------------------------
    def _take_completion(self, start: int) -> torch.Tensor | None:
        while self.client.completions:
            payload = self.client.completions.pop(0)
            conv, sp, gen, hidden = unpack_activation_tensor(payload)
            if conv == self.conv_id and gen == self.gen and sp == start:
                return hidden
            print(f"[Monitor] Dropped stale result (conv {conv}, pos {sp}, generation {gen})")
        return None

    def _failure_from_error(self, msg: str) -> Failure | None:
        nid = node_id_of(msg)
        if nid is None or nid not in self.chain:
            print(f"[Monitor] Ignoring event from a node outside the chain: {msg}")
            return None
        s = self.chain.index(nid)
        low = msg.lower()
        if "heartbeat lost" in low or "disconnected" in low:
            return Failure("dead", s, msg)
        link_symptoms = ("no hop_ack", "connection to next node lost", "no next hop",
                         "send to next node failed", "failed to connect to peer")
        if any(sym in low for sym in link_symptoms):
            # The sender is fine; delivery to the next stage failed. Whether the
            # link or the next node is at fault is decided during recovery.
            return Failure("link", min(s + 1, len(self.chain) - 1), msg)
        if "kv cache mismatch" in low:
            return Failure("state_mismatch", s, msg)
        return Failure("node_error", s, msg)

    def _diagnose(
        self, status: dict[str, Any], start: int, end: int, watch: dict[Any, Any], now: float
    ) -> Failure | None:
        nodes = {int(n["id"]): n for n in status["nodes"]}
        misses = status.get("hb_misses", 3)

        # 1. Liveness and worker health of every stage.
        for s, nid in enumerate(self.chain):
            n = nodes.get(nid)
            if n is None:
                return Failure("dead", s, f"node {nid} is no longer connected")
            if not n["alive"]:
                return Failure("dead", s, f"node {nid} missed {misses} heartbeats")
            if not n["status"].get("worker_ok", True):
                return Failure("worker_down", s, f"node {nid}'s PyTorch worker is not running")

        # 2. Locate the token: the first stage that hasn't finished this step.
        #    Counters only ever increase, so a slightly old reading is just
        #    behind, never contradictory.
        def processed(nid: int) -> int:
            conv = nodes[nid]["status"].get("convs", {}).get(str(self.conv_id), {})
            return int(conv.get("processed", 0))

        loc = next((s for s, nid in enumerate(self.chain) if processed(nid) < end), None)
        if loc is None:
            since = watch.setdefault("all_done", now)
            if now - since > max(2.0, 4 * self.hb_s):
                return Failure("result_lost", None, "every stage finished the step but the result never arrived")
            return None
        watch.pop("all_done", None)

        # 3. Is the stage holding the token making progress?
        nid = self.chain[loc]
        st = nodes[nid]["status"]
        busy = st.get("busy")
        if busy and int(busy.get("conv", -1)) == self.conv_id:
            watch.pop(("idle", nid), None)
            prog = int(st.get("progress", 0))
            prev = watch.get(("prog", nid))
            if prev is None or prev[0] != prog:
                watch[("prog", nid)] = (prog, now)
            elif now - prev[1] >= self.hang_s:
                return Failure("hung", loc, f"node {nid} is computing pos {busy.get('pos')} "
                                            f"but finished no layer for {now - prev[1]:.1f}s")
        else:
            since = watch.setdefault(("idle", nid), now)
            if now - since >= self.stall_s:
                return Failure("stalled", loc, f"the token has not reached node {nid} for {now - since:.1f}s")
        return None

    def run_step(self, start: int, new_tokens: list[int]) -> torch.Tensor:
        end = start + len(new_tokens)
        x = self.ends.start(new_tokens, start)
        packet = pack_activation_tensor(x, conv_id=self.conv_id, start_pos=start, generation=self.gen)
        rtype, rmsg = self.client.send_bytes(self.chain[0], packet, MsgType.INFER_TASK)
        if rtype != MsgType.ACK:
            raise StepFailure(Failure("dead", 0, f"could not dispatch to node {self.chain[0]}: {rmsg}"))

        t0 = time.monotonic()
        last_check = 0.0
        watch: dict[Any, Any] = {}
        while True:
            hidden = self._take_completion(start)
            if hidden is not None:
                return hidden
            while self.client.node_errors:
                failure = self._failure_from_error(self.client.node_errors.pop(0))
                if failure is not None:
                    raise StepFailure(failure)
            now = time.monotonic()
            if now - last_check >= self.hb_s:
                last_check = now
                failure = self._diagnose(self.client.cluster_status(), start, end, watch, now)
                if failure is not None:
                    raise StepFailure(failure)
            if now - t0 > self.step_deadline_s:
                # Safety net only: the checks above should always fire first.
                raise StepFailure(Failure("deadline", None, f"step took over {self.step_deadline_s:.0f}s"))
            self.client.poll(0.05)

    # ---- recovery ------------------------------------------------------------
    def _pick_spare(self, nodes: dict[int, dict[str, Any]], stage: int) -> int | None:
        """The spare that makes this stage fastest (measured by `chain auto`) and can hold it.
        Without measurements: the lowest ID."""
        free = [
            nid for nid, n in nodes.items()
            if nid not in self.chain and nid not in self.banned
            and n["alive"] and n["status"].get("worker_ok", True)
        ]
        measured, links, _ = load_measurements(nodes, self.model.spec.name)
        kinds = [b["kind"] for b in self.insts[stage]["blocks"]]
        ends = [ORCH, *self.chain, ORCH]
        return best_spare(free, kinds.count(ATTN), kinds.count(FFN), ends[stage], ends[stage + 2],
                          measured, links, model_request(self.model.spec, self.model.context))

    def recover(self, f: Failure, committed: int) -> int:
        """Repair the chain; return how many tokens every stage now holds in its cache."""
        self.recoveries += 1
        if self.recoveries > self.max_recoveries:
            raise RuntimeError(f"Giving up after {self.max_recoveries} recoveries (last: {f.detail})")
        where = f"stage {f.stage + 1} (node {self.chain[f.stage]})" if f.stage is not None else "the chain"
        print(f"\n[Recovery] {f.kind.upper()} at {where}: {f.detail}")

        if f.kind == "result_lost":
            print("[Recovery] Resending the step (nodes cut their caches back, so this is safe)")
            return committed
        if f.kind == "state_mismatch":
            print("[Recovery] A node's cache disagrees with the conversation: full re-prefill")
            return 0

        nodes = self._nodes()
        bad: set[int] = set()
        if f.kind == "link":
            self.link_failures[f.stage] = self.link_failures.get(f.stage, 0) + 1
            if self.link_failures[f.stage] >= 2:
                bad.add(f.stage)
            else:
                print("[Recovery] First delivery failure on this link: reconnecting without replacing")
        elif f.stage is not None:
            bad.add(f.stage)
        # Anything else in the chain that is down right now gets replaced too.
        for s, nid in enumerate(self.chain):
            n = nodes.get(nid)
            if n is None or not n["alive"] or not n["status"].get("worker_ok", True):
                bad.add(s)

        for s in sorted(bad):
            old = self.chain[s]
            self.banned.add(old)
            if not self.insts[s]["stateless"]:
                self.needs_rebuild.add(s)
            spare = self._pick_spare(nodes, s)
            if spare is None:
                raise RuntimeError(f"No spare node with enough memory to replace stage {s + 1} (node {old}). "
                                   "Start another node and run again.")
            self.chain[s] = spare
            print(f"[Recovery] Stage {s + 1} ({describe(self.insts[s])}): "
                  f"node {old} -> node {spare}")

        # New generation: anything still in flight from the old chain is now stale.
        self.gen += 1
        self.client.node_errors[:] = [e for e in self.client.node_errors if not self._is_leftover(e)]
        expected: dict[int, int] = {}
        for s in sorted(bad):
            nid = self.chain[s]
            expected[nid] = expected.get(nid, 0) + self._assign(s)
        self._wire(self._nodes(), expected)
        self._wait_acks(expected)
        print(f"[Recovery] Chain is now {self.chain} (generation {self.gen})")

        rebuild = sorted(self.needs_rebuild)
        if committed == 0 or not rebuild:
            self.needs_rebuild.clear()
            return committed
        # Each cache is rebuilt from the nearest earlier stage that keeps a log;
        # FFN-only stages in between just compute the replay and pass it on.
        source = {s: max((p for p in range(s) if not self.insts[p]["stateless"]), default=None) for s in rebuild}
        if any(p in self.needs_rebuild for p in source.values()):
            self.needs_rebuild.clear()
            print("[Recovery] The node that kept the log was replaced too: full re-prefill")
            return 0

        # Rebuild each replacement's KV cache for the tokens every stage already holds.
        expected = {}
        for s in rebuild:
            if s == 0:
                x = self.ends.start(self.tokens[:committed])
                pkt = pack_activation_tensor(x, conv_id=self.conv_id, start_pos=0, generation=self.gen)
                self.client.send_bytes(self.chain[0], pkt, MsgType.REPLAY_TASK)
                expected[self.chain[0]] = expected.get(self.chain[0], 0) + 1
                print(f"[Recovery] Python replays {committed} tokens to node {self.chain[0]}")
            else:
                prev = self.chain[source[s]]
                self.client.send_bytes(prev, struct.pack("!QI", self.conv_id, committed), MsgType.REPLAY_FROM_LOG)
                expected[prev] = expected.get(prev, 0) + 1
                print(f"[Recovery] Node {prev} replays its log ({committed} tokens) to node {self.chain[s]}")
        try:
            self.client.wait_acks_from(expected, ignore_error=self._is_leftover)
        except NodeError as exc:
            print(f"[Recovery] Replay failed ({exc}): full re-prefill")
            self.needs_rebuild.clear()
            return 0
        self.needs_rebuild.clear()
        return committed

    # ---- generation ----------------------------------------------------------
    def generate(self, prompt: str, max_new_tokens: int, on_step=None) -> str:
        self.tokens = self.model.tokenizer.encode(prompt)
        n_prompt = len(self.tokens)
        committed = 0  # tokens every stage holds in its KV cache
        while len(self.tokens) - n_prompt < max_new_tokens:
            start = committed
            new_tokens = self.tokens[committed:]
            try:
                t0 = time.monotonic()
                hidden = self.run_step(start, new_tokens)
                if len(new_tokens) == 1:
                    self.token_ms.append((time.monotonic() - t0) * 1000)
            except StepFailure as exc:
                failure = exc.failure
                while True:
                    try:
                        committed = self.recover(failure, committed)
                        break
                    except StepFailure as again:
                        # Another node failed while we were repairing: start over
                        # with the new picture (recovery must survive failures too).
                        print(f"[Recovery] Interrupted: {again.failure.detail}")
                        failure = again.failure
                continue
            committed = start + len(new_tokens)
            if on_step is not None:
                on_step(hidden)
            next_id = self.ends.next_token(hidden)
            self.tokens.append(next_id)
            next_tok = self.model.tokenizer.decode([next_id])
            print(f"[Token {len(self.tokens) - n_prompt}] id={next_id} text={next_tok!r} "
                  f"(chain {self.chain}, generation {self.gen})")
            if next_id in self.model.stop_ids:
                print("[Done] The model ended its text")
                break
        # Decoded together: one character can be spread over several tokens.
        return prompt + self.model.tokenizer.decode(self.tokens[n_prompt:])

    def cleanup(self) -> None:
        # Replaced nodes that are still connected (hung, paused, slow) also hold
        # this conversation's cache and log: tell them too, without waiting.
        connected = set(self._nodes())
        for nid in sorted(self.banned & connected):
            self.client.send_bytes(nid, struct.pack("!Q", self.conv_id), MsgType.CLEAR_CACHE)
            print(f"[Cleanup] Asked replaced node {nid} to drop conv_id={self.conv_id} (not waiting)")
        expected: dict[int, int] = {}
        for nid in self.chain:
            rtype, _ = self.client.send_bytes(nid, struct.pack("!Q", self.conv_id), MsgType.CLEAR_CACHE)
            if rtype == MsgType.ACK:
                expected[nid] = expected.get(nid, 0) + 1
        try:
            self.client.wait_acks_from(expected, timeout=30, ignore_error=self._is_leftover)
            print(f"[Cleanup] Cleared KV cache for conv_id={self.conv_id} on {len(expected)} nodes.")
        except (NodeError, TimeoutError) as exc:
            print(f"[Cleanup] Could not confirm cache cleanup: {exc}")


def read_chain(status: dict[str, Any]) -> tuple[list[int], list[int]]:
    """The chain set in the orchestrator terminal, plus the live nodes left over as spares."""
    alive = {
        int(n["id"]) for n in status["nodes"]
        if n["alive"] and n["status"].get("worker_ok", True)
    }
    chain = [int(nid) for nid in status.get("chain", [])]
    if not chain:
        raise RuntimeError(
            f"No chain set (live nodes: {sorted(alive) or 'none'}). "
            "In the orchestrator terminal type: chain auto   (or choose it yourself: chain 1 2 3)"
        )
    down = [nid for nid in chain if nid not in alive]
    if down:
        raise RuntimeError(
            f"Chain {chain} includes nodes that are not live: {down} (live nodes: "
            f"{sorted(alive) or 'none'}). Set a new chain in the orchestrator terminal."
        )
    return chain, sorted(alive - set(chain))


def run_distributed_inference(
    prompt: str,
    n_layers: int | None = None,
    max_new_tokens: int = 3,
    conv_id: int | None = None,
    hang_ms: int = 3000,
    stall_s: float = 10.0,
    step_deadline_s: float = 120.0,
    max_recoveries: int = 5,
    on_step=None,
) -> dict[str, Any]:
    model = load_current_model()
    spec = model.spec
    n_layers = n_layers or spec.n_layers
    if not 1 <= n_layers <= spec.n_layers:
        raise ValueError(f"{spec.name} has {spec.n_layers} layers, not {n_layers}")
    n_prompt = len(model.tokenizer.encode(prompt))
    if n_prompt == 0:
        raise ValueError("The prompt is empty")
    if n_prompt + max_new_tokens > model.context:
        raise ValueError(f"The prompt ({n_prompt} tokens) + {max_new_tokens} new tokens exceeds the context of "
                         f"{model.context} tokens" + (" (see use_model.py --context)"
                                                      if model.context < spec.max_positions else ""))
    print(f"[OrchWorker] Model {spec.name} ({spec.n_layers} layers)")

    with OrchestratorClient() as client:
        status = client.cluster_status()
        chain, spares = read_chain(status)
        initial_chain = list(chain)
        print(f"[OrchWorker] Chain {chain}, spares {spares or 'none (a failure cannot be recovered)'}")

        layers = [float(k) for k in status.get("chain_layers", [])]  # e.g. 5.5; empty = even split
        if layers and sum(layers) != n_layers:
            raise RuntimeError(f"The chain splits {sum(layers):g} layers but this run uses {n_layers}. "
                               f"Type 'chain {' '.join(map(str, chain))}' for an even split.")
        counts = [round(k * BLOCKS_PER_LAYER) for k in layers] or even_split(n_layers, len(chain))
        ranges = ranges_from_counts(counts)
        insts = [build_node_instructions(spec, s, e) for s, e in ranges]

        if conv_id is None:
            conv_id = client.allocate_conv_id()
        print(f"[OrchWorker] Orchestrator assigned conv_id={conv_id}")

        pipe = Pipeline(
            client, model, insts, chain, conv_id,
            hb_ms=int(status.get("hb_ms", 500)),
            hang_s=hang_ms / 1000.0,
            stall_s=stall_s,
            step_deadline_s=step_deadline_s,
            max_recoveries=max_recoveries,
        )
        pipe.setup()
        text = pipe.generate(prompt, max_new_tokens, on_step=on_step)
        pipe.cleanup()
        print(f"\n=== Final Output ===\n{text}")
        if pipe.token_ms:
            real = statistics.median(pipe.token_ms)
            print(f"\nSpeed: {real:.1f} ms per token ({1000 / real:.1f} tokens/s)", end="")
            plan = load_measurements({int(n["id"]): n for n in status["nodes"]}, spec.name)[2]
            if plan and plan["chain"] == initial_chain == pipe.chain and plan["layers"] == layers:
                print(f", predicted {plan['token_ms']:.1f} ms", end="")
            print()
        if pipe.recoveries:
            print(f"(recovered from {pipe.recoveries} failure(s); final chain {pipe.chain})")
        if pipe.chain != initial_chain:
            print("The orchestrator still has the old chain. To keep the repaired one, type there:\n"
                  "  chain " + " ".join(f"{nid}:{k / BLOCKS_PER_LAYER:g}" for nid, k in zip(pipe.chain, counts)))
        return {"text": text, "tokens": pipe.tokens, "recoveries": pipe.recoveries,
                "chain": pipe.chain, "token_ms": pipe.token_ms}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Orchestrator preprocessing, prediction and fault recovery.")
    parser.add_argument("--prompt", default="Hello AI", help="Input prompt text")
    parser.add_argument("--layers", type=int, default=None,
                        help="Number of layers to run (default: all; fewer gives nonsense text)")
    parser.add_argument("--tokens", type=int, default=20, help="Number of tokens to generate")
    parser.add_argument("--hang-ms", type=int, default=3000,
                        help="A busy node with no finished layer for this long counts as hung")
    parser.add_argument("--conv-id", type=int, default=None, help="Optional conversation ID (auto-assigned if omitted)")
    args = parser.parse_args()

    try:
        run_distributed_inference(
            prompt=args.prompt,
            n_layers=args.layers,
            max_new_tokens=args.tokens,
            conv_id=args.conv_id,
            hang_ms=args.hang_ms,
        )
    except ConnectionRefusedError:
        sys.exit("Error: no orchestrator on 127.0.0.1:8079. Start ./orchestrator first.")
    except (RuntimeError, ValueError, UnsupportedModel, OSError) as exc:
        sys.exit(f"Error: {exc}")
