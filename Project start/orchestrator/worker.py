"""Orchestrator-side GPT-2 preprocessing (embeddings) & output prediction worker."""

import argparse
from pathlib import Path
import struct
from typing import Any

import tiktoken
import torch
import torch.nn.functional as F

from controller import (
    MsgType,
    OrchestratorClient,
    build_dummy_state_dict,
    pack_activation_tensor,
    send_weights_for_node,
)
from db import get_connection, get_online_nodes
from instructions import GPT2_SMALL_CONFIG, build_node_instructions, partition_layers


DEFAULT_SD_PATH = Path(__file__).resolve().parent / "gpt2_124M_state_dict.pt"


def unpack_activation_tensor(payload: bytes) -> torch.Tensor:
    (ndim,) = struct.unpack("!B", payload[:1])
    offset = 1
    shape = struct.unpack(f"!{ndim}I", payload[offset : offset + 4 * ndim])
    offset += 4 * ndim
    raw_floats = bytearray(payload[offset:])
    return torch.frombuffer(raw_floats, dtype=torch.float32).reshape(shape)


_GPT2_ENC = tiktoken.get_encoding("gpt2")


def tokenize(text: str) -> list[int]:
    """Encode prompt text into GPT-2 BPE token IDs using tiktoken."""
    return _GPT2_ENC.encode(text)


def decode_token(token_id: int) -> str:
    """Decode a single GPT-2 token ID back into text."""
    return _GPT2_ENC.decode([token_id])


def load_or_build_state_dict(
    node_instructions: list[dict[str, Any]],
    sd_path: Path = DEFAULT_SD_PATH,
) -> dict[str, torch.Tensor]:
    if sd_path.exists():
        print(f"[OrchWorker] Loading real GPT-2 weights from {sd_path}")
        return torch.load(sd_path, map_location="cpu", weights_only=True)

    print("[OrchWorker] No extracted checkpoint found; using dummy GPT-2 weights for pipeline test.")
    cfg = GPT2_SMALL_CONFIG
    sd: dict[str, torch.Tensor] = {
        "transformer.wte.weight": torch.randn(cfg["vocab_size"], cfg["n_embd"], dtype=torch.float32) * 0.02,
        "transformer.wpe.weight": torch.randn(cfg["n_positions"], cfg["n_embd"], dtype=torch.float32) * 0.01,
        "transformer.ln_f.weight": torch.ones(cfg["n_embd"], dtype=torch.float32),
        "transformer.ln_f.bias": torch.zeros(cfg["n_embd"], dtype=torch.float32),
    }
    for inst in node_instructions:
        sd.update(build_dummy_state_dict(inst))
    return sd


@torch.no_grad()
def preprocess_embeddings(token_ids: list[int], state_dict: dict[str, torch.Tensor]) -> torch.Tensor:
    idx = torch.tensor([token_ids], dtype=torch.long)  # [1, T]
    pos = torch.arange(len(token_ids), dtype=torch.long).unsqueeze(0)
    wte = state_dict["transformer.wte.weight"]
    wpe = state_dict["transformer.wpe.weight"]
    return wte[idx] + wpe[pos]  # [1, T, n_embd]


@torch.no_grad()
def predict_next_token(hidden: torch.Tensor, state_dict: dict[str, torch.Tensor]) -> tuple[int, str]:
    ln_w = state_dict["transformer.ln_f.weight"]
    ln_b = state_dict["transformer.ln_f.bias"]
    wte = state_dict["transformer.wte.weight"]

    normed = F.layer_norm(hidden, (hidden.shape[-1],), weight=ln_w, bias=ln_b, eps=1e-5)
    last_hidden = normed[:, -1, :]  # [1, n_embd]
    logits = last_hidden @ wte.T    # [1, vocab_size]
    next_id = int(torch.argmax(logits, dim=-1).item())
    return next_id, decode_token(next_id)


def run_distributed_inference(
    prompt: str,
    n_layers: int = 2,
    max_new_tokens: int = 3,
) -> None:
    with get_connection() as conn:
        online = get_online_nodes(conn)

    if not online:
        raise RuntimeError("No online nodes found in cluster.db")

    # Sort deterministically by node id so chain order is unambiguous
    online.sort(key=lambda n: int(n["id"]))
    node_ids = [int(n["id"]) for n in online]
    node_ips = [str(n["ip_address"]) for n in online]
    node_ports = [int(n["listen_port"]) for n in online]
    print(f"[OrchWorker] Active chain from DB: {list(zip(node_ids, node_ips, node_ports))}")

    ranges = partition_layers(n_layers, len(node_ids))
    node_insts = [build_node_instructions(s, e) for s, e in ranges]
    state_dict = load_or_build_state_dict(node_insts)

    with OrchestratorClient() as client:
        assert client.sock is not None

        # 1. Link chain: Node[i] -> Node[i+1]; the last node is told "ORCH",
        #    meaning it returns TASK_COMPLETE over its existing orchestrator link.
        expected_acks = 0
        for i in range(len(node_ids)):
            if i + 1 < len(node_ids):
                join_payload = f"{node_ips[i + 1]} {node_ports[i + 1]}"
            else:
                join_payload = "ORCH"
            rtype, rmsg = client.send_bytes(node_ids[i], join_payload.encode("utf-8"), MsgType.JOIN_PEER)
            print(f"[Setup] Node {node_ids[i]} JOIN_PEER -> {join_payload} [{rtype.name}]: {rmsg}")
            if rtype != MsgType.ACK:
                raise RuntimeError(f"JOIN_PEER for node {node_ids[i]} rejected: {rmsg}")
            expected_acks += 1

        # 2. Send instructions & weights to each node
        for nid, inst in zip(node_ids, node_insts):
            rtype, rmsg = client.send_json(nid, inst, MsgType.ASSIGN_CHAIN)
            print(f"[Setup] Node {nid} ASSIGN_CHAIN [{rtype.name}]: {rmsg}")
            if rtype != MsgType.ACK:
                raise RuntimeError(f"ASSIGN_CHAIN for node {nid} rejected: {rmsg}")
            expected_acks += 1
            cnt = send_weights_for_node(client, nid, inst, state_dict)
            print(f"[Setup] Node {nid} loaded {cnt} weight tensors")
            expected_acks += cnt

        # Wait for every node to confirm JOIN_PEER, ASSIGN_CHAIN, and all LOAD_WEIGHTS
        client.wait_for_node_acks(expected_acks)
        print(f"[Setup] Confirmed {expected_acks} node ACKs across all nodes; starting generation.")

        # 3. Autoregressive token generation loop
        tokens = tokenize(prompt)
        generated_text = prompt

        for step in range(max_new_tokens):
            x = preprocess_embeddings(tokens, state_dict)
            rtype, rmsg = client.send_bytes(
                node_ids[0], pack_activation_tensor(x), MsgType.INFER_TASK
            )
            if rtype != MsgType.ACK:
                raise RuntimeError(f"Failed to dispatch INFER_TASK: {rmsg}")

            # Wait for final node to return TASK_COMPLETE through orchestrator.cpp
            # (raises NodeError if any node in the chain reports a failure)
            res_payload = client.wait_task_complete()

            hidden_out = unpack_activation_tensor(res_payload)
            next_id, next_tok = predict_next_token(hidden_out, state_dict)
            tokens.append(next_id)
            generated_text += next_tok
            print(f"[Token {step + 1}] id={next_id} text={next_tok!r}")

        print(f"\n=== Final Output ===\n{generated_text}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Orchestrator preprocessing & prediction worker.")
    parser.add_argument("--prompt", default="Hello AI", help="Input prompt text")
    parser.add_argument("--layers", type=int, default=2, help="Number of GPT-2 layers to run")
    parser.add_argument("--tokens", type=int, default=3, help="Number of tokens to generate")
    args = parser.parse_args()

    run_distributed_inference(
        prompt=args.prompt,
        n_layers=args.layers,
        max_new_tokens=args.tokens,
    )

