"""Execution blueprint for a standard GPT-2 Small (124M) Transformer layer."""

import json
import math
from typing import Any

GPT2_SMALL_CONFIG: dict[str, Any] = {
    "model_name": "gpt2-small",
    "vocab_size": 50257,
    "n_positions": 1024,
    "n_embd": 768,
    "n_layer": 12,
    "n_head": 12,
    "head_dim": 64,
    "mlp_dim": 3072,
    "ln_eps": 1e-5,
    "gelu_approx": "tanh",
}


def single_layer_ops(cfg: dict[str, Any] = GPT2_SMALL_CONFIG) -> list[dict[str, Any]]:
    """Return the ordered sequence of operations for 1 GPT-2 Transformer layer.

    Input tensor `x` has shape [batch, seq_len, n_embd].
    Weight names follow standard GPT-2 `transformer.h.{layer_idx}.*` naming
    (Conv1D layout: [in_features, out_features] for linear weights).
    """
    c = cfg["n_embd"]
    mlp_c = cfg["mlp_dim"]

    return [
        {
            "step": 1,
            "op": "save_residual",
            "inputs": ["x"],
            "output": "res1",
            "weights": [],
            "params": {},
        },
        {
            "step": 2,
            "op": "layer_norm",
            "inputs": ["x"],
            "output": "h1",
            "weights": [
                {"name": "ln_1.weight", "shape": [c]},
                {"name": "ln_1.bias", "shape": [c]},
            ],
            "params": {"eps": cfg["ln_eps"]},
        },
        {
            "step": 3,
            "op": "linear",
            "inputs": ["h1"],
            "output": "qkv",
            "weights": [
                {"name": "attn.c_attn.weight", "shape": [c, 3 * c]},
                {"name": "attn.c_attn.bias", "shape": [3 * c]},
            ],
            "params": {"in_features": c, "out_features": 3 * c},
        },
        {
            "step": 4,
            "op": "causal_self_attention",
            "inputs": ["qkv"],
            "output": "attn_ctx",
            "weights": [],
            "params": {
                "n_head": cfg["n_head"],
                "head_dim": cfg["head_dim"],
                "causal_mask": True,
                "scale": 1.0 / (cfg["head_dim"] ** 0.5),
            },
        },
        {
            "step": 5,
            "op": "linear",
            "inputs": ["attn_ctx"],
            "output": "attn_out",
            "weights": [
                {"name": "attn.c_proj.weight", "shape": [c, c]},
                {"name": "attn.c_proj.bias", "shape": [c]},
            ],
            "params": {"in_features": c, "out_features": c},
        },
        {
            "step": 6,
            "op": "add",
            "inputs": ["res1", "attn_out"],
            "output": "x1",
            "weights": [],
            "params": {},
        },
        {
            "step": 7,
            "op": "save_residual",
            "inputs": ["x1"],
            "output": "res2",
            "weights": [],
            "params": {},
        },
        {
            "step": 8,
            "op": "layer_norm",
            "inputs": ["x1"],
            "output": "h2",
            "weights": [
                {"name": "ln_2.weight", "shape": [c]},
                {"name": "ln_2.bias", "shape": [c]},
            ],
            "params": {"eps": cfg["ln_eps"]},
        },
        {
            "step": 9,
            "op": "linear",
            "inputs": ["h2"],
            "output": "mlp_fc",
            "weights": [
                {"name": "mlp.c_fc.weight", "shape": [c, mlp_c]},
                {"name": "mlp.c_fc.bias", "shape": [mlp_c]},
            ],
            "params": {"in_features": c, "out_features": mlp_c},
        },
        {
            "step": 10,
            "op": "gelu",
            "inputs": ["mlp_fc"],
            "output": "mlp_act",
            "weights": [],
            "params": {"approx": cfg["gelu_approx"]},
        },
        {
            "step": 11,
            "op": "linear",
            "inputs": ["mlp_act"],
            "output": "mlp_out",
            "weights": [
                {"name": "mlp.c_proj.weight", "shape": [mlp_c, c]},
                {"name": "mlp.c_proj.bias", "shape": [c]},
            ],
            "params": {"in_features": mlp_c, "out_features": c},
        },
        {
            "step": 12,
            "op": "add",
            "inputs": ["res2", "mlp_out"],
            "output": "out",
            "weights": [],
            "params": {},
        },
    ]


def partition_layers(n_layers: int, num_nodes: int) -> list[tuple[int, int]]:
    """Split `n_layers` evenly across `num_nodes` as inclusive (start, end) ranges."""
    if num_nodes <= 0 or num_nodes > n_layers:
        raise ValueError(f"num_nodes must be in [1, {n_layers}], got {num_nodes}")

    base, rem = divmod(n_layers, num_nodes)
    ranges: list[tuple[int, int]] = []
    cur = 0
    for i in range(num_nodes):
        count = base + (1 if i < rem else 0)
        ranges.append((cur, cur + count - 1))
        cur += count
    return ranges


def ranges_from_counts(counts: list[int]) -> list[tuple[int, int]]:
    """Layers per node -> inclusive (start, end) ranges, e.g. [6, 4, 2] -> (0,5) (6,9) (10,11)."""
    ranges: list[tuple[int, int]] = []
    cur = 0
    for count in counts:
        ranges.append((cur, cur + count - 1))
        cur += count
    return ranges


def layer_bytes(cfg: dict[str, Any] = GPT2_SMALL_CONFIG) -> int:
    """Memory one layer needs: float32 weights + a full-length KV cache for one conversation."""
    weights = sum(math.prod(w["shape"]) for step in single_layer_ops(cfg) for w in step["weights"])
    kv = 2 * cfg["n_embd"] * cfg["n_positions"]
    return 4 * (weights + kv)


def build_node_instructions(
    layer_start: int,
    layer_end: int,
    cfg: dict[str, Any] = GPT2_SMALL_CONFIG,
) -> dict[str, Any]:
    """Build the instruction payload sent by the Orchestrator to one node."""
    return {
        "model_name": cfg["model_name"],
        "layer_start": layer_start,
        "layer_end": layer_end,
        "n_embd": cfg["n_embd"],
        "n_head": cfg["n_head"],
        "head_dim": cfg["head_dim"],
        "operations": single_layer_ops(cfg),
    }


if __name__ == "__main__":
    print("3-node partition for GPT-2 Small (12 layers):")
    print(" ", partition_layers(GPT2_SMALL_CONFIG["n_layer"], 3)) # change for number of nodes(3)
    print("\nSingle Transformer layer instruction sequence:")
    sample = build_node_instructions(0, 3)
    for step in sample["operations"]:
        w_names = [w["name"] for w in step["weights"]]
        print(
            f"  Step {step['step']:2d}: {step['op']:22s} "
            f"{step['inputs']} -> {step['output']}  weights={w_names}"
        )
    print("\nJSON payload size for node instructions:", len(json.dumps(sample)), "bytes")

