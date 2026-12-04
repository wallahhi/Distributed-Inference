"""Node-side GPT-2 operation implementations in PyTorch matching orchestrator/instructions.py."""

import math
from typing import Any
import torch
import torch.nn.functional as F


def get_device(preferred: str = "auto") -> torch.device:
    """Select the best available compute device (CUDA -> Apple MPS -> CPU)."""
    if preferred == "cuda" or (preferred == "auto" and torch.cuda.is_available()):
        return torch.device("cuda")
    if preferred == "mps" or (
        preferred == "auto" and torch.backends.mps.is_available()
    ):
        return torch.device("mps")
    return torch.device("cpu")


def op_save_residual(
    inputs: list[torch.Tensor], weights: list[torch.Tensor], params: dict[str, Any]
) -> torch.Tensor:
    return inputs[0]


def op_layer_norm(
    inputs: list[torch.Tensor], weights: list[torch.Tensor], params: dict[str, Any]
) -> torch.Tensor:
    x = inputs[0]
    gamma, beta = weights[0], weights[1]
    eps = float(params.get("eps", 1e-5))
    return F.layer_norm(x, (x.shape[-1],), weight=gamma, bias=beta, eps=eps)


def op_linear(
    inputs: list[torch.Tensor], weights: list[torch.Tensor], params: dict[str, Any]
) -> torch.Tensor:
    """GPT-2 Conv1D linear projection: x [B, T, in] @ W [in, out] + b [out]."""
    x = inputs[0]
    w, b = weights[0], weights[1]
    return x @ w + b


def op_causal_self_attention(
    inputs: list[torch.Tensor], weights: list[torch.Tensor], params: dict[str, Any]
) -> torch.Tensor:
    qkv = inputs[0]  # [B, T, 3 * C]
    bsz, seq_len, three_c = qkv.shape
    n_head = int(params["n_head"])
    head_dim = int(params["head_dim"])
    scale = float(params.get("scale", 1.0 / math.sqrt(head_dim)))
    causal_mask = bool(params.get("causal_mask", True))

    c = three_c // 3
    q, k, v = qkv.split(c, dim=-1)

    # Reshape [B, T, C] -> [B, n_head, T, head_dim]
    q = q.view(bsz, seq_len, n_head, head_dim).transpose(1, 2)
    k = k.view(bsz, seq_len, n_head, head_dim).transpose(1, 2)
    v = v.view(bsz, seq_len, n_head, head_dim).transpose(1, 2)

    # Attention scores: [B, n_head, T, T]
    att = (q @ k.transpose(-2, -1)) * scale

    if causal_mask and seq_len > 1:
        mask = torch.triu(
            torch.ones(seq_len, seq_len, dtype=torch.bool, device=qkv.device),
            diagonal=1,
        )
        att = att.masked_fill(mask, float("-inf"))

    att = F.softmax(att, dim=-1)
    out = att @ v  # [B, n_head, T, head_dim]

    # Merge heads back to [B, T, C]
    return out.transpose(1, 2).contiguous().view(bsz, seq_len, c)


def op_gelu(
    inputs: list[torch.Tensor], weights: list[torch.Tensor], params: dict[str, Any]
) -> torch.Tensor:
    """GPT-2 tanh-approximated GELU activation."""
    approx = str(params.get("approx", "tanh"))
    return F.gelu(inputs[0], approximate=approx)


def op_add(
    inputs: list[torch.Tensor], weights: list[torch.Tensor], params: dict[str, Any]
) -> torch.Tensor:
    return inputs[0] + inputs[1]


OPS_REGISTRY = {
    "save_residual": op_save_residual,
    "layer_norm": op_layer_norm,
    "linear": op_linear,
    "causal_self_attention": op_causal_self_attention,
    "gelu": op_gelu,
    "add": op_add,
}


@torch.no_grad()
def run_layer(
    x: torch.Tensor,
    layer_weights: dict[str, torch.Tensor],
    operations: list[dict[str, Any]],
) -> torch.Tensor:
    """Execute one Transformer layer according to the Orchestrator's instruction list."""
    env: dict[str, torch.Tensor] = {"x": x}

    for step in operations:
        op_name = step["op"]
        fn = OPS_REGISTRY.get(op_name)
        if fn is None:
            raise ValueError(f"Unsupported op: {op_name}")

        in_tensors = [env[name] for name in step["inputs"]]
        w_tensors = [layer_weights[w["name"]] for w in step["weights"]]
        env[step["output"]] = fn(in_tensors, w_tensors, step.get("params", {}))

    return env["out"]


@torch.no_grad()
def run_assigned_layers(
    x: torch.Tensor,
    all_layer_weights: dict[int, dict[str, torch.Tensor]],
    instructions: dict[str, Any],
) -> torch.Tensor:
    """Run all Transformer layers assigned to this node in order."""
    layer_start = int(instructions["layer_start"])
    layer_end = int(instructions["layer_end"])
    operations = instructions["operations"]

    cur = x
    for layer_idx in range(layer_start, layer_end + 1):
        cur = run_layer(cur, all_layer_weights[layer_idx], operations)
    return cur


if __name__ == "__main__":
    import importlib.util
    from pathlib import Path

    inst_path = Path(__file__).resolve().parent.parent / "orchestrator" / "instructions.py"
    spec = importlib.util.spec_from_file_location("instructions", inst_path)
    assert spec is not None and spec.loader is not None
    instructions_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(instructions_mod)

    device = get_device()
    inst = instructions_mod.build_node_instructions(0, 1)

    dummy_weights: dict[int, dict[str, torch.Tensor]] = {}
    for layer_idx in range(inst["layer_start"], inst["layer_end"] + 1):
        lw: dict[str, torch.Tensor] = {}
        for step in inst["operations"]:
            for w in step["weights"]:
                lw[w["name"]] = (
                    torch.randn(w["shape"], dtype=torch.float32, device=device) * 0.02
                )
        dummy_weights[layer_idx] = lw

    x_in = torch.randn(1, 4, inst["n_embd"], dtype=torch.float32, device=device)
    x_out = run_assigned_layers(x_in, dummy_weights, inst)
    print("Device      :", device)
    print("Input shape :", tuple(x_in.shape))
    print("Output shape:", tuple(x_out.shape))
    print("Finite check:", bool(torch.isfinite(x_out).all().item()))
