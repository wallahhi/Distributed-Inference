"""The operations a node can run. orchestrator/models.py combines them into models."""

import math
from typing import Any, Callable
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


def op_layer_norm(
    inputs: list[torch.Tensor], weights: list[torch.Tensor], params: dict[str, Any]
) -> torch.Tensor:
    x = inputs[0]
    gamma, beta = weights[0], weights[1]
    eps = float(params.get("eps", 1e-5))
    return F.layer_norm(x, (x.shape[-1],), weight=gamma, bias=beta, eps=eps)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight


def op_rms_norm(
    inputs: list[torch.Tensor], weights: list[torch.Tensor], params: dict[str, Any]
) -> torch.Tensor:
    return rms_norm(inputs[0], weights[0], float(params["eps"]))


def op_linear(
    inputs: list[torch.Tensor], weights: list[torch.Tensor], params: dict[str, Any]
) -> torch.Tensor:
    """x [B, T, in] times a weight, plus an optional bias. GPT-2 stores its weights
    as [in, out]; most other models as [out, in] (layout "out_in")."""
    if params.get("layout") == "out_in":
        return F.linear(inputs[0], weights[0], weights[1] if len(weights) > 1 else None)
    out = inputs[0] @ weights[0]
    return out + weights[1] if len(weights) > 1 else out


def rotate(x: torch.Tensor, inv_freq: list[float], first_position: int) -> torch.Tensor:
    """Rotary position embedding on [B, heads, T, head_dim]: turn each pair
    (i, i + head_dim / 2) by an angle that grows with the token's position."""
    pos = torch.arange(first_position, first_position + x.shape[2], device=x.device, dtype=torch.float32)
    angle = torch.outer(pos, torch.tensor(inv_freq, device=x.device, dtype=torch.float32))
    angle = torch.cat([angle, angle], dim=-1)
    a, b = x.chunk(2, dim=-1)
    return x * angle.cos() + torch.cat([-b, a], dim=-1) * angle.sin()


def op_causal_self_attention(
    inputs: list[torch.Tensor],
    weights: list[torch.Tensor],
    params: dict[str, Any],
    kv_cache: dict[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Inputs: one tensor holding q, k and v together (GPT-2), or the three of them.

    Optional, depending on the model:
      n_kv_head  fewer key/value heads than query heads, each shared by a group
      inv_freq   rotary positions
      weights    [q_norm, k_norm]: an RMSNorm on every head's queries and keys
    """
    n_head, head_dim = int(params["n_head"]), int(params["head_dim"])
    n_kv_head = int(params.get("n_kv_head", n_head))
    q, k, v = inputs if len(inputs) == 3 else inputs[0].chunk(3, dim=-1)
    bsz, t_new, _ = q.shape

    # [B, T_new, heads * head_dim] -> [B, heads, T_new, head_dim]
    q = q.reshape(bsz, t_new, n_head, head_dim).transpose(1, 2)
    k = k.reshape(bsz, t_new, n_kv_head, head_dim).transpose(1, 2)
    v = v.reshape(bsz, t_new, n_kv_head, head_dim).transpose(1, 2)
    if weights:
        q = rms_norm(q, weights[0], float(params["eps"]))
        k = rms_norm(k, weights[1], float(params["eps"]))
    if "inv_freq" in params:
        past = int(kv_cache["k"].shape[2]) if kv_cache and "k" in kv_cache else 0
        q, k = rotate(q, params["inv_freq"], past), rotate(k, params["inv_freq"], past)

    # Append new K, V rows to this conversation+layer's cache before attention
    if kv_cache is not None:
        if "k" in kv_cache and "v" in kv_cache:
            k = torch.cat([kv_cache["k"], k], dim=2)
            v = torch.cat([kv_cache["v"], v], dim=2)
        kv_cache["k"] = k
        kv_cache["v"] = v
    if n_kv_head != n_head:  # the cache stays small; only this step sees the copies
        k = k.repeat_interleave(n_head // n_kv_head, dim=1)
        v = v.repeat_interleave(n_head // n_kv_head, dim=1)

    t_total = k.shape[2]

    # Attention scores: [B, n_head, T_new, T_total]
    att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(head_dim))

    if t_new > 1:  # no token may look at a later one
        q_pos = torch.arange(t_total - t_new, t_total, device=q.device).unsqueeze(1)
        k_pos = torch.arange(0, t_total, device=q.device).unsqueeze(0)
        att = att.masked_fill(k_pos > q_pos, float("-inf"))

    out = F.softmax(att, dim=-1) @ v  # [B, n_head, T_new, head_dim]

    # Merge heads back to [B, T_new, heads * head_dim]
    return out.transpose(1, 2).reshape(bsz, t_new, n_head * head_dim)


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


def op_silu(
    inputs: list[torch.Tensor], weights: list[torch.Tensor], params: dict[str, Any]
) -> torch.Tensor:
    return F.silu(inputs[0])


def op_mul(
    inputs: list[torch.Tensor], weights: list[torch.Tensor], params: dict[str, Any]
) -> torch.Tensor:
    return inputs[0] * inputs[1]


OPS_REGISTRY = {
    "layer_norm": op_layer_norm,
    "rms_norm": op_rms_norm,
    "silu": op_silu,
    "mul": op_mul,
    "linear": op_linear,
    "causal_self_attention": op_causal_self_attention,
    "gelu": op_gelu,
    "add": op_add,
}


@torch.no_grad()
def run_block(
    x: torch.Tensor,
    layer_weights: dict[str, torch.Tensor],
    operations: list[dict[str, Any]],
    kv_cache: dict[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Run one block (attention or FFN): input "x" in, result "out" back."""
    env: dict[str, torch.Tensor] = {"x": x}

    for step in operations:
        op_name = step["op"]
        fn = OPS_REGISTRY.get(op_name)
        if fn is None:
            raise ValueError(f"Unsupported op: {op_name}")

        in_tensors = [env[name] for name in step["inputs"]]
        w_tensors = [layer_weights[w["name"]] for w in step["weights"]]
        if op_name == "causal_self_attention":
            env[step["output"]] = op_causal_self_attention(
                in_tensors, w_tensors, step.get("params", {}), kv_cache=kv_cache
            )
        else:
            env[step["output"]] = fn(in_tensors, w_tensors, step.get("params", {}))

    return env["out"]


def attention_layers(instructions: dict[str, Any]) -> list[int]:
    """Layers whose attention, and so whose KV cache, lives on this node. May be empty."""
    return [int(b["layer"]) for b in instructions["blocks"] if b["kind"] == "attn"]


@torch.no_grad()
def run_assigned_blocks(
    x: torch.Tensor,
    weights: dict[int, dict[str, torch.Tensor]],
    instructions: dict[str, Any],
    conv_kv_cache: dict[int, dict[str, torch.Tensor]] | None = None,
    on_block_done: Callable[[], None] | None = None,
) -> torch.Tensor:
    """Run this node's blocks in order. `weights` is {layer: {name: tensor}}.

    `on_block_done()` is called after each block, so the node can report
    progress (a stuck block means a hung worker).
    """
    for block in instructions["blocks"]:
        layer, kind = int(block["layer"]), block["kind"]
        cache = None
        if kind == "attn" and conv_kv_cache is not None:
            cache = conv_kv_cache.setdefault(layer, {})
        x = run_block(x, weights[layer], instructions["operations"][kind], cache)
        if on_block_done is not None:
            on_block_done()
    return x
