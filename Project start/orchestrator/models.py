"""Model families: where a model may be cut, and what runs between the cuts.

One hand-written description per family; everything that differs between two
models of a family (sizes, number of layers, ...) is read from its config.json.

A layer is cut into two blocks, right after each residual add:

    x -> [ norm, attention, + x ] -> h -> [ norm, FFN, + h ] -> next layer
             block "attn"                    block "ffn"

Only one tensor (the hidden state) crosses these breakpoints, so every block can
run on a different computer. Attention blocks own a KV cache; FFN blocks keep no
state at all. Blocks are numbered through the model: 2 * layer = attn,
2 * layer + 1 = ffn.

To add a family: write a function that turns its config into a ModelSpec, and
add it to FAMILIES. tests/test_models.py compares it with Hugging Face's code.
"""

import math
from dataclasses import dataclass, field
from typing import Any, Iterable

import torch

ATTN, FFN = "attn", "ffn"
BLOCKS_PER_LAYER = 2

Op = dict[str, Any]


class UnsupportedModel(Exception):
    """This model can't be run correctly. The message says why."""


@dataclass
class ModelSpec:
    name: str
    family: str
    n_layers: int
    width: int                    # size of one token's hidden state
    max_positions: int            # longest context the model supports
    kv_per_token: int             # numbers one attention block caches per token
    ops: dict[str, list[Op]]      # operations of an "attn" and an "ffn" block
    layer_prefix: str             # e.g. "model.layers.{layer}." + the names in ops
    embed: str                    # weight names used by the orchestrator itself
    embed_shape: list[int]
    final_norm: Op
    output: str                   # [vocab, width]; the same as `embed` if tied
    position_embed: str | None = None
    position_shape: list[int] = field(default_factory=list)
    ignored: tuple[str, ...] = ()  # name endings of stored buffers that aren't weights

    def expected_weights(self) -> dict[str, list[int]]:
        """Every weight this description uses, with its shape."""
        out = {self.embed: self.embed_shape, self.output: self.embed_shape}
        if self.position_embed:
            out[self.position_embed] = self.position_shape
        out.update({w["name"]: w["shape"] for w in self.final_norm["weights"]})
        for layer in range(self.n_layers):
            for ops in self.ops.values():
                for op in ops:
                    for w in op["weights"]:
                        out[self.layer_prefix.format(layer=layer) + w["name"]] = w["shape"]
        return out

    def check_weights(self, shapes: dict[str, list[int]]) -> None:
        """Compare with what the model files really contain. A weight we don't
        use means the model does something we don't: refuse it, because skipping
        it would give fluent but wrong text."""
        expected = self.expected_weights()
        missing = [n for n in expected if n not in shapes]
        extra = [n for n in shapes if n not in expected and not n.endswith(self.ignored or ("\0",))]
        if self.output == self.embed and "lm_head.weight" in extra:
            extra.remove("lm_head.weight")  # a stored copy of the tied embedding
        wrong = [f"{n} is {list(shapes[n])}, expected {expected[n]}" for n in expected
                 if n in shapes and list(shapes[n]) != list(expected[n])]
        for what, names in (("missing weights", missing), ("weights this program doesn't use", extra),
                            ("weights with another shape", wrong)):
            if names:
                more = f" and {len(names) - 3} more" if len(names) > 3 else ""
                raise UnsupportedModel(f"{self.name}: {what}: {', '.join(names[:3])}{more}")

    def block_mb(self, context: int) -> dict[str, float]:
        """Memory per kind of block: float32 weights, and for attention also the
        KV cache of one conversation of `context` tokens."""
        values = {kind: sum(math.prod(w["shape"]) for op in ops for w in op["weights"])
                  for kind, ops in self.ops.items()}
        values[ATTN] += self.kv_per_token * context
        return {kind: 4 * n / 2**20 for kind, n in values.items()}


def op(name: str, inputs: list[str], output: str,
       weights: Iterable[tuple[str, list[int]]] = (), **params: Any) -> Op:
    return {"op": name, "inputs": inputs, "output": output,
            "weights": [{"name": n, "shape": shape} for n, shape in weights], "params": params}


# ---- GPT-2 -------------------------------------------------------------------
def gpt2(cfg: dict[str, Any], name: str) -> ModelSpec:
    c, heads = int(cfg["n_embd"]), int(cfg["n_head"])
    inner = int(cfg.get("n_inner") or 4 * c)
    eps = float(cfg.get("layer_norm_epsilon", 1e-5))
    require(name, cfg, activation_function=("gelu_new",), scale_attn_weights=(True,),
            scale_attn_by_inverse_layer_idx=(False,), add_cross_attention=(False,))

    def norm(weight: str, source: str = "x") -> Op:
        return op("layer_norm", [source], "h", [(f"{weight}.weight", [c]), (f"{weight}.bias", [c])], eps=eps)

    def linear(weight: str, source: str, output: str, d_in: int, d_out: int) -> Op:  # stored as [in, out]
        return op("linear", [source], output, [(f"{weight}.weight", [d_in, d_out]), (f"{weight}.bias", [d_out])])

    return ModelSpec(
        name=name, family="gpt2", n_layers=int(cfg["n_layer"]), width=c,
        max_positions=int(cfg["n_positions"]), kv_per_token=2 * c,
        ops={
            ATTN: [
                norm("ln_1"),
                linear("attn.c_attn", "h", "qkv", c, 3 * c),
                op("causal_self_attention", ["qkv"], "ctx", n_head=heads, head_dim=c // heads),
                linear("attn.c_proj", "ctx", "attn_out", c, c),
                op("add", ["x", "attn_out"], "out"),
            ],
            FFN: [
                norm("ln_2"),
                linear("mlp.c_fc", "h", "fc", c, inner),
                op("gelu", ["fc"], "act", approx="tanh"),
                linear("mlp.c_proj", "act", "mlp_out", inner, c),
                op("add", ["x", "mlp_out"], "out"),
            ],
        },
        layer_prefix="transformer.h.{layer}.",
        embed="transformer.wte.weight", embed_shape=[int(cfg["vocab_size"]), c],
        position_embed="transformer.wpe.weight", position_shape=[int(cfg["n_positions"]), c],
        final_norm=norm("transformer.ln_f"),
        output="transformer.wte.weight",
        ignored=(".attn.bias", ".attn.masked_bias"),
    )


# ---- Llama, Mistral, Qwen2, Qwen3 --------------------------------------------
def llama_like(cfg: dict[str, Any], name: str) -> ModelSpec:
    """These share one layer design: RMSNorm, rotary positions, grouped attention
    and a gated FFN. They differ only in which biases and extra norms exist."""
    kind = cfg["model_type"]
    c, heads = int(cfg["hidden_size"]), int(cfg["num_attention_heads"])
    kv_heads = int(cfg.get("num_key_value_heads") or heads)
    head_dim = int(cfg.get("head_dim") or c // heads)
    inner, eps = int(cfg["intermediate_size"]), float(cfg["rms_norm_eps"])
    require(name, cfg, hidden_act=("silu",), mlp_bias=(False,))

    any_bias = bool(cfg.get("attention_bias", False))
    qkv_bias = any_bias or kind == "qwen2"
    out_bias = any_bias and kind != "qwen2"

    def norm(weight: str, source: str = "x") -> Op:
        return op("rms_norm", [source], "h", [(f"{weight}.weight", [c])], eps=eps)

    def linear(weight: str, source: str, output: str, d_in: int, d_out: int, bias: bool = False) -> Op:
        weights = [(f"{weight}.weight", [d_out, d_in])] + ([(f"{weight}.bias", [d_out])] if bias else [])
        return op("linear", [source], output, weights, layout="out_in")

    qk_norm = [("self_attn.q_norm.weight", [head_dim]), ("self_attn.k_norm.weight", [head_dim])]
    return ModelSpec(
        name=name, family=kind, n_layers=int(cfg["num_hidden_layers"]), width=c,
        max_positions=context_without_sliding(cfg, name), kv_per_token=2 * kv_heads * head_dim,
        ops={
            ATTN: [
                norm("input_layernorm"),
                linear("self_attn.q_proj", "h", "q", c, heads * head_dim, qkv_bias),
                linear("self_attn.k_proj", "h", "k", c, kv_heads * head_dim, qkv_bias),
                linear("self_attn.v_proj", "h", "v", c, kv_heads * head_dim, qkv_bias),
                op("causal_self_attention", ["q", "k", "v"], "ctx", qk_norm if kind == "qwen3" else [],
                   n_head=heads, n_kv_head=kv_heads, head_dim=head_dim, eps=eps,
                   inv_freq=rotary_frequencies(cfg, head_dim, name)),
                linear("self_attn.o_proj", "ctx", "attn_out", heads * head_dim, c, out_bias),
                op("add", ["x", "attn_out"], "out"),
            ],
            FFN: [
                norm("post_attention_layernorm"),
                linear("mlp.gate_proj", "h", "gate", c, inner),
                op("silu", ["gate"], "gate"),
                linear("mlp.up_proj", "h", "up", c, inner),
                op("mul", ["gate", "up"], "gated"),
                linear("mlp.down_proj", "gated", "mlp_out", inner, c),
                op("add", ["x", "mlp_out"], "out"),
            ],
        },
        layer_prefix="model.layers.{layer}.",
        embed="model.embed_tokens.weight", embed_shape=[int(cfg["vocab_size"]), c],
        final_norm=norm("model.norm"),
        output="model.embed_tokens.weight" if cfg.get("tie_word_embeddings", False) else "lm_head.weight",
        ignored=(".rotary_emb.inv_freq",),
    )


def rotary_frequencies(cfg: dict[str, Any], head_dim: int, name: str) -> list[float]:
    """The rotation speed of each pair of numbers. Sent to the nodes as plain data,
    so a new way of scaling them needs no change there."""
    rope = dict(cfg.get("rope_scaling") or {}) | dict(cfg.get("rope_parameters") or {})
    kind = rope.get("rope_type") or rope.get("type") or "default"
    theta = float(rope.get("rope_theta") or cfg.get("rope_theta") or 10000.0)
    if float(rope.get("partial_rotary_factor") or cfg.get("partial_rotary_factor") or 1.0) != 1.0:
        raise UnsupportedModel(f"{name}: partial rotary positions are not supported")
    freq = 1.0 / theta ** (torch.arange(0, head_dim, 2, dtype=torch.int64).float() / head_dim)
    if kind == "llama3":  # Llama 3.1+: slow the long wavelengths down, for longer contexts
        factor, old = float(rope["factor"]), float(rope["original_max_position_embeddings"])
        low, high = float(rope["low_freq_factor"]), float(rope["high_freq_factor"])
        wavelength = 2 * math.pi / freq
        smooth = (old / wavelength - low) / (high - low)
        blended = (1 - smooth) * freq / factor + smooth * freq
        freq = torch.where(wavelength > old / low, freq / factor,
                           torch.where(wavelength < old / high, freq, blended))
    elif kind != "default":
        raise UnsupportedModel(f"{name}: rotary scaling '{kind}' is not supported")
    return freq.tolist()


def context_without_sliding(cfg: dict[str, Any], name: str) -> int:
    """Some models only look back over a window. Up to that length a normal
    attention gives the same result, so limit the context to it."""
    limit = int(cfg["max_position_embeddings"])
    kinds = set(cfg.get("layer_types") or [])
    if kinds - {"full_attention", "sliding_attention"}:
        raise UnsupportedModel(f"{name}: layers of type {sorted(kinds - {'full_attention', 'sliding_attention'})} "
                               "are not supported")
    window = cfg.get("sliding_window")
    slides = "sliding_attention" in kinds or (not kinds and cfg.get("use_sliding_window", cfg["model_type"] == "mistral"))
    return min(limit, int(window)) if window and slides else limit


# ---- choosing the family -----------------------------------------------------
FAMILIES = {"gpt2": gpt2, "llama": llama_like, "mistral": llama_like, "qwen2": llama_like, "qwen3": llama_like}

# Known, but not runnable yet: say why instead of just "unknown".
NOT_YET = {
    "qwen3_5": "mixes attention with Gated DeltaNet layers, whose running state can't be cut back after a failure",
    "qwen3_next": "mixes attention with Gated DeltaNet layers, whose running state can't be cut back after a failure",
    "qwen3_moe": "is a mixture of experts, which needs breakpoints between experts",
    "qwen2_moe": "is a mixture of experts, which needs breakpoints between experts",
    "mixtral": "is a mixture of experts, which needs breakpoints between experts",
    "deepseek_v2": "is a mixture of experts, which needs breakpoints between experts",
    "deepseek_v3": "is a mixture of experts, which needs breakpoints between experts",
}


def require(name: str, cfg: dict[str, Any], **allowed: tuple[Any, ...]) -> None:
    """Refuse settings we don't implement. A setting that isn't there has its first allowed value."""
    for key, values in allowed.items():
        if cfg.get(key, values[0]) not in values:
            raise UnsupportedModel(f"{name}: {key} = {cfg[key]!r} is not supported")


def describe_model(cfg: dict[str, Any], name: str) -> ModelSpec:
    """config.json -> ModelSpec, or UnsupportedModel."""
    kind = str(cfg.get("model_type", "?"))
    if cfg.get("quantization_config"):
        raise UnsupportedModel(f"{name}: already quantized weights are not supported; use the original model")
    if kind in FAMILIES:
        return FAMILIES[kind](cfg, name)
    for known, why in NOT_YET.items():
        if kind == known or kind.startswith(known + "_"):
            raise UnsupportedModel(f"{name}: '{kind}' {why}")
    raise UnsupportedModel(f"{name}: no description for model type '{kind}'. Supported: {', '.join(FAMILIES)}")


GPT2_SMALL_CONFIG: dict[str, Any] = {
    "model_type": "gpt2", "vocab_size": 50257, "n_positions": 1024, "n_embd": 768, "n_layer": 12, "n_head": 12,
}
