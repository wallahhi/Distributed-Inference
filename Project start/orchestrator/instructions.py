"""Turn a model description (models.py) into what each node is told to run."""

import json
from typing import Any

from models import ATTN, BLOCKS_PER_LAYER, FFN, GPT2_SMALL_CONFIG, ModelSpec, describe_model


def even_split(n_layers: int, num_nodes: int) -> list[int]:
    """Blocks per node, as even as possible. Whole layers, unless there are more nodes than layers."""
    n_blocks = n_layers * BLOCKS_PER_LAYER
    if not 1 <= num_nodes <= n_blocks:
        raise ValueError(f"{n_layers} layers can be split over 1 to {n_blocks} nodes, not {num_nodes}")
    unit = BLOCKS_PER_LAYER if num_nodes <= n_layers else 1
    base, rem = divmod(n_blocks // unit, num_nodes)
    return [unit * (base + (i < rem)) for i in range(num_nodes)]


def ranges_from_counts(counts: list[int]) -> list[tuple[int, int]]:
    """Blocks per node -> inclusive (first, last) block ranges, e.g. [5, 3] -> (0, 4) (5, 7)."""
    ranges: list[tuple[int, int]] = []
    cur = 0
    for count in counts:
        ranges.append((cur, cur + count - 1))
        cur += count
    return ranges


def build_node_instructions(spec: ModelSpec, first_block: int, last_block: int) -> dict[str, Any]:
    """What one node is told: the consecutive blocks it runs, and how to run each kind."""
    kinds = [ATTN, FFN]
    blocks = [{"layer": b // BLOCKS_PER_LAYER, "kind": kinds[b % BLOCKS_PER_LAYER]}
              for b in range(first_block, last_block + 1)]
    return {
        "model_name": spec.name,
        "width": spec.width,
        "blocks": blocks,
        "stateless": all(b["kind"] == FFN for b in blocks),  # no KV cache on this node
        "operations": {k: spec.ops[k] for k in kinds if any(b["kind"] == k for b in blocks)},
    }


def layer_instructions(spec: ModelSpec, first_layer: int, last_layer: int) -> dict[str, Any]:
    """Same, for whole layers."""
    return build_node_instructions(spec, first_layer * BLOCKS_PER_LAYER, (last_layer + 1) * BLOCKS_PER_LAYER - 1)


def block_weights(instructions: dict[str, Any]) -> list[tuple[int, dict[str, Any]]]:
    """Every weight these instructions need, in order, as (layer, {"name", "shape"})."""
    return [(b["layer"], w) for b in instructions["blocks"]
            for op in instructions["operations"][b["kind"]] for w in op["weights"]]


def describe(instructions: dict[str, Any]) -> str:
    """For people: "layers 0-4 + attention of layer 5"."""
    kinds: dict[int, list[str]] = {}
    for b in instructions["blocks"]:
        kinds.setdefault(b["layer"], []).append(b["kind"])
    whole = [layer for layer, ks in kinds.items() if len(ks) == BLOCKS_PER_LAYER]
    parts = []
    for layer, ks in kinds.items():
        if len(ks) < BLOCKS_PER_LAYER:
            parts.append(f"{'attention' if ks == [ATTN] else 'FFN'} of layer {layer}")
        elif layer == whole[0]:
            parts.append(f"layer {layer}" if len(whole) == 1 else f"layers {whole[0]}-{whole[-1]}")
    return " + ".join(parts)


if __name__ == "__main__":
    gpt2 = describe_model(GPT2_SMALL_CONFIG, "gpt2")
    print("3-node split of GPT-2 Small (12 layers):")
    for first, last in ranges_from_counts(even_split(gpt2.n_layers, 3)):
        print("  ", describe(build_node_instructions(gpt2, first, last)))
    sample = build_node_instructions(gpt2, 0, 10)
    print(f"\nBlocks 0-10 = {describe(sample)}")
    for kind, ops in sample["operations"].items():
        print(f"\n{kind}:")
        for step in ops:
            print(f"  {step['op']:22s} {step['inputs']} -> {step['output']}  "
                  f"weights={[w['name'] for w in step['weights']]}")
    print("\nJSON payload size for node instructions:", len(json.dumps(sample)), "bytes")
