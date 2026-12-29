"""Extract GPT-2 124M weights into our engine's PyTorch format.

Two sources:
  --from-hf   Hugging Face `gpt2` (needs: pip install transformers). Easiest.
  default     OpenAI's TensorFlow checkpoint in gpt-2/models/124M (needs TensorFlow).
"""

import argparse
from pathlib import Path
import torch


DEFAULT_CKPT_DIR = Path(__file__).resolve().parents[2] / "gpt-2" / "models" / "124M"
DEFAULT_OUT_PATH = Path(__file__).resolve().parent / "gpt2_124M_state_dict.pt"


def extract_openai_tf_checkpoint(ckpt_dir: Path, n_layer: int = 12) -> dict[str, torch.Tensor]:
    """Load OpenAI's `gpt-2/models/124M` TF checkpoint and map keys to our engine format."""
    if not ckpt_dir.exists():
        raise FileNotFoundError(
            f"Checkpoint directory not found: {ckpt_dir}\n"
            "Run: cd 'gpt-2' && python3 download_model.py 124M"
        )

    import tensorflow as tf  # Lazy import so orchestrator doesn't pay TF startup cost unless extracting

    reader = tf.train.load_checkpoint(str(ckpt_dir))
    state_dict: dict[str, torch.Tensor] = {}

    def get_t(tf_name: str, squeeze_conv1d: bool = False) -> torch.Tensor:
        arr = reader.get_tensor(tf_name)
        t = torch.from_numpy(arr).to(dtype=torch.float32)
        if squeeze_conv1d and t.ndim == 3 and t.shape[0] == 1:
            t = t.squeeze(0)
        return t.contiguous()

    # Embeddings & final LayerNorm (used by Orchestrator)
    state_dict["transformer.wte.weight"] = get_t("model/wte")
    state_dict["transformer.wpe.weight"] = get_t("model/wpe")
    state_dict["transformer.ln_f.weight"] = get_t("model/ln_f/g")
    state_dict["transformer.ln_f.bias"] = get_t("model/ln_f/b")

    # Transformer layers (distributed across Nodes)
    for i in range(n_layer):
        p_tf = f"model/h{i}"
        p_pt = f"transformer.h.{i}"

        state_dict[f"{p_pt}.ln_1.weight"] = get_t(f"{p_tf}/ln_1/g")
        state_dict[f"{p_pt}.ln_1.bias"] = get_t(f"{p_tf}/ln_1/b")
        state_dict[f"{p_pt}.attn.c_attn.weight"] = get_t(f"{p_tf}/attn/c_attn/w", squeeze_conv1d=True)
        state_dict[f"{p_pt}.attn.c_attn.bias"] = get_t(f"{p_tf}/attn/c_attn/b")
        state_dict[f"{p_pt}.attn.c_proj.weight"] = get_t(f"{p_tf}/attn/c_proj/w", squeeze_conv1d=True)
        state_dict[f"{p_pt}.attn.c_proj.bias"] = get_t(f"{p_tf}/attn/c_proj/b")

        state_dict[f"{p_pt}.ln_2.weight"] = get_t(f"{p_tf}/ln_2/g")
        state_dict[f"{p_pt}.ln_2.bias"] = get_t(f"{p_tf}/ln_2/b")
        state_dict[f"{p_pt}.mlp.c_fc.weight"] = get_t(f"{p_tf}/mlp/c_fc/w", squeeze_conv1d=True)
        state_dict[f"{p_pt}.mlp.c_fc.bias"] = get_t(f"{p_tf}/mlp/c_fc/b")
        state_dict[f"{p_pt}.mlp.c_proj.weight"] = get_t(f"{p_tf}/mlp/c_proj/w", squeeze_conv1d=True)
        state_dict[f"{p_pt}.mlp.c_proj.bias"] = get_t(f"{p_tf}/mlp/c_proj/b")

    return state_dict


def extract_from_huggingface(n_layer: int = 12) -> dict[str, torch.Tensor]:
    """Download Hugging Face `gpt2` and keep only the tensors our engine uses.

    HF's GPT-2 uses Conv1D layers stored as [in, out], which is exactly the layout
    op_linear expects (x @ W + b), and it uses the same key names, so no
    transposing or renaming is needed. We drop lm_head (tied to wte) and the
    attention-mask buffers (attn.bias / attn.masked_bias).
    """
    from transformers import GPT2LMHeadModel  # Lazy import

    hf_sd = GPT2LMHeadModel.from_pretrained("gpt2").state_dict()

    keep = [
        "transformer.wte.weight",
        "transformer.wpe.weight",
        "transformer.ln_f.weight",
        "transformer.ln_f.bias",
    ]
    for i in range(n_layer):
        p = f"transformer.h.{i}"
        keep += [
            f"{p}.ln_1.weight", f"{p}.ln_1.bias",
            f"{p}.attn.c_attn.weight", f"{p}.attn.c_attn.bias",
            f"{p}.attn.c_proj.weight", f"{p}.attn.c_proj.bias",
            f"{p}.ln_2.weight", f"{p}.ln_2.bias",
            f"{p}.mlp.c_fc.weight", f"{p}.mlp.c_fc.bias",
            f"{p}.mlp.c_proj.weight", f"{p}.mlp.c_proj.bias",
        ]
    return {k: hf_sd[k].detach().to(torch.float32).contiguous().clone() for k in keep}


def verify_against_operations(state_dict: dict[str, torch.Tensor]) -> None:
    """Run layer 0 through node/operations.py to verify weight shapes and execution."""
    import importlib.util
    from instructions import block_weights, layer_instructions
    from models import GPT2_SMALL_CONFIG, describe_model

    ops_path = Path(__file__).resolve().parent.parent / "node" / "operations.py"
    spec = importlib.util.spec_from_file_location("operations", ops_path)
    assert spec is not None and spec.loader is not None
    ops_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ops_mod)

    device = ops_mod.get_device()
    inst = layer_instructions(describe_model(GPT2_SMALL_CONFIG, "gpt2"), 0, 0)
    layer0_weights = {
        w["name"]: state_dict[f"transformer.h.0.{w['name']}"].to(device)
        for _, w in block_weights(inst)
    }

    x = torch.randn(1, 4, inst["width"], dtype=torch.float32, device=device)
    out = ops_mod.run_assigned_blocks(x, {0: layer0_weights}, inst)
    print(f"Verified layer 0 on {device}: output shape={tuple(out.shape)}, finite={bool(torch.isfinite(out).all())}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract GPT-2 124M weights to PyTorch .pt file.")
    parser.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--verify", action="store_true", help="Test extracted layer 0 on node/operations.py.")
    parser.add_argument(
        "--from-hf",
        action="store_true",
        help="Get weights from Hugging Face 'gpt2' (pip install transformers) instead of the TF checkpoint.",
    )
    args = parser.parse_args()

    sd = extract_from_huggingface() if args.from_hf else extract_openai_tf_checkpoint(args.ckpt_dir)
    torch.save(sd, args.out)
    print(f"Saved {len(sd)} tensors to {args.out}")

    if args.verify:
        verify_against_operations(sd)

