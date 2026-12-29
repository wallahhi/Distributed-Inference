"""Every model family against Hugging Face's own implementation, with equal weights.

    pip install transformers
    python tests/test_models.py    # after compiling, see README.md

Part 1: small random models of each family: logits must agree for a prompt and
        for single tokens with KV caches, however the model is cut into blocks.
Part 2: models that can't be run correctly are refused, with the reason.
Part 3: a small Qwen3 on a real local cluster: use_model.py, chain auto, a layer
        cut in two, and a node killed during the run. Ports as in test_end_to_end.py.
"""

import json
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

import test_end_to_end as e2e
import torch
from test_end_to_end import Proc, driver

import measure
import use_model
from instructions import block_weights, build_node_instructions, ranges_from_counts
from models import UnsupportedModel, describe_model
from operations import run_assigned_blocks

try:
    import transformers
    from safetensors.torch import load_file, save_file
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
except ImportError as exc:
    sys.exit(f"This test needs: pip install transformers ({exc})")
transformers.logging.set_verbosity_error()
transformers.logging.disable_progress_bar()
warnings.filterwarnings("ignore", category=FutureWarning)

SMALL = dict(vocab_size=300, hidden_size=48, intermediate_size=80, num_hidden_layers=4, num_attention_heads=6,
             max_position_embeddings=256, bos_token_id=1, eos_token_id=2)


def hf_configs() -> dict:
    t = transformers
    llama3_rope = {"rope_type": "llama3", "rope_theta": 5e5, "factor": 8.0, "low_freq_factor": 1.0,
                   "high_freq_factor": 4.0, "original_max_position_embeddings": 64}
    return {
        "qwen3": t.Qwen3Config(**SMALL, num_key_value_heads=3, head_dim=16, tie_word_embeddings=True),
        "qwen2": t.Qwen2Config(**SMALL, num_key_value_heads=2, tie_word_embeddings=False),
        "llama 3.1": t.LlamaConfig(**SMALL, num_key_value_heads=2, rope_parameters=llama3_rope),
        "llama, all biases": t.LlamaConfig(**SMALL, num_key_value_heads=6, attention_bias=True),
        "mistral": t.MistralConfig(**SMALL, num_key_value_heads=1, sliding_window=128),
        "gpt2": t.GPT2Config(vocab_size=300, n_positions=256, n_embd=48, n_layer=4, n_head=6),
    }


def save(config, folder: Path, dtype=torch.bfloat16, **options):
    """A random model, stored on disk the way Hugging Face stores it."""
    torch.manual_seed(5)
    model = transformers.AutoModelForCausalLM.from_config(config).to(dtype)
    with torch.no_grad():  # larger weights than usual, so that mistakes show
        for p in model.parameters():
            if p.ndim > 1:
                p.mul_(4)
    model.save_pretrained(folder, **options)
    return transformers.AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float32).eval()


def our_logits(folder: Path, cuts: list[int], steps: list[list[int]]) -> list[torch.Tensor]:
    spec, _ = use_model.fetch(str(folder))
    weights = use_model.Weights(folder)
    ends = driver.Ends(use_model.Model(spec, 256, weights, None))
    nodes = []
    for first, last in ranges_from_counts(cuts):
        inst = json.loads(json.dumps(build_node_instructions(spec, first, last)))  # as it arrives at a node
        mine: dict[int, dict[str, torch.Tensor]] = {}
        for layer, w in block_weights(inst):
            mine.setdefault(layer, {})[w["name"]] = weights[spec.layer_prefix.format(layer=layer) + w["name"]].float()
        nodes.append((inst, mine, {}))
    out, start = [], 0
    for tokens in steps:
        x = ends.start(tokens, start)
        for inst, mine, cache in nodes:
            x = run_assigned_blocks(x, mine, inst, cache)
        out.append(ends.logits(x))
        start += len(tokens)
    return out


def test_families(tmp: Path) -> None:
    prompt = torch.randint(3, 300, (90,), generator=torch.Generator().manual_seed(1)).tolist()
    steps = [prompt] + [[t] for t in (7, 250, 33)]
    for name, config in hf_configs().items():
        folder = tmp / name.replace(" ", "-")
        # Qwen3 also in several files, like large models.
        hf = save(config, folder, **({"max_shard_size": "40KB"} if name == "qwen3" else {}))
        reference, cache = [], None
        with torch.no_grad():
            for tokens in steps:
                r = hf(torch.tensor([tokens]), past_key_values=cache, use_cache=True)
                cache = r.past_key_values
                reference.append(r.logits[:, -1, :])
        worst = 0.0
        for cuts in ([8], [3, 5], [1] * 8):
            for a, b in zip(our_logits(folder, cuts, steps), reference):
                worst = max(worst, float((a - b).abs().max() / b.abs().max()))
        assert worst < 2e-5, f"{name}: logits differ by {worst:.1e}"
        files = len(list(folder.glob("*.safetensors")))
        print(f"PASS: {name}: same logits as Hugging Face (largest relative difference {worst:.0e}, {files} file(s))")


def refused(config: dict, expected: str) -> None:
    try:
        describe_model(config, "test")
    except UnsupportedModel as exc:
        assert expected in str(exc), exc
        return
    raise AssertionError(f"accepted, but should be refused: {expected}")


def test_refusals(tmp: Path) -> None:
    good = json.loads((tmp / "qwen3" / "config.json").read_text())
    describe_model(good, "test")
    refused({**good, "model_type": "qwen3_5"}, "Gated DeltaNet")
    refused({**good, "model_type": "qwen3_moe"}, "mixture of experts")
    refused({**good, "model_type": "new_thing"}, "no description for model type 'new_thing'")
    refused({**good, "rope_parameters": {"rope_type": "yarn", "rope_theta": 1e6}}, "'yarn'")
    refused({**good, "hidden_act": "gelu"}, "hidden_act")
    refused({**good, "quantization_config": {"bits": 4}}, "quantized")
    # The file holds something the description doesn't know, or lacks something.
    for change, expected in ((lambda w: w.update({"model.layers.0.extra.weight": torch.zeros(2)}), "doesn't use"),
                             (lambda w: w.pop("model.norm.weight"), "missing weights: model.norm.weight")):
        folder = tmp / "changed"
        folder.mkdir(exist_ok=True)
        weights: dict[str, torch.Tensor] = {}
        for file in (tmp / "qwen3").glob("*.safetensors"):
            weights.update(load_file(file))
        change(weights)
        save_file(weights, folder / "model.safetensors")
        (folder / "config.json").write_text(json.dumps(good))
        try:
            use_model.fetch(str(folder))
            raise AssertionError("accepted a model with other weights")
        except UnsupportedModel as exc:
            assert expected in str(exc), exc
    print("PASS: unknown models, settings and weights are refused with a reason")


def test_cluster(tmp: Path) -> None:
    folder = tmp / "qwen3-cluster"
    # Not tied: a random model with tied embeddings only repeats its last token.
    hf = save(transformers.Qwen3Config(**SMALL, num_key_value_heads=3, head_dim=16), folder)
    vocab = {ch: i for i, ch in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    tok = Tokenizer(models.BPE(vocab, []))
    tok.pre_tokenizer, tok.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    tok.save(str(folder / "tokenizer.json"))
    new = 8
    for prompt in ("Hello Qwen", "one two three", "chain of nodes", "layers", "What is a token?", "The sky is"):
        ids = tok.encode(prompt).ids
        reference = hf.generate(torch.tensor([ids]), max_new_tokens=new, do_sample=False, pad_token_id=0)[0].tolist()
        if len(set(reference[len(ids):])) >= 4 and len(reference) == len(ids) + new:
            break  # a random model often gets stuck on one token, which would prove little
    else:
        raise AssertionError("test model is degenerate")

    script = Path(use_model.__file__)
    shown = subprocess.run([sys.executable, script, folder], capture_output=True, text=True, check=True).stdout
    assert "family qwen3, 4 layers" in shown and "8 blocks" in shown, shown

    saved = measure.MEASUREMENTS_PATH.read_bytes() if measure.MEASUREMENTS_PATH.exists() else None
    procs: list[Proc] = []
    try:
        orch = Proc(["./orchestrator"])
        procs.append(orch)
        orch.wait_for("Orchestrator listening")
        nodes = {}
        for i in range(1, 4):
            procs.append(Proc(["./node", "--name", f"e2e-node{i}", "--port", str(8180 + i)]))
            nodes[int(orch.wait_for(r"node_id=(\d+)").group(1))] = procs[-1]
        a, b, spare = nodes
        time.sleep(1.5)

        orch.type("chain auto 2")
        orch.wait_for("Model: qwen3-cluster, up to 256 tokens")
        orch.wait_for("Predicted", timeout=120)
        result = driver.run_distributed_inference(prompt, max_new_tokens=new)
        assert result["tokens"] == reference, (result["tokens"], reference)
        print("PASS: Qwen3 on a cluster planned by chain auto: same tokens as Hugging Face")

        orch.type(f"chain {a}:1.5 {b}:2.5")
        orch.wait_for("Chain: ")
        steps = 0

        def kill(_hidden: torch.Tensor) -> None:
            nonlocal steps
            steps += 1
            if steps == 3:
                nodes[b].p.kill()

        result = driver.run_distributed_inference(prompt, max_new_tokens=new, on_step=kill)
        assert result["chain"] == [a, spare] and result["tokens"] == reference, result
        print("PASS: Qwen3 with a layer cut in two and a node killed: same tokens")
    finally:
        e2e.stop_all(procs)
        if saved is None:
            measure.MEASUREMENTS_PATH.unlink(missing_ok=True)
        else:
            measure.MEASUREMENTS_PATH.write_bytes(saved)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        test_families(Path(folder))
        test_refusals(Path(folder))
        test_cluster(Path(folder))
    print("\nAll checks passed.")
