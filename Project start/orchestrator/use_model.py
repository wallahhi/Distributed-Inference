"""Choose the model that `chain auto` and orchestrator/worker.py run.

    python orchestrator/use_model.py Qwen/Qwen3-0.6B     from Hugging Face
    python orchestrator/use_model.py /path/to/a/folder   already downloaded
    python orchestrator/use_model.py gpt2                back to the default
    python orchestrator/use_model.py                     show the current one

It reads config.json, finds the family and with it the breakpoints, and checks
every weight name and shape. Only if all of that fits are the weights downloaded.
"""

import argparse
import json
import os
import sys
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from models import GPT2_SMALL_CONFIG, ModelSpec, UnsupportedModel, describe_model

HERE = Path(__file__).resolve().parent
CHOICE_PATH = Path(os.environ.get("DINF_MODEL_CHOICE", HERE / "current_model.json"))  # the tests use their own
GPT2_WEIGHTS = HERE / "gpt2_124M_state_dict.pt"
DEFAULT_CONTEXT = 2048  # a full-length KV cache of a modern model would need many GB


class Weights(Mapping):
    """The tensors of a model folder, read from disk one at a time when needed."""

    def __init__(self, folder: Path) -> None:
        from safetensors import safe_open
        self._files: dict[str, Any] = {}
        for path in sorted(folder.glob("*.safetensors")):
            handle = safe_open(str(path), framework="pt")
            self._files.update({name: handle for name in handle.keys()})
        if not self._files:
            raise UnsupportedModel(f"no .safetensors files in {folder}")
        # The original gpt2 upload lacks the "transformer." that all others have.
        self._alias = {f"transformer.{n}": n for n in self._files} if "wte.weight" in self._files else {}

    def __getitem__(self, name: str) -> torch.Tensor:
        stored = self._alias.get(name, name)
        return self._files[stored].get_tensor(stored)

    def __iter__(self) -> Iterator[str]:
        return iter(self._alias or self._files)

    def __len__(self) -> int:
        return len(self._files)

    def shapes(self) -> dict[str, list[int]]:
        return {n: self._files[self._alias.get(n, n)].get_slice(self._alias.get(n, n)).get_shape() for n in self}


class Gpt2Tokenizer:
    def __init__(self) -> None:
        import tiktoken
        self._enc = tiktoken.get_encoding("gpt2")

    def encode(self, text: str) -> list[int]:
        return self._enc.encode(text)

    def decode(self, ids: list[int]) -> str:
        return self._enc.decode(ids)


class HfTokenizer:
    def __init__(self, folder: Path) -> None:
        from tokenizers import Tokenizer
        self._tok = Tokenizer.from_file(str(folder / "tokenizer.json"))

    def encode(self, text: str) -> list[int]:
        return self._tok.encode(text).ids  # adds a start token if the model wants one

    def decode(self, ids: list[int]) -> str:
        return self._tok.decode(ids, skip_special_tokens=True)


@dataclass
class Model:
    spec: ModelSpec
    context: int                                   # longest conversation we make room for
    weights: Mapping[str, torch.Tensor]
    tokenizer: Any
    stop_ids: set[int] = field(default_factory=set)


def read_choice() -> dict[str, Any]:
    if CHOICE_PATH.exists():
        return json.loads(CHOICE_PATH.read_text(encoding="utf-8"))
    return {"name": "gpt2", "folder": None, "context": None}


def current_spec() -> tuple[ModelSpec, int]:
    """Description and context length of the chosen model, without opening its weights."""
    choice = read_choice()
    config = GPT2_SMALL_CONFIG
    if choice["folder"]:
        config = json.loads((Path(choice["folder"]) / "config.json").read_text(encoding="utf-8"))
    spec = describe_model(config, choice["name"])
    return spec, min(spec.max_positions, choice["context"] or DEFAULT_CONTEXT)


def load_current_model() -> Model:
    spec, context = current_spec()
    folder = read_choice()["folder"]
    if folder is None:
        if not GPT2_WEIGHTS.exists():
            raise FileNotFoundError(f"No weights found at {GPT2_WEIGHTS}. Run extract_weights.py first.")
        weights = torch.load(GPT2_WEIGHTS, map_location="cpu", weights_only=True, mmap=True)
        return Model(spec, context, weights, Gpt2Tokenizer(), {50256})
    path = Path(folder)
    weights = Weights(path)
    spec.check_weights(weights.shapes())
    return Model(spec, context, weights, HfTokenizer(path), stop_ids(path))


def stop_ids(folder: Path) -> set[int]:
    """Tokens that mean "finished"."""
    ids: set[int] = set()
    for name in ("generation_config.json", "config.json"):
        path = folder / name
        if path.exists():
            eos = json.loads(path.read_text(encoding="utf-8")).get("eos_token_id")
            ids |= set(eos) if isinstance(eos, list) else set() if eos is None else {eos}
    return ids


def fetch(model: str) -> tuple[ModelSpec, Path]:
    """Check a model and return its folder, downloading it from Hugging Face if needed."""
    local = Path(model).expanduser()
    if local.is_dir():
        spec = describe_model(json.loads((local / "config.json").read_text(encoding="utf-8")), local.resolve().name)
        spec.check_weights(Weights(local).shapes())
        return spec, local.resolve()

    from huggingface_hub import get_safetensors_metadata, hf_hub_download, snapshot_download
    config = json.loads(Path(hf_hub_download(model, "config.json")).read_text(encoding="utf-8"))
    spec = describe_model(config, model)
    # Names and shapes stand at the start of each file, so this needs only a few KB.
    shapes = {name: list(info.shape) for file in get_safetensors_metadata(model).files_metadata.values()
              for name, info in file.tensors.items()}
    if "wte.weight" in shapes:
        shapes = {f"transformer.{n}": s for n, s in shapes.items()}
    spec.check_weights(shapes)
    print(f"{model} can be run. Downloading it...", flush=True)
    folder = snapshot_download(model, allow_patterns=["*.safetensors", "*.json"])
    return spec, Path(folder)


def show(spec: ModelSpec, context: int) -> None:
    size = spec.block_mb(context)
    print(f"\n{spec.name}: family {spec.family}, {spec.n_layers} layers, {spec.width} numbers per token")
    print(f"  Breakpoints: after every attention and every FFN ({2 * spec.n_layers} blocks)")
    for kind, ops in spec.ops.items():
        print(f"  {kind:4} {size[kind]:7.1f} MB  {' -> '.join(o['op'] for o in ops)}")
    print(f"  Together {spec.n_layers * sum(size.values()) / 1024:.1f} GB on the nodes, "
          f"for conversations of up to {context} tokens (the model allows {spec.max_positions})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Choose the model to run.")
    parser.add_argument("model", nargs="?", help="Hugging Face name, local folder, or gpt2")
    parser.add_argument("--context", type=int, default=None,
                        help=f"Longest conversation in tokens (default {DEFAULT_CONTEXT}); more needs more memory")
    args = parser.parse_args()
    if args.context is not None and args.context < 1:
        parser.error("--context must be positive")
    if args.model:
        folder = None if args.model == "gpt2" else str(fetch(args.model)[1])
        name = args.model if folder is None or not Path(args.model).expanduser().is_dir() else Path(folder).name
        CHOICE_PATH.write_text(json.dumps({"name": name, "folder": folder, "context": args.context}), encoding="utf-8")
    show(*current_spec())
    if args.model:
        print("\nNow the current model. Set a new chain for it: chain auto")


if __name__ == "__main__":
    try:
        main()
    except (UnsupportedModel, OSError, ValueError) as exc:
        sys.exit(f"Error: {exc}")
