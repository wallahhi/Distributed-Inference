"""Persistent PyTorch compute worker for a node, driven by node.cpp over localhost TCP."""

import argparse
import json
import os
import socket
import struct
import threading
import time
from enum import IntEnum
from typing import Any, Tuple

import torch

from operations import attention_layers, get_device, run_assigned_blocks, run_block


class MsgType(IntEnum):
    DISCONNECT = 0x02
    ASSIGN_CHAIN = 0x20
    LOAD_WEIGHTS = 0x21
    BENCHMARK = 0x23
    INFER_TASK = 0x31
    TASK_COMPLETE = 0x32
    CLEAR_CACHE = 0x33
    PROGRESS = 0x38
    ACK = 0xFE
    ERROR = 0xFF


HEADER_FMT = "!BI"
HEADER_SIZE = struct.calcsize(HEADER_FMT)

# Test hook only: slow every layer down so fault tests can hit a node mid-step.
DEBUG_LAYER_DELAY_S = float(os.environ.get("DINF_DEBUG_LAYER_DELAY_MS", "0")) / 1000.0


def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("Socket closed")
        buf.extend(chunk)
    return bytes(buf)


def recv_message(sock: socket.socket) -> Tuple[int, bytes]:
    """Return the raw type byte (not MsgType) so unknown types can't crash the worker."""
    raw_hdr = recv_exact(sock, HEADER_SIZE)
    raw_type, length = struct.unpack(HEADER_FMT, raw_hdr)
    payload = recv_exact(sock, length) if length > 0 else b""
    return raw_type, payload


def send_message(sock: socket.socket, msg_type: MsgType, payload: bytes) -> None:
    hdr = struct.pack(HEADER_FMT, int(msg_type), len(payload))
    sock.sendall(hdr + payload)


# How weights travel: as stored in the model file. They are computed in float32.
WEIGHT_DTYPES = {0: torch.float32, 1: torch.bfloat16, 2: torch.float16}


def unpack_weight_rows(payload: bytes) -> tuple[int, str, tuple[int, ...], int, torch.Tensor]:
    """Unpack [layer(i32)][name_len(u16)][ndim(u8)][dtype(u8)][first_row(u32)][full shape(u32*ndim)][name][data].

    Large weights arrive in several messages, each with some of the rows.
    Returns (layer, name, full shape, first row, the rows as float32).
    """
    layer_idx, name_len, ndim, dtype, first_row = struct.unpack("!iHBBI", payload[:12])
    offset = 12
    shape = struct.unpack(f"!{ndim}I", payload[offset : offset + 4 * ndim])
    offset += 4 * ndim
    name = payload[offset : offset + name_len].decode("utf-8")
    offset += name_len
    rows = torch.frombuffer(bytearray(payload[offset:]), dtype=WEIGHT_DTYPES[dtype])
    return layer_idx, name, shape, first_row, rows.reshape(-1, *shape[1:]).to(torch.float32)


def unpack_activation_tensor(
    payload: bytes, device: torch.device
) -> Tuple[int, int, int, torch.Tensor]:
    """Unpack [conv_id(u64)][start_pos(u32)][generation(u32)][ndim(u8)][shape(u32*ndim)][float32 bytes]."""
    conv_id, start_pos, generation, ndim = struct.unpack("!QIIB", payload[:17])
    offset = 17
    shape = struct.unpack(f"!{ndim}I", payload[offset : offset + 4 * ndim])
    offset += 4 * ndim
    raw_floats = bytearray(payload[offset:])
    tensor = torch.frombuffer(raw_floats, dtype=torch.float32).reshape(shape).to(device)
    return conv_id, start_pos, generation, tensor


def pack_activation_tensor(
    conv_id: int, start_pos: int, generation: int, tensor: torch.Tensor
) -> bytes:
    """Pack the output for the next node, keeping the same conv_id, start_pos and generation."""
    t = tensor.detach().to(dtype=torch.float32, device="cpu").contiguous()
    shape = list(t.shape)
    hdr = struct.pack(
        f"!QIIB{len(shape)}I", conv_id, start_pos, generation, len(shape), *shape
    )
    return hdr + t.numpy().tobytes()


def cached_length(conv_cache: dict[int, dict[str, torch.Tensor]], layer_idx: int) -> int:
    """Number of tokens already in this conversation's KV cache for one layer."""
    layer_cache = conv_cache.get(layer_idx, {})
    return int(layer_cache["k"].shape[2]) if "k" in layer_cache else 0


def truncate_cache(conv_cache: dict[int, dict[str, torch.Tensor]], length: int) -> None:
    """Cut every layer's cache back to its first `length` tokens."""
    for layer_cache in conv_cache.values():
        if "k" in layer_cache:
            layer_cache["k"] = layer_cache["k"][:, :, :length]
            layer_cache["v"] = layer_cache["v"][:, :, :length]


def benchmark_blocks(
    instructions: dict[str, Any], device: torch.device, prompt_tokens: int, copies: int = 4
) -> dict[str, Any]:
    """Time both kinds of block the way a real step uses them, with random weights.

    A step costs stage_ms + layers * layer_ms, so steps with 1 layer and with
    `copies` layers are timed, and the two numbers follow from the difference.
    Steps with only attentions and only FFNs then show how a layer's time divides.
      attn_ms, ffn_ms:  one block, one new token, `prompt_tokens` already in the KV cache
      ..._prefill_ms:   one block, a whole prompt of `prompt_tokens`
      stage_ms:         fixed cost of a node: unpacking, waking up, GPU sync, packing
    """
    operations = instructions["operations"]
    width = int(instructions["width"])
    # Every layer gets its own weights: reusing one set would keep it in the CPU
    # cache and look faster than a real model.
    weights = [
        {w["name"]: torch.randn(w["shape"], device=device) * 0.02
         for ops in operations.values() for step in ops for w in step["weights"]}
        for _ in range(copies)
    ]

    def timed_step(tokens: int, blocks: list[tuple[int, str]], caches: list[dict[str, torch.Tensor]]) -> float:
        packet = pack_activation_tensor(0, 0, 0, torch.randn(1, tokens, width))
        time.sleep(0.01)  # a real node waits for the others between two steps
        start = time.perf_counter()
        x = unpack_activation_tensor(packet, device)[3]
        for layer, kind in blocks:
            x = run_block(x, weights[layer], operations[kind], caches[layer])
            if DEBUG_LAYER_DELAY_S > 0:
                time.sleep(DEBUG_LAYER_DELAY_S / 2)
        pack_activation_tensor(0, 0, 0, x)  # copies to the CPU, so it waits for a GPU to finish
        return (time.perf_counter() - start) * 1000

    def median(values: list[float]) -> float:
        return sorted(values)[len(values) // 2]

    layers = range(copies)
    shapes = {
        "one": [(0, "attn"), (0, "ffn")],
        "many": [(i, kind) for i in layers for kind in ("attn", "ffn")],
        "attn": [(i, "attn") for i in layers],
        "ffn": [(i, "ffn") for i in layers],
    }
    decode: dict[str, list[float]] = {name: [] for name in shapes}
    prefill: dict[str, list[float]] = {name: [] for name in shapes}
    for round_ in range(5):
        for name, blocks in shapes.items():
            caches: list[dict[str, torch.Tensor]] = [{} for _ in layers]
            first = timed_step(prompt_tokens, blocks, caches)
            steps = [timed_step(1, blocks, caches) for _ in range(6)]
            if round_ > 0:  # round 0 is warm-up
                prefill[name].append(first)
                decode[name] += steps

    def solve(times: dict[str, list[float]]) -> tuple[float, float, float]:
        """(attention, FFN, fixed cost) in ms."""
        t = {name: median(values) for name, values in times.items()}
        layer = (t["many"] - t["one"]) / (copies - 1)
        if layer <= 0:  # noise can make the difference meaningless; the average is always sane
            layer = t["many"] / copies
        fixed = max(0.0, t["one"] - layer)
        attn, ffn = max(t["attn"] - fixed, 0.001), max(t["ffn"] - fixed, 0.001)
        return layer * attn / (attn + ffn), layer * ffn / (attn + ffn), fixed

    attn_ms, ffn_ms, stage_ms = solve(decode)
    attn_prefill_ms, ffn_prefill_ms, _ = solve(prefill)
    return {
        "device": device.type,
        "attn_ms": attn_ms,
        "ffn_ms": ffn_ms,
        "attn_prefill_ms": attn_prefill_ms,
        "ffn_prefill_ms": ffn_prefill_ms,
        "stage_ms": stage_ms,
    }


def serve_worker(port: int) -> None:
    device = get_device()
    instructions: dict[str, Any] | None = None
    expected: set[tuple[int, str]] = set()  # weights this node must receive
    cache_layers: list[int] = []            # layers whose KV cache lives here
    arriving = torch.empty(0)               # the weight being received
    weights: dict[int, dict[str, torch.Tensor]] = {}
    # Map: conversation_id -> { layer_idx -> {"k": Tensor, "v": Tensor} }
    kv_caches: dict[int, dict[int, dict[str, torch.Tensor]]] = {}
    cache_lock = threading.Lock()

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", port))
        srv.listen(1)
        print(f"[Worker] Listening on 127.0.0.1:{port} (device={device})", flush=True)

        conn, _ = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        with conn:
            while True:
                try:
                    msg_type, payload = recv_message(conn)
                except (ConnectionError, OSError):
                    break

                if msg_type == MsgType.DISCONNECT:
                    break

                if msg_type == MsgType.ASSIGN_CHAIN:
                    try:
                        instructions = json.loads(payload.decode("utf-8"))
                        blocks = instructions["blocks"]
                        weights = {int(b["layer"]): {} for b in blocks}
                        expected = {(int(b["layer"]), w["name"]) for b in blocks
                                    for op in instructions["operations"][b["kind"]] for w in op["weights"]}
                        cache_layers = attention_layers(instructions)
                        with cache_lock:
                            kv_caches.clear()
                        first, last = blocks[0], blocks[-1]
                        reply = (f"loaded instructions for {len(blocks)} blocks: layer {first['layer']} "
                                 f"{first['kind']} .. layer {last['layer']} {last['kind']}").encode("utf-8")
                        send_message(conn, MsgType.ACK, reply)
                    except Exception as exc:
                        send_message(conn, MsgType.ERROR, str(exc).encode("utf-8"))

                elif msg_type == MsgType.BENCHMARK:
                    # Uses its own weights and caches: whatever is loaded stays as it is.
                    try:
                        req = json.loads(payload.decode("utf-8"))
                        result = benchmark_blocks(req["instructions"], device, int(req["prompt_tokens"]))
                        send_message(conn, MsgType.ACK, json.dumps(result).encode("utf-8"))
                    except Exception as exc:
                        send_message(conn, MsgType.ERROR, f"benchmark failed: {exc}".encode("utf-8"))

                elif msg_type == MsgType.LOAD_WEIGHTS:
                    try:
                        layer_idx, name, shape, first_row, rows = unpack_weight_rows(payload)
                        if instructions is None:
                            raise RuntimeError("LOAD_WEIGHTS before ASSIGN_CHAIN")
                        if (layer_idx, name) not in expected:
                            raise RuntimeError(f"h.{layer_idx}.{name} is not part of this node's blocks")
                        if first_row == 0:
                            arriving = torch.empty(shape, dtype=torch.float32)
                        arriving[first_row : first_row + len(rows)] = rows
                        if first_row + len(rows) == shape[0]:
                            weights[layer_idx][name] = arriving.to(device)
                        reply = (
                            f"unpacked h.{layer_idx}.{name} {list(shape)} on {device}"
                        ).encode("utf-8")
                        send_message(conn, MsgType.ACK, reply)
                    except Exception as exc:
                        send_message(conn, MsgType.ERROR, str(exc).encode("utf-8"))

                elif msg_type == MsgType.INFER_TASK:
                    # node.cpp sends replays here too: they are computed the same way.
                    try:
                        if instructions is None:
                            raise RuntimeError("No instructions loaded yet")
                        conv_id, start_pos, generation, x = unpack_activation_tensor(
                            payload, device
                        )
                        with cache_lock:
                            # The cache must hold exactly the tokens before start_pos.
                            #  * fewer -> state was lost (restart, cleared cache): refuse,
                            #    the output would be silently wrong.
                            #  * more  -> this step was already processed once (a resend
                            #    after a failure): cut back to start_pos and recompute.
                            #    This makes resending any step always safe (idempotent).
                            # A node with only FFN blocks has no cache, so nothing to
                            # check or cut: the same input always gives the same output.
                            conv_cache = kv_caches.setdefault(conv_id, {})
                            have = cached_length(conv_cache, cache_layers[0]) if cache_layers else start_pos
                            if have < start_pos:
                                raise RuntimeError(
                                    f"kv cache mismatch for conv {conv_id}: node has {have} "
                                    f"cached tokens, message expects {start_pos}"
                                )
                            if have > start_pos:
                                truncate_cache(conv_cache, start_pos)

                            def report_block() -> None:
                                if DEBUG_LAYER_DELAY_S > 0:
                                    time.sleep(DEBUG_LAYER_DELAY_S / 2)  # two blocks per layer
                                send_message(conn, MsgType.PROGRESS, b"")

                            out = run_assigned_blocks(
                                x,
                                weights,
                                instructions,
                                conv_kv_cache=conv_cache,
                                on_block_done=report_block,
                            )
                        send_message(
                            conn,
                            MsgType.TASK_COMPLETE,
                            pack_activation_tensor(conv_id, start_pos, generation, out),
                        )
                    except Exception as exc:
                        send_message(conn, MsgType.ERROR, str(exc).encode("utf-8"))

                elif msg_type == MsgType.CLEAR_CACHE:
                    try:
                        (conv_id,) = struct.unpack("!Q", payload[:8])
                        with cache_lock:
                            existed = kv_caches.pop(conv_id, None) is not None
                        msg = f"cleared kv_cache for conv_id={conv_id} (existed={existed})"
                        send_message(conn, MsgType.ACK, msg.encode("utf-8"))
                    except Exception as exc:
                        send_message(conn, MsgType.ERROR, str(exc).encode("utf-8"))

                else:
                    # node.cpp always waits for exactly one reply, so never stay silent.
                    send_message(
                        conn,
                        MsgType.ERROR,
                        f"worker: unsupported message type 0x{msg_type:02x}".encode("utf-8"),
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PyTorch compute worker for node.cpp.")
    parser.add_argument("--port", type=int, required=True, help="Localhost port to listen on")
    args = parser.parse_args()
    serve_worker(args.port)
