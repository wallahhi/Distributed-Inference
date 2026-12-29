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

from operations import get_device, run_assigned_layers, run_layer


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


def unpack_weight_tensor(
    payload: bytes, device: torch.device
) -> Tuple[int, str, torch.Tensor]:
    """Unpack [layer_idx(i32)][name_len(u16)][ndim(u8)][shape(u32*ndim)][name][float32 bytes]."""
    layer_idx, name_len, ndim = struct.unpack("!iHB", payload[:7])
    offset = 7
    shape = struct.unpack(f"!{ndim}I", payload[offset : offset + 4 * ndim])
    offset += 4 * ndim
    name = payload[offset : offset + name_len].decode("utf-8")
    offset += name_len

    raw_floats = bytearray(payload[offset:])
    tensor = torch.frombuffer(raw_floats, dtype=torch.float32).reshape(shape).to(device)
    return layer_idx, name, tensor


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


def benchmark_layer(
    instructions: dict[str, Any], device: torch.device, prompt_tokens: int, max_layers: int = 4
) -> dict[str, Any]:
    """Time this node the way a real step uses it, with random weights.

    A step costs stage_ms + layers * decode_ms, so steps with 1 layer and with
    `max_layers` layers are timed, and the two numbers follow from the difference.
      decode_ms:  one layer, one new token, `prompt_tokens` already in the KV cache
      stage_ms:   fixed cost of a node: unpacking, waking up, GPU sync, packing
      prefill_ms: one layer, a whole prompt of `prompt_tokens`
    """
    operations = instructions["operations"]
    width = int(instructions["n_embd"])
    # Every layer gets its own weights: reusing one set would keep it in the CPU
    # cache and look faster than a real model.
    weights = [
        {w["name"]: torch.randn(w["shape"], device=device) * 0.02
         for step in operations for w in step["weights"]}
        for _ in range(max_layers)
    ]

    def timed_step(tokens: int, caches: list[dict[str, torch.Tensor]]) -> float:
        packet = pack_activation_tensor(0, 0, 0, torch.randn(1, tokens, width))
        time.sleep(0.01)  # a real node waits for the others between two steps
        start = time.perf_counter()
        x = unpack_activation_tensor(packet, device)[3]
        for layer_weights, cache in zip(weights, caches):
            x = run_layer(x, layer_weights, operations, cache)
            if DEBUG_LAYER_DELAY_S > 0:
                time.sleep(DEBUG_LAYER_DELAY_S)
        pack_activation_tensor(0, 0, 0, x)  # copies to the CPU, so it waits for a GPU to finish
        return (time.perf_counter() - start) * 1000

    def median(values: list[float]) -> float:
        return sorted(values)[len(values) // 2]

    decode: dict[int, list[float]] = {1: [], max_layers: []}
    prefill: dict[int, list[float]] = {1: [], max_layers: []}
    for round_ in range(5):
        for layers in decode:
            caches: list[dict[str, torch.Tensor]] = [{} for _ in range(layers)]
            first = timed_step(prompt_tokens, caches)
            steps = [timed_step(1, caches) for _ in range(6)]
            if round_ > 0:  # round 0 is warm-up
                prefill[layers].append(first)
                decode[layers] += steps

    def per_layer(times: dict[int, list[float]]) -> float:
        few, many = median(times[1]), median(times[max_layers])
        # Noise can make the difference meaningless; the average is always sane.
        slope = (many - few) / (max_layers - 1)
        return slope if slope > 0 else many / max_layers

    decode_ms = per_layer(decode)
    return {
        "device": device.type,
        "decode_ms": decode_ms,
        "stage_ms": max(0.0, median(decode[1]) - decode_ms),
        "prefill_ms": per_layer(prefill),
    }


def serve_worker(port: int) -> None:
    device = get_device()
    instructions: dict[str, Any] | None = None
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
                        ls = instructions["layer_start"]
                        le = instructions["layer_end"]
                        weights = {i: {} for i in range(int(ls), int(le) + 1)}
                        with cache_lock:
                            kv_caches.clear()
                        reply = f"loaded instructions for layers {ls}..{le}".encode("utf-8")
                        send_message(conn, MsgType.ACK, reply)
                    except Exception as exc:
                        send_message(conn, MsgType.ERROR, str(exc).encode("utf-8"))

                elif msg_type == MsgType.BENCHMARK:
                    # Uses its own weights and caches: whatever is loaded stays as it is.
                    try:
                        req = json.loads(payload.decode("utf-8"))
                        result = benchmark_layer(req["instructions"], device, int(req["prompt_tokens"]))
                        send_message(conn, MsgType.ACK, json.dumps(result).encode("utf-8"))
                    except Exception as exc:
                        send_message(conn, MsgType.ERROR, f"benchmark failed: {exc}".encode("utf-8"))

                elif msg_type == MsgType.LOAD_WEIGHTS:
                    try:
                        layer_idx, name, tensor = unpack_weight_tensor(payload, device)
                        if instructions is None:
                            raise RuntimeError("LOAD_WEIGHTS before ASSIGN_CHAIN")
                        if layer_idx not in weights:
                            raise RuntimeError(
                                f"layer {layer_idx} is outside assigned range "
                                f"{instructions['layer_start']}..{instructions['layer_end']}"
                            )
                        weights[layer_idx][name] = tensor
                        reply = (
                            f"unpacked h.{layer_idx}.{name} {list(tensor.shape)} on {device}"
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
                            first_layer = int(instructions["layer_start"])
                            conv_cache = kv_caches.setdefault(conv_id, {})
                            have = cached_length(conv_cache, first_layer)
                            if have < start_pos:
                                raise RuntimeError(
                                    f"kv cache mismatch for conv {conv_id}: node has {have} "
                                    f"cached tokens, message expects {start_pos}"
                                )
                            if have > start_pos:
                                truncate_cache(conv_cache, start_pos)

                            def report_layer(_layer_idx: int) -> None:
                                if DEBUG_LAYER_DELAY_S > 0:
                                    time.sleep(DEBUG_LAYER_DELAY_S)
                                send_message(conn, MsgType.PROGRESS, b"")

                            out = run_assigned_layers(
                                x,
                                weights,
                                instructions,
                                conv_kv_cache=conv_cache,
                                on_layer_done=report_layer,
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
