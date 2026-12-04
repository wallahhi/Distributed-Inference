"""Persistent PyTorch compute worker for a node, driven by node.cpp over localhost TCP."""

import argparse
import json
import socket
import struct
from enum import IntEnum
from typing import Any, Tuple

import torch

from operations import get_device, run_assigned_layers


class MsgType(IntEnum):
    DISCONNECT = 0x02
    ASSIGN_CHAIN = 0x20
    LOAD_WEIGHTS = 0x21
    INFER_TASK = 0x31
    TASK_COMPLETE = 0x32
    ACK = 0xFE
    ERROR = 0xFF


HEADER_FMT = "!BI"
HEADER_SIZE = struct.calcsize(HEADER_FMT)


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

    # Copy slice into a writable bytearray so torch.frombuffer has no warning
    raw_floats = bytearray(payload[offset:])
    tensor = torch.frombuffer(raw_floats, dtype=torch.float32).reshape(shape).to(device)
    return layer_idx, name, tensor


def unpack_activation_tensor(payload: bytes, device: torch.device) -> torch.Tensor:
    """Unpack [ndim(u8)][shape(u32*ndim)][float32 bytes]."""
    (ndim,) = struct.unpack("!B", payload[:1])
    offset = 1
    shape = struct.unpack(f"!{ndim}I", payload[offset : offset + 4 * ndim])
    offset += 4 * ndim
    raw_floats = bytearray(payload[offset:])
    return torch.frombuffer(raw_floats, dtype=torch.float32).reshape(shape).to(device)


def pack_activation_tensor(tensor: torch.Tensor) -> bytes:
    t = tensor.detach().to(dtype=torch.float32, device="cpu").contiguous()
    shape = list(t.shape)
    hdr = struct.pack(f"!B{len(shape)}I", len(shape), *shape)
    return hdr + t.numpy().tobytes()


def serve_worker(port: int) -> None:
    device = get_device()
    instructions: dict[str, Any] | None = None
    weights: dict[int, dict[str, torch.Tensor]] = {}

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", port))
        srv.listen(1)
        print(f"[Worker] Listening on 127.0.0.1:{port} (device={device})", flush=True)

        conn, _ = srv.accept()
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
                        reply = f"loaded instructions for layers {ls}..{le}".encode("utf-8")
                        send_message(conn, MsgType.ACK, reply)
                    except Exception as exc:
                        send_message(conn, MsgType.ERROR, str(exc).encode("utf-8"))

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
                    try:
                        if instructions is None:
                            raise RuntimeError("No instructions loaded yet")
                        x = unpack_activation_tensor(payload, device)
                        out = run_assigned_layers(x, weights, instructions)
                        send_message(conn, MsgType.TASK_COMPLETE, pack_activation_tensor(out))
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

