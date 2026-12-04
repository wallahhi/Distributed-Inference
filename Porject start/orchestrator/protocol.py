import socket
import struct
from enum import IntEnum
from typing import Tuple

MAGIC = 0x44494E46  # "DINF"
HEADER_FORMAT = "!IBI"  # uint32 magic, uint8 type, uint32 payload_len (9 bytes)
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)


class MsgType(IntEnum):
    PING = 1
    PONG = 2
    ASSIGN_CONFIG = 3
    CONFIG_ACK = 4
    INFER_TASK = 5
    INFER_RESULT = 6
    ERROR = 7


def recv_exact(sock: socket.socket, n: int) -> bytes:
    """Read exactly n bytes from a TCP socket, or raise ConnectionError."""
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("Socket closed while reading")
        buf.extend(chunk)
    return bytes(buf)


def send_message(sock: socket.socket, msg_type: MsgType, payload: bytes = b"") -> None:
    """Frame and send a DINF message over TCP."""
    header = struct.pack(HEADER_FORMAT, MAGIC, int(msg_type), len(payload))
    sock.sendall(header + payload)


def recv_message(sock: socket.socket) -> Tuple[MsgType, bytes]:
    """Receive and unframe a DINF message from TCP."""
    raw_hdr = recv_exact(sock, HEADER_SIZE)
    magic, raw_type, payload_len = struct.unpack(HEADER_FORMAT, raw_hdr)
    if magic != MAGIC:
        raise ValueError(f"Invalid magic header: {hex(magic)}")
    if payload_len > 64 * 1024 * 1024:
        raise ValueError(f"Payload too large: {payload_len} bytes")
    payload = recv_exact(sock, payload_len) if payload_len > 0 else b""
    return MsgType(raw_type), payload

