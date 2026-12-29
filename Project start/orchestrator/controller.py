"""Python Orchestrator control client talking to orchestrator.cpp on 127.0.0.1:8079."""

import argparse
import json
import re
import select
import socket
import struct
import time
from enum import IntEnum
from typing import Any, Callable, Iterator, Mapping, Tuple

import torch

from instructions import block_weights, layer_instructions
from use_model import current_spec


class MsgType(IntEnum):
    CONNECT = 0x01
    DISCONNECT = 0x02
    HEARTBEAT_PING = 0x03
    HEARTBEAT_PONG = 0x04
    BANDWIDTH_PROBE = 0x05
    HARDWARE_INFO = 0x10
    UPDATE_LIMITS = 0x11
    RESOURCE_EXHAUSTED = 0x12
    ASSIGN_CHAIN = 0x20
    LOAD_WEIGHTS = 0x21
    JOIN_PEER = 0x22
    BENCHMARK = 0x23
    PROBE_LINK = 0x24
    SET_CHAIN = 0x25
    TASK_REQUEST = 0x30
    INFER_TASK = 0x31
    TASK_COMPLETE = 0x32
    CLEAR_CACHE = 0x33
    ALLOC_CONV_ID = 0x34
    REPLAY_TASK = 0x35
    REPLAY_FROM_LOG = 0x36
    CLUSTER_STATUS = 0x37
    PROGRESS = 0x38
    NODE_DATA = 0x40
    NODE_ACK = 0x41    # node's ACK, forwarded by orchestrator.cpp
    NODE_ERROR = 0x42  # node's ERROR, forwarded by orchestrator.cpp
    HOP_ACK = 0x43
    ACK = 0xFE
    ERROR = 0xFF


# Must match kProtocolVersion in network/protocol.hpp.
PROTOCOL_VERSION = 4

HEADER_FMT = "!BI"  # 1-byte MsgType + 4-byte payload_len (matches protocol.hpp)
HEADER_SIZE = struct.calcsize(HEADER_FMT)


def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("Control socket closed")
        buf.extend(chunk)
    return bytes(buf)


class NodeError(RuntimeError):
    """A node reported an error (forwarded by orchestrator.cpp as NODE_ERROR)."""

    @property
    def node_id(self) -> int | None:
        return node_id_of(str(self))


_NODE_TAG = re.compile(r"^\[node (\d+)\]")


def node_id_of(message: str) -> int | None:
    """Node ID from a forwarded message such as '[node 3] ...'."""
    m = _NODE_TAG.match(message)
    return int(m.group(1)) if m else None


def _read_frame(sock: socket.socket) -> Tuple[MsgType, bytes]:
    raw_hdr = recv_exact(sock, HEADER_SIZE)
    reply_type_raw, reply_len = struct.unpack(HEADER_FMT, raw_hdr)
    payload = recv_exact(sock, reply_len) if reply_len > 0 else b""
    try:
        return MsgType(reply_type_raw), payload
    except ValueError:
        raise RuntimeError(f"Unknown message type 0x{reply_type_raw:02x} from orchestrator")


class OrchestratorClient:
    """Control connection to orchestrator.cpp (127.0.0.1:8079).

    Two kinds of messages arrive on this socket:
      * Direct replies (ACK / ERROR / CLUSTER_STATUS / ALLOC_CONV_ID) from
        orchestrator.cpp to each command we send.
      * Asynchronous node events forwarded by orchestrator.cpp:
          NODE_ACK      -> a node confirmed a command (self.node_acks)
          NODE_ERROR    -> a node failed, disconnected or lost its heartbeat (self.node_errors)
          TASK_COMPLETE -> final hidden state from the last node (self.completions)
    Every command sent to a node produces exactly one NODE_ACK or NODE_ERROR.
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 8079, wait_timeout: float = 300.0) -> None:
        self.host = host
        self.port = port
        self.wait_timeout = wait_timeout
        self.sock: socket.socket | None = None
        self.node_acks: list[str] = []
        self.node_errors: list[str] = []
        self.completions: list[bytes] = []

    def __enter__(self) -> "OrchestratorClient":
        self.sock = socket.create_connection((self.host, self.port), timeout=30)
        self.sock.settimeout(self.wait_timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return self

    def __exit__(self, *args: object) -> None:
        if self.sock:
            self.sock.close()
            self.sock = None

    def _stash_event(self, msg_type: MsgType, payload: bytes) -> bool:
        """Store async node events. Returns True if the message was an event."""
        if msg_type == MsgType.NODE_ACK:
            self.node_acks.append(payload.decode("utf-8", errors="replace"))
            return True
        if msg_type == MsgType.TASK_COMPLETE:
            self.completions.append(payload)
            return True
        if msg_type == MsgType.NODE_ERROR:
            self.node_errors.append(payload.decode("utf-8", errors="replace"))
            return True
        return False

    def _raise_node_error(self) -> None:
        if self.node_errors:
            raise NodeError(self.node_errors.pop(0))

    def _read_reply(self) -> Tuple[MsgType, bytes]:
        """Next direct reply, stashing any events that arrive before it."""
        assert self.sock is not None
        while True:
            reply_type, reply = _read_frame(self.sock)
            if not self._stash_event(reply_type, reply):
                return reply_type, reply

    def _send_command(self, node_id: int, msg_type: MsgType, payload: bytes) -> Tuple[MsgType, str]:
        """Send [target_node_id (4B)] + [payload]; return orchestrator.cpp's direct reply."""
        assert self.sock is not None
        framed_payload = struct.pack("!i", node_id) + payload
        header = struct.pack(HEADER_FMT, int(msg_type), len(framed_payload))
        self.sock.sendall(header + framed_payload)
        reply_type, reply = self._read_reply()
        return reply_type, reply.decode("utf-8", errors="replace")

    def send_json(self, node_id: int, data: dict, msg_type: MsgType) -> Tuple[MsgType, str]:
        return self._send_command(node_id, msg_type, json.dumps(data).encode("utf-8"))

    def send_bytes(self, node_id: int, raw: bytes, msg_type: MsgType) -> Tuple[MsgType, str]:
        return self._send_command(node_id, msg_type, raw)

    def allocate_conv_id(self) -> int:
        """Request a unique 64-bit conversation ID from orchestrator.cpp."""
        assert self.sock is not None
        self.sock.sendall(struct.pack(HEADER_FMT, int(MsgType.ALLOC_CONV_ID), 0))
        reply_type, reply = self._read_reply()
        if reply_type != MsgType.ALLOC_CONV_ID or len(reply) != 8:
            raise RuntimeError(f"Failed to allocate conv_id: {reply_type.name}")
        return int(struct.unpack("!Q", reply)[0])

    def cluster_status(self) -> dict[str, Any]:
        """Live view of every connected node: liveness plus its last heartbeat status."""
        assert self.sock is not None
        self.sock.sendall(struct.pack(HEADER_FMT, int(MsgType.CLUSTER_STATUS), 0))
        reply_type, reply = self._read_reply()
        if reply_type != MsgType.CLUSTER_STATUS:
            raise RuntimeError(reply.decode("utf-8", errors="replace") if reply_type == MsgType.ERROR
                               else f"Unexpected reply to CLUSTER_STATUS: {reply_type.name}")
        status = json.loads(reply.decode("utf-8"))
        if status.get("protocol") != PROTOCOL_VERSION:
            raise RuntimeError("the running orchestrator is a different version from these Python files: "
                               "recompile network/orchestrator.cpp and restart it")
        return status

    def set_chain(self, text: str) -> None:
        """Same as typing `chain <text>` in the orchestrator terminal."""
        assert self.sock is not None
        payload = text.encode("utf-8")
        self.sock.sendall(struct.pack(HEADER_FMT, int(MsgType.SET_CHAIN), len(payload)) + payload)
        reply_type, reply = self._read_reply()
        if reply_type != MsgType.ACK:
            raise RuntimeError(reply.decode("utf-8", errors="replace"))

    def ask_node(self, node_id: int, payload: bytes, msg_type: MsgType, timeout: float) -> dict[str, Any]:
        """Send one command to a node and return the JSON in its ACK. Raises NodeError if it fails."""
        rtype, rmsg = self._send_command(node_id, msg_type, payload)
        if rtype != MsgType.ACK:
            raise NodeError(f"[node {node_id}] {rmsg}")
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            for events in (self.node_acks, self.node_errors):
                mine = next((e for e in events if node_id_of(e) == node_id), None)
                if mine is not None:
                    events.remove(mine)
                    if events is self.node_errors:
                        raise NodeError(mine)
                    return json.loads(_NODE_TAG.sub("", mine))
            self.poll(0.1)
        raise NodeError(f"[node {node_id}] no answer to {msg_type.name} within {timeout:.0f}s")

    def poll(self, timeout: float) -> None:
        """Wait up to `timeout` seconds for one incoming event and stash it."""
        assert self.sock is not None
        ready, _, _ = select.select([self.sock], [], [], timeout)
        if ready:
            msg_type, payload = _read_frame(self.sock)
            if not self._stash_event(msg_type, payload):
                print(f"[Client] Ignoring unexpected {msg_type.name}")

    def wait_for_node_acks(self, expected_count: int) -> list[str]:
        """Block until `expected_count` node ACKs have arrived; raise on any node error."""
        assert self.sock is not None
        while len(self.node_acks) < expected_count:
            self._raise_node_error()
            msg_type, payload = _read_frame(self.sock)
            if not self._stash_event(msg_type, payload):
                raise RuntimeError(
                    f"Unexpected {msg_type.name} while waiting for node ACKs: "
                    f"{payload.decode('utf-8', errors='replace')}"
                )
        self._raise_node_error()
        confirmed = self.node_acks[:expected_count]
        del self.node_acks[:expected_count]
        return confirmed

    def wait_acks_from(
        self,
        expected: dict[int, int],
        timeout: float = 120.0,
        ignore_error: Callable[[str], bool] | None = None,
    ) -> None:
        """Wait for a number of ACKs from each node; raise NodeError on any error
        except those `ignore_error` says are leftovers from an earlier failure.

        `timeout` is the longest wait for the *next* ACK, not for all of them:
        sending a model over slow Wi-Fi can take minutes and still be fine."""
        remaining = {nid: n for nid, n in expected.items() if n > 0}
        deadline = time.monotonic() + timeout
        while remaining:
            while self.node_errors:
                err = self.node_errors.pop(0)
                if ignore_error is not None and ignore_error(err):
                    print(f"[Client] Ignoring leftover error: {err}")
                    continue
                raise NodeError(err)
            while self.node_acks:
                nid = node_id_of(self.node_acks.pop(0))
                deadline = time.monotonic() + timeout
                if nid in remaining:
                    remaining[nid] -= 1
                    if remaining[nid] == 0:
                        del remaining[nid]
            if not remaining:
                break
            if time.monotonic() > deadline:
                raise TimeoutError(f"Timed out waiting for ACKs from nodes {sorted(remaining)}")
            self.poll(0.1)

    def wait_task_complete(self) -> bytes:
        """Block until the last node returns TASK_COMPLETE; raise on any node error."""
        assert self.sock is not None
        while not self.completions:
            self._raise_node_error()
            msg_type, payload = _read_frame(self.sock)
            if not self._stash_event(msg_type, payload):
                raise RuntimeError(
                    f"Unexpected {msg_type.name} while waiting for TASK_COMPLETE: "
                    f"{payload.decode('utf-8', errors='replace')}"
                )
        return self.completions.pop(0)


MAX_WEIGHT_BYTES = 32 * 1024 * 1024  # per message; larger weights go in several (the frame limit is 64 MB)
MAX_IN_FLIGHT = 8                    # weight messages a node hasn't confirmed yet


def pack_weight(layer_idx: int, name: str, tensor: torch.Tensor) -> Iterator[bytes]:
    """Pack a weight, in its stored precision, as one or more messages:
    [layer(i32)][name_len(u16)][ndim(u8)][dtype(u8)][first_row(u32)][full shape(u32*ndim)][name][data]."""
    dtype = {torch.bfloat16: 1, torch.float16: 2}.get(tensor.dtype, 0)
    t = (tensor if dtype else tensor.to(torch.float32)).detach().cpu().contiguous()
    name_bytes, shape = name.encode("utf-8"), list(t.shape)
    rows_per_message = max(1, MAX_WEIGHT_BYTES * shape[0] // (t.numel() * t.element_size()))
    for first in range(0, shape[0], rows_per_message):
        rows = t[first : first + rows_per_message]
        data = rows.view(torch.int16) if dtype else rows  # numpy has no bfloat16; the bytes are what counts
        yield (struct.pack(f"!iHBBI{len(shape)}I", layer_idx, len(name_bytes), len(shape), dtype, first, *shape)
               + name_bytes + data.numpy().tobytes())


def send_weights_for_node(
    client: OrchestratorClient,
    node_id: int,
    instructions: dict[str, Any],
    weights: Mapping[str, torch.Tensor],
    layer_prefix: str,
) -> int:
    """Send the weights of this node's blocks, in the order they are used.
    Returns the number of messages, each of which the node will confirm."""
    sent = 0

    def confirmed() -> int:
        return sum(node_id_of(a) == node_id for a in client.node_acks)

    before = confirmed()
    for layer_idx, w in block_weights(instructions):
        tensor = weights[layer_prefix.format(layer=layer_idx) + w["name"]]
        if list(tensor.shape) != list(w["shape"]):
            raise ValueError(f"Shape mismatch for layer {layer_idx} {w['name']}: "
                             f"expected {w['shape']}, got {list(tensor.shape)}")
        for packet in pack_weight(layer_idx, w["name"], tensor):
            # Don't get far ahead of the node, or the whole model would pile up
            # in the orchestrator's queue. If the node fails, stop waiting: the
            # caller sees its error when it collects the ACKs.
            waiting_since = time.monotonic()
            while (sent - (confirmed() - before) >= MAX_IN_FLIGHT and not client.node_errors
                   and time.monotonic() - waiting_since < 120):
                client.poll(0.5)
            rtype, rmsg = client.send_bytes(node_id, packet, MsgType.LOAD_WEIGHTS)
            if rtype != MsgType.ACK:
                raise NodeError(f"[node {node_id}] weights refused: {rmsg}")
            sent += 1
    return sent


def random_weights(instructions: dict[str, Any], layer_prefix: str) -> dict[str, torch.Tensor]:
    """Random float32 weights for testing without downloading a model."""
    return {layer_prefix.format(layer=layer) + w["name"]: torch.randn(w["shape"], dtype=torch.float32) * 0.02
            for layer, w in block_weights(instructions)}


def pack_activation_tensor(
    tensor: torch.Tensor, conv_id: int = 1, start_pos: int = 0, generation: int = 0
) -> bytes:
    """Pack an activation tensor as
    [conv_id(u64)][start_pos(u32)][generation(u32)][ndim(u8)][shape(u32*ndim)][float32 bytes].

    start_pos  = position of the first token in this tensor = number of tokens each
                 node must already have in its KV cache for this conversation.
    generation = the chain version; nodes drop activations from an older one.
    """
    t = tensor.detach().to(dtype=torch.float32, device="cpu").contiguous()
    shape = list(t.shape)
    hdr = struct.pack(f"!QIIB{len(shape)}I", conv_id, start_pos, generation, len(shape), *shape)
    return hdr + t.numpy().tobytes()


def unpack_activation_tensor(payload: bytes) -> tuple[int, int, int, torch.Tensor]:
    """Inverse of pack_activation_tensor: (conv_id, start_pos, generation, tensor)."""
    conv_id, start_pos, generation, ndim = struct.unpack("!QIIB", payload[:17])
    offset = 17
    shape = struct.unpack(f"!{ndim}I", payload[offset : offset + 4 * ndim])
    offset += 4 * ndim
    raw_floats = bytearray(payload[offset:])
    tensor = torch.frombuffer(raw_floats, dtype=torch.float32).reshape(shape)
    return conv_id, start_pos, generation, tensor


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Send commands and weights from Python to C++ orchestrator.")
    parser.add_argument("node_id", type=int, help="Target node_id in cluster")
    parser.add_argument("layer_start", type=int, help="First layer index (e.g. 0)")
    parser.add_argument("layer_end", type=int, help="Last layer index (e.g. 3)")
    parser.add_argument(
        "--with-weights",
        action="store_true",
        help="Also send random weights for the assigned layers.",
    )
    parser.add_argument(
        "--next-ip",
        default="",
        help="Optional next-hop peer IP to send via JOIN_PEER.",
    )
    parser.add_argument(
        "--next-port",
        type=int,
        default=0,
        help="Optional next-hop peer port to send via JOIN_PEER.",
    )
    parser.add_argument(
        "--infer-test",
        action="store_true",
        help="Send a sample (1, 4, 768) INFER_TASK tensor after setup.",
    )
    args = parser.parse_args()

    spec, _ = current_spec()
    inst = layer_instructions(spec, args.layer_start, args.layer_end)
    with OrchestratorClient() as client:
        if args.next_ip and args.next_port > 0:
            rtype, rmsg = client.send_bytes(
                args.node_id,
                f"{args.next_ip} {args.next_port}".encode("utf-8"),
                MsgType.JOIN_PEER,
            )
            print(f"Join peer [{rtype.name}]: {rmsg}")
        rtype, rmsg = client.send_json(args.node_id, inst, MsgType.ASSIGN_CHAIN)
        print(f"Control reply [{rtype.name}]: {rmsg}")
        if args.with_weights:
            sd = random_weights(inst, spec.layer_prefix)
            count = send_weights_for_node(client, args.node_id, inst, sd, spec.layer_prefix)
            print(f"Sent {count} weight tensors for layers {args.layer_start}..{args.layer_end} to node {args.node_id}")
        if args.infer_test:
            x = torch.randn(1, 4, spec.width, dtype=torch.float32)
            rtype, rmsg = client.send_bytes(args.node_id, pack_activation_tensor(x), MsgType.INFER_TASK)
            print(f"Infer dispatch [{rtype.name}]: {rmsg}")

