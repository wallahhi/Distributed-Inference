#pragma once

#include <arpa/inet.h>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <sys/socket.h>
#include <unistd.h>

#ifdef __APPLE__
#include <sys/types.h>
#endif

namespace dinf {

// Raise this whenever messages or their contents change, here and in
// orchestrator/controller.py. Computers running different versions are refused:
// an old node would silently ignore messages it doesn't know.
constexpr int kProtocolVersion = 4;

enum class MsgType : uint8_t {
  // Connection & Health (0x01 - 0x0F)
  CONNECT = 0x01,
  DISCONNECT = 0x02,
  HEARTBEAT_PING = 0x03,
  HEARTBEAT_PONG = 0x04,
  BANDWIDTH_PROBE = 0x05, // node -> node: any size; answered with an empty one

  // Node Registration & Limits (0x10 - 0x1F)
  HARDWARE_INFO = 0x10,
  UPDATE_LIMITS = 0x11,
  RESOURCE_EXHAUSTED = 0x12,

  // Model Setup (0x20 - 0x2F)
  ASSIGN_CHAIN = 0x20,
  LOAD_WEIGHTS = 0x21,
  JOIN_PEER = 0x22,
  BENCHMARK = 0x23,  // orch -> node: time one layer (JSON instructions); ACK carries JSON
  PROBE_LINK = 0x24, // orch -> node: "ip port latency|full"; ACK carries JSON
  SET_CHAIN = 0x25,  // Python -> orch: "2:6 1:4 3:2" (node:layers) or "2 1 3"

  // Inference Execution (0x30 - 0x3F)
  TASK_REQUEST = 0x30,
  INFER_TASK = 0x31,
  TASK_COMPLETE = 0x32,
  CLEAR_CACHE = 0x33,
  ALLOC_CONV_ID = 0x34,
  REPLAY_TASK = 0x35,     // rebuild a KV cache from a past input; stops at the first node with a cache
  REPLAY_FROM_LOG = 0x36, // orch -> node: send your log for a conversation to the next node
  CLUSTER_STATUS = 0x37,  // Python -> orch: live status of every node (JSON reply)
  PROGRESS = 0x38,        // worker -> node.cpp: one more layer finished

  // Node-to-Node Communication (0x40 - 0x4F)
  NODE_DATA = 0x40,
  NODE_ACK = 0x41,   // node's ACK, forwarded by orchestrator to Python
  NODE_ERROR = 0x42, // node's ERROR, forwarded by orchestrator to Python
  HOP_ACK = 0x43,    // node -> previous node: "received conv X up to token N"

  // Status & Errors (0xFE - 0xFF)
  ACK = 0xFE,
  ERROR = 0xFF,
};

inline std::string msg_type_name(MsgType type) {
  switch (type) {
  case MsgType::CONNECT:
    return "CONNECT";
  case MsgType::DISCONNECT:
    return "DISCONNECT";
  case MsgType::HEARTBEAT_PING:
    return "HEARTBEAT_PING";
  case MsgType::HEARTBEAT_PONG:
    return "HEARTBEAT_PONG";
  case MsgType::BANDWIDTH_PROBE:
    return "BANDWIDTH_PROBE";
  case MsgType::HARDWARE_INFO:
    return "HARDWARE_INFO";
  case MsgType::UPDATE_LIMITS:
    return "UPDATE_LIMITS";
  case MsgType::RESOURCE_EXHAUSTED:
    return "RESOURCE_EXHAUSTED";
  case MsgType::ASSIGN_CHAIN:
    return "ASSIGN_CHAIN";
  case MsgType::LOAD_WEIGHTS:
    return "LOAD_WEIGHTS";
  case MsgType::JOIN_PEER:
    return "JOIN_PEER";
  case MsgType::BENCHMARK:
    return "BENCHMARK";
  case MsgType::PROBE_LINK:
    return "PROBE_LINK";
  case MsgType::SET_CHAIN:
    return "SET_CHAIN";
  case MsgType::TASK_REQUEST:
    return "TASK_REQUEST";
  case MsgType::INFER_TASK:
    return "INFER_TASK";
  case MsgType::TASK_COMPLETE:
    return "TASK_COMPLETE";
  case MsgType::CLEAR_CACHE:
    return "CLEAR_CACHE";
  case MsgType::ALLOC_CONV_ID:
    return "ALLOC_CONV_ID";
  case MsgType::REPLAY_TASK:
    return "REPLAY_TASK";
  case MsgType::REPLAY_FROM_LOG:
    return "REPLAY_FROM_LOG";
  case MsgType::CLUSTER_STATUS:
    return "CLUSTER_STATUS";
  case MsgType::PROGRESS:
    return "PROGRESS";
  case MsgType::NODE_DATA:
    return "NODE_DATA";
  case MsgType::NODE_ACK:
    return "NODE_ACK";
  case MsgType::NODE_ERROR:
    return "NODE_ERROR";
  case MsgType::HOP_ACK:
    return "HOP_ACK";
  case MsgType::ACK:
    return "ACK";
  case MsgType::ERROR:
    return "ERROR";
  default:
    return "UNKNOWN(" + std::to_string(static_cast<uint8_t>(type)) + ")";
  }
}

inline bool is_binary_payload(MsgType type) {
  switch (type) {
  case MsgType::LOAD_WEIGHTS:
  case MsgType::INFER_TASK:
  case MsgType::TASK_COMPLETE:
  case MsgType::BANDWIDTH_PROBE:
  case MsgType::NODE_DATA:
  case MsgType::REPLAY_TASK:
  case MsgType::REPLAY_FROM_LOG:
  case MsgType::HOP_ACK:
  case MsgType::PROGRESS:
    return true;
  default:
    return false;
  }
}

#pragma pack(push, 1)
struct FrameHeader {
  uint8_t msg_type;
  uint32_t payload_len;
};
#pragma pack(pop)

static_assert(sizeof(FrameHeader) == 5, "FrameHeader must be exactly 5 bytes");

// Send exactly `len` bytes over TCP, handling partial writes.
inline bool send_all(int fd, const void *data, size_t len) {
  const auto *ptr = static_cast<const uint8_t *>(data);
  size_t total_sent = 0;

  while (total_sent < len) {
#ifdef __APPLE__
    int flags = 0;
#else
    int flags = MSG_NOSIGNAL;
#endif
    ssize_t sent = send(fd, ptr + total_sent, len - total_sent, flags);
    if (sent <= 0) {
      return false;
    }
    total_sent += static_cast<size_t>(sent);
  }
  return true;
}

// Receive exactly `len` bytes from TCP, handling partial reads.
inline bool recv_all(int fd, void *data, size_t len) {
  auto *ptr = static_cast<uint8_t *>(data);
  size_t total_recvd = 0;

  while (total_recvd < len) {
    ssize_t recvd = recv(fd, ptr + total_recvd, len - total_recvd, 0);
    if (recvd <= 0) {
      return false;
    }
    total_recvd += static_cast<size_t>(recvd);
  }
  return true;
}

// ---- Big-endian helpers for binary payloads --------------------------------
inline uint64_t read_be64(const std::string &s, size_t off) {
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) {
    v = (v << 8) | static_cast<uint8_t>(s[off + i]);
  }
  return v;
}

inline uint32_t read_be32(const std::string &s, size_t off) {
  uint32_t v = 0;
  for (int i = 0; i < 4; ++i) {
    v = (v << 8) | static_cast<uint8_t>(s[off + i]);
  }
  return v;
}

inline void write_be32(std::string &s, size_t off, uint32_t v) {
  for (int i = 0; i < 4; ++i) {
    s[off + i] = static_cast<char>((v >> (24 - 8 * i)) & 0xFF);
  }
}

inline std::string be64(uint64_t v) {
  std::string out(8, '\0');
  for (int i = 0; i < 8; ++i) {
    out[i] = static_cast<char>((v >> (56 - 8 * i)) & 0xFF);
  }
  return out;
}

inline std::string be32(uint32_t v) {
  std::string out(4, '\0');
  write_be32(out, 0, v);
  return out;
}

// Activation payload header (INFER_TASK, REPLAY_TASK, TASK_COMPLETE):
//   [conv_id u64][start_pos u32][generation u32][ndim u8][shape u32 * ndim][float32 data]
// Shape is [batch, tokens, hidden], so `tokens` = shape[1].
constexpr size_t ACT_GEN_OFFSET = 12;

struct ActHeader {
  bool ok = false;
  uint64_t conv_id = 0;
  uint32_t start_pos = 0;
  uint32_t generation = 0;
  uint32_t tokens = 0;
};

inline ActHeader parse_activation_header(const std::string &p) {
  ActHeader h;
  if (p.size() < 17) {
    return h;
  }
  h.conv_id = read_be64(p, 0);
  h.start_pos = read_be32(p, 8);
  h.generation = read_be32(p, ACT_GEN_OFFSET);
  uint8_t ndim = static_cast<uint8_t>(p[16]);
  if (ndim < 2 || p.size() < 17 + 4u * ndim) {
    return h;
  }
  h.tokens = read_be32(p, 17 + 4); // shape[1]
  h.ok = true;
  return h;
}

// Frame format: [1-byte MsgType] + [4-byte payload size] + [payload bytes]
inline bool send_message(int fd, MsgType type, const std::string &payload) {
  FrameHeader hdr{};
  hdr.msg_type = static_cast<uint8_t>(type);
  hdr.payload_len = htonl(static_cast<uint32_t>(payload.size()));

  if (!send_all(fd, &hdr, sizeof(hdr))) {
    return false;
  }
  if (!payload.empty() && !send_all(fd, payload.data(), payload.size())) {
    return false;
  }
  return true;
}

inline bool recv_message(int fd, MsgType &type, std::string &payload) {
  FrameHeader hdr{};
  if (!recv_all(fd, &hdr, sizeof(hdr))) {
    return false;
  }

  type = static_cast<MsgType>(hdr.msg_type);
  uint32_t len = ntohl(hdr.payload_len);

  // Guard against corrupted/huge sizes (64 MB max)
  if (len > 64 * 1024 * 1024) {
    std::cerr << "Payload too large: " << len << " bytes\n";
    return false;
  }

  payload.resize(len);
  if (len > 0 && !recv_all(fd, &payload[0], len)) {
    return false;
  }
  return true;
}

// Which Python runs our helper scripts and the PyTorch worker: $DINF_PYTHON,
// then the active virtualenv, then Anaconda's default path, then python3.
inline std::string find_python_bin() {
  if (const char *py = std::getenv("DINF_PYTHON")) {
    if (*py) {
      return py;
    }
  }
  if (const char *venv = std::getenv("VIRTUAL_ENV")) {
    const std::string py = std::string(venv) + "/bin/python3";
    if (access(py.c_str(), X_OK) == 0) {
      return py;
    }
  }
  if (access("/opt/anaconda3/bin/python3", X_OK) == 0) {
    return "/opt/anaconda3/bin/python3";
  }
  return "python3";
}

} // namespace dinf
