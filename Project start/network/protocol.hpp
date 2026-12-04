#pragma once

#include <arpa/inet.h>
#include <cstdint>
#include <iostream>
#include <string>
#include <sys/socket.h>

#ifdef __APPLE__
#include <sys/types.h>
#endif

namespace dinf {

enum class MsgType : uint8_t {
  // Connection & Health (0x01 - 0x0F)
  CONNECT = 0x01,
  DISCONNECT = 0x02,
  HEARTBEAT_PING = 0x03,
  HEARTBEAT_PONG = 0x04,
  BANDWIDTH_PROBE = 0x05,

  // Node Registration & Limits (0x10 - 0x1F)
  HARDWARE_INFO = 0x10,
  UPDATE_LIMITS = 0x11,
  RESOURCE_EXHAUSTED = 0x12,

  // Model Setup (0x20 - 0x2F)
  ASSIGN_CHAIN = 0x20,
  LOAD_WEIGHTS = 0x21,
  JOIN_PEER = 0x22,

  // Inference Execution (0x30 - 0x3F)
  TASK_REQUEST = 0x30,
  INFER_TASK = 0x31,
  TASK_COMPLETE = 0x32,

  // Node-to-Node Communication (0x40 - 0x4F)
  NODE_DATA = 0x40,
  NODE_ACK = 0x41,   // node's ACK, forwarded by orchestrator to Python
  NODE_ERROR = 0x42, // node's ERROR, forwarded by orchestrator to Python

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
  case MsgType::TASK_REQUEST:
    return "TASK_REQUEST";
  case MsgType::INFER_TASK:
    return "INFER_TASK";
  case MsgType::TASK_COMPLETE:
    return "TASK_COMPLETE";
  case MsgType::NODE_DATA:
    return "NODE_DATA";
  case MsgType::NODE_ACK:
    return "NODE_ACK";
  case MsgType::NODE_ERROR:
    return "NODE_ERROR";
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

} // namespace dinf
