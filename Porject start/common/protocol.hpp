#pragma once

#include <arpa/inet.h>
#include <cstdint>
#include <cstring>
#include <string>
#include <sys/socket.h>
#include <vector>

namespace dinf {

constexpr uint32_t MAGIC = 0x44494E46; // "DINF"

enum class MsgType : uint8_t {
  PING = 1,
  PONG = 2,
  ASSIGN_CONFIG = 3,
  CONFIG_ACK = 4,
  INFER_TASK = 5,
  INFER_RESULT = 6,
  ERROR = 7,
};

#pragma pack(push, 1)
struct RawHeader {
  uint32_t magic;
  uint8_t type;
  uint32_t payload_len;
};
#pragma pack(pop)

static_assert(sizeof(RawHeader) == 9, "RawHeader must be 9 bytes");

inline bool send_all(int fd, const void *data, size_t len) {
  const auto *ptr = static_cast<const uint8_t *>(data);
  size_t total = 0;
  while (total < len) {
#ifdef __APPLE__
    int flags = 0;
#else
    int flags = MSG_NOSIGNAL;
#endif
    ssize_t sent = send(fd, ptr + total, len - total, flags);
    if (sent <= 0) {
      return false;
    }
    total += static_cast<size_t>(sent);
  }
  return true;
}

inline bool recv_all(int fd, void *data, size_t len) {
  auto *ptr = static_cast<uint8_t *>(data);
  size_t total = 0;
  while (total < len) {
    ssize_t recvd = recv(fd, ptr + total, len - total, 0);
    if (recvd <= 0) {
      return false;
    }
    total += static_cast<size_t>(recvd);
  }
  return true;
}

inline bool send_message(int fd, MsgType type, const std::string &payload) {
  RawHeader hdr{};
  hdr.magic = htonl(MAGIC);
  hdr.type = static_cast<uint8_t>(type);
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
  RawHeader hdr{};
  if (!recv_all(fd, &hdr, sizeof(hdr))) {
    return false;
  }
  if (ntohl(hdr.magic) != MAGIC) {
    return false;
  }
  type = static_cast<MsgType>(hdr.type);
  uint32_t len = ntohl(hdr.payload_len);

  // Guard against unreasonably large allocations (64 MB max for now)
  if (len > 64 * 1024 * 1024) {
    return false;
  }

  payload.resize(len);
  if (len > 0 && !recv_all(fd, payload.data(), len)) {
    return false;
  }
  return true;
}

} // namespace dinf

