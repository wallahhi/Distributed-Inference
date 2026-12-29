#include "protocol.hpp"
#include <arpa/inet.h>
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <mutex>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

// Lock order (never take them the other way round):
//   peer_mutex -> orch_send_mutex,  state_mutex and peer_mutex never nested.
std::mutex cout_mutex;
std::mutex peer_mutex;      // next-hop socket, is_last flag, pending HOP_ACKs
std::mutex worker_mutex;    // the local PyTorch worker socket
std::mutex orch_send_mutex; // the orchestrator socket (writes)
std::mutex state_mutex;     // per-conversation counters, logs, busy flag
std::mutex queue_mutex;     // compute queue
std::condition_variable queue_cv;

int g_next_hop_fd = -1;
bool g_is_last_node = false; // set by JOIN_PEER "ORCH"
int g_peer_server_fd = -1;
int g_worker_fd = -1;
int g_orch_fd = -1;
pid_t g_worker_pid = -1;
std::atomic<bool> g_worker_dead{false};
std::atomic<bool> g_running{true};

// Chain generation (epoch). Activations from an older generation are rejected,
// so a node that was replaced but is still alive (paused laptop, hung worker
// that later recovers) can never inject stale results into the new chain.
std::atomic<uint32_t> g_generation{0};
// Increases by one every time the worker finishes a layer. If it stops moving
// while the node is busy, the node is hung (heartbeats alone can't see that).
std::atomic<uint64_t> g_progress{0};
std::atomic<uint64_t> g_stale_rejected{0};
// True if this node runs only FFN blocks. It then has no KV cache: nothing to
// rebuild if it is replaced, and no log to keep, because a replay can simply
// pass through it and be computed again.
std::atomic<bool> g_stateless{false};
int g_ack_timeout_ms = 1000;
int g_next_hop_port = 0; // under peer_mutex
// Test-only: extra one-way delay to peers, by their port, to imitate a slow
// link. Set with DINF_DEBUG_LINK_DELAY="8182=20,8183=5" (milliseconds).
std::unordered_map<int, int> g_debug_link_delay_ms;

// ---- Per-conversation state ------------------------------------------------
struct ConvState {
  uint32_t processed = 0; // tokens this node has finished (= its KV length)
  uint32_t acked = 0;     // tokens the next node confirmed receiving
  // Upstream-backup log: every output forwarded to the next node, in order,
  // as (start_pos, packed activation). Used to rebuild a replacement's cache.
  std::vector<std::pair<uint32_t, std::string>> log;
};
std::unordered_map<uint64_t, ConvState> g_convs; // under state_mutex

struct BusyInfo {
  bool active = false;
  uint64_t conv_id = 0;
  uint32_t start_pos = 0;
};
BusyInfo g_busy; // under state_mutex

// The forwarded message we are still waiting on a HOP_ACK for, per conversation.
struct PendingAck {
  uint32_t end = 0;
  std::string payload;
  std::chrono::steady_clock::time_point sent;
  int attempts = 0;
  bool reported = false;
};
std::unordered_map<uint64_t, PendingAck> g_pending; // under peer_mutex

// Work for the single compute thread, in arrival order.
struct WorkItem {
  dinf::MsgType type;
  std::string payload;
  bool from_orch = false;
};
std::deque<WorkItem> g_work; // under queue_mutex

void debug_link_delay(int port, int trips = 1) {
  auto it = g_debug_link_delay_ms.find(port);
  if (it != g_debug_link_delay_ms.end()) {
    std::this_thread::sleep_for(std::chrono::milliseconds(it->second * trips));
  }
}

bool send_to_orch(dinf::MsgType type, const std::string &payload) {
  std::lock_guard<std::mutex> lock(orch_send_mutex);
  if (g_orch_fd == -1) {
    return false;
  }
  return dinf::send_message(g_orch_fd, type, payload);
}

void safe_print(const std::string &msg) {
  std::lock_guard<std::mutex> lock(cout_mutex);
  std::cout << msg << std::endl;
}

// Characters that are safe inside the double-quoted shell argument below.
bool is_safe_node_name(const std::string &name) {
  return !name.empty() &&
         std::all_of(name.begin(), name.end(), [](unsigned char c) {
           return std::isalnum(c) || c == '-' || c == '_' || c == '.';
         });
}

// With `name` and `port` given, hardware_info.py uses its default limits and
// asks nothing; otherwise it prompts in the terminal. `ram_mb` 0 = default.
std::string collect_hardware_json(const std::string &name, int port, int ram_mb) {
  const std::string tmp_path =
      "/tmp/dinf_hw_profile_" + std::to_string(getpid()) + ".json";
  std::string cmd = "\"" + dinf::find_python_bin() +
                    "\" \"../node/hardware_info.py\" --out \"" + tmp_path + "\"";
  if (!name.empty()) {
    cmd += " --name \"" + name + "\"";
  }
  if (port > 0) {
    cmd += " --port " + std::to_string(port);
  }
  if (ram_mb > 0) {
    cmd += " --ram " + std::to_string(ram_mb);
  }

  int rc = std::system(cmd.c_str());
  if (rc != 0) {
    return "";
  }

  std::ifstream in(tmp_path);
  if (!in) {
    return "";
  }

  std::ostringstream ss;
  ss << in.rdbuf();
  std::remove(tmp_path.c_str());
  return ss.str();
}

int extract_listen_port(const std::string &hw_json) {
  const std::string key = "\"listen_port\":";
  size_t pos = hw_json.find(key);
  if (pos == std::string::npos) {
    return 8081;
  }
  pos += key.size();
  while (pos < hw_json.size() && hw_json[pos] == ' ') {
    ++pos;
  }
  try {
    return std::stoi(hw_json.substr(pos));
  } catch (...) {
    return 8081;
  }
}

void set_socket_options(int fd) {
#ifdef __APPLE__
  int no_sigpipe = 1;
  setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &no_sigpipe, sizeof(no_sigpipe));
#endif
  // Small messages (decode activations, HOP_ACKs) must not wait for Nagle.
  int one = 1;
  setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
}

// Connect with a timeout. A plain blocking connect() to an unreachable machine
// can hang for minutes, and it runs on the thread that answers heartbeats.
int connect_tcp(const std::string &ip, int port, bool quiet = false,
                int timeout_ms = 3000) {
  int fd = socket(AF_INET, SOCK_STREAM, 0);
  if (fd == -1) {
    if (!quiet) {
      perror("socket");
    }
    return -1;
  }
  set_socket_options(fd);

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(port));

  if (inet_pton(AF_INET, ip.c_str(), &addr.sin_addr) <= 0) {
    if (!quiet) {
      safe_print("Invalid IP address: " + ip);
    }
    close(fd);
    return -1;
  }

  const int flags = fcntl(fd, F_GETFL, 0);
  fcntl(fd, F_SETFL, flags | O_NONBLOCK);
  int rc = connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr));
  if (rc == -1 && errno == EINPROGRESS) {
    pollfd pfd{fd, POLLOUT, 0};
    rc = poll(&pfd, 1, timeout_ms) == 1 ? 0 : -1;
    int err = 0;
    socklen_t len = sizeof(err);
    if (rc == 0 && (getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &len) != 0 || err != 0)) {
      errno = err;
      rc = -1;
    } else if (rc == -1) {
      errno = ETIMEDOUT;
    }
  }

  if (rc == -1) {
    if (!quiet) {
      perror(("connect " + ip + ":" + std::to_string(port)).c_str());
    }
    close(fd);
    return -1;
  }
  fcntl(fd, F_SETFL, flags); // back to blocking
  return fd;
}

// Bound how long a send to the next node may block. If that node freezes and
// its receive buffer fills, an unbounded send() would hold peer_mutex forever
// and the node could never be rewired during recovery.
void set_send_timeout(int fd, int ms) {
  timeval tv{};
  tv.tv_sec = ms / 1000;
  tv.tv_usec = (ms % 1000) * 1000;
  setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

// Called with peer_mutex held after a failed or timed-out send: a partly sent
// frame has corrupted the stream, so stop using this connection. Its reader
// thread then clears g_next_hop_fd and closes it.
void abandon_next_hop_locked() {
  if (g_next_hop_fd != -1) {
    shutdown(g_next_hop_fd, SHUT_RDWR);
  }
}

bool start_python_worker(int worker_port) {
  pid_t pid = fork();
  if (pid < 0) {
    perror("fork worker");
    return false;
  }
  if (pid == 0) {
    std::string py = dinf::find_python_bin();
    std::string port_str = std::to_string(worker_port);
    execlp(py.c_str(), py.c_str(), "../node/worker.py", "--port",
           port_str.c_str(), nullptr);
    perror("execlp worker.py");
    _exit(1);
  }

  g_worker_pid = pid;

  // Retry up to 30 seconds (200 x 150 ms) while PyTorch starts and binds port
  for (int attempt = 0; attempt < 200; ++attempt) {
    int fd = connect_tcp("127.0.0.1", worker_port, true);
    if (fd != -1) {
      g_worker_fd = fd;
      safe_print("[Worker] Connected to PyTorch worker on 127.0.0.1:" +
                 std::to_string(worker_port));
      return true;
    }
    int status = 0;
    if (waitpid(pid, &status, WNOHANG) == pid) {
      safe_print("[Worker] worker.py exited prematurely");
      g_worker_pid = -1;
      return false;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
  }

  safe_print("[Worker] Timed out waiting for worker.py");
  return false;
}

bool worker_alive() {
  if (g_worker_dead || g_worker_fd == -1) {
    return false;
  }
  if (g_worker_pid > 0) {
    int status = 0;
    if (waitpid(g_worker_pid, &status, WNOHANG) == g_worker_pid) {
      g_worker_dead = true;
      return false;
    }
  }
  return true;
}

// Send one command to the worker and wait for its single final reply.
// PROGRESS frames that arrive first are counted (one per finished layer).
bool forward_to_worker(dinf::MsgType type, const std::string &payload,
                       dinf::MsgType &reply_type, std::string &reply) {
  std::lock_guard<std::mutex> lock(worker_mutex);
  if (g_worker_fd == -1) {
    reply_type = dinf::MsgType::ERROR;
    reply = "worker not running";
    return false;
  }
  if (!dinf::send_message(g_worker_fd, type, payload)) {
    reply_type = dinf::MsgType::ERROR;
    reply = "failed sending to worker";
    return false;
  }
  while (true) {
    if (!dinf::recv_message(g_worker_fd, reply_type, reply)) {
      reply_type = dinf::MsgType::ERROR;
      reply = "worker closed connection";
      g_worker_dead = true;
      return false;
    }
    if (reply_type == dinf::MsgType::PROGRESS) {
      g_progress.fetch_add(1);
      continue;
    }
    return true;
  }
}

std::string build_status_json() {
  std::ostringstream os;
  size_t queued = 0;
  {
    std::lock_guard<std::mutex> lock(queue_mutex);
    queued = g_work.size();
  }
  os << "{\"worker_ok\":" << (worker_alive() ? "true" : "false")
     << ",\"gen\":" << g_generation.load() << ",\"progress\":" << g_progress.load()
     << ",\"stale_rejected\":" << g_stale_rejected.load()
     << ",\"queued\":" << queued << ",\"busy\":";
  std::lock_guard<std::mutex> lock(state_mutex);
  if (g_busy.active) {
    os << "{\"conv\":" << g_busy.conv_id << ",\"pos\":" << g_busy.start_pos << "}";
  } else {
    os << "null";
  }
  os << ",\"convs\":{";
  bool first = true;
  for (const auto &[conv, cs] : g_convs) {
    if (!first) {
      os << ",";
    }
    first = false;
    os << "\"" << conv << "\":{\"processed\":" << cs.processed
       << ",\"acked\":" << cs.acked << ",\"log_entries\":" << cs.log.size()
       << "}";
  }
  os << "}}";
  return os.str();
}

void enqueue_work(WorkItem item) {
  {
    std::lock_guard<std::mutex> lock(queue_mutex);
    g_work.push_back(std::move(item));
  }
  queue_cv.notify_one();
}

// Send `out` to the next node and remember it until the next node ACKs it.
void forward_to_next(uint64_t conv_id, uint32_t start_pos, uint32_t end,
                     const std::string &out) {
  std::lock_guard<std::mutex> lock(peer_mutex);
  debug_link_delay(g_next_hop_port);
  if (g_next_hop_fd == -1) {
    safe_print("[Infer] No next hop assigned and not marked as last node");
    send_to_orch(dinf::MsgType::ERROR,
                 "no next hop assigned (send JOIN_PEER first)");
    return;
  }
  PendingAck &pa = g_pending[conv_id];
  pa.end = end;
  pa.payload = out;
  pa.sent = std::chrono::steady_clock::now();
  pa.attempts = 1;
  pa.reported = false;
  if (dinf::send_message(g_next_hop_fd, dinf::MsgType::INFER_TASK, out)) {
    safe_print("[Infer] conv " + std::to_string(conv_id) + " pos " +
               std::to_string(start_pos) + " forwarded to next node");
  } else {
    // The ACK monitor will report the failure (the connection is unusable now).
    safe_print("[Infer] send to next node failed (conv " +
               std::to_string(conv_id) + ")");
    abandon_next_hop_locked();
  }
}

// Run INFER_TASK / REPLAY_TASK through the worker, then forward or return it.
void run_compute(const WorkItem &item) {
  dinf::ActHeader h = dinf::parse_activation_header(item.payload);
  if (!h.ok) {
    send_to_orch(dinf::MsgType::ERROR, "malformed activation payload");
    return;
  }
  if (h.generation != g_generation.load()) {
    g_stale_rejected.fetch_add(1);
    safe_print("[Gen] Dropped stale " + dinf::msg_type_name(item.type) +
               " (generation " + std::to_string(h.generation) + ", current " +
               std::to_string(g_generation.load()) + ")");
    return;
  }
  const bool replay = item.type == dinf::MsgType::REPLAY_TASK;
  {
    std::lock_guard<std::mutex> lock(state_mutex);
    g_busy = {true, h.conv_id, h.start_pos};
  }
  safe_print(std::string("[Compute] conv ") + std::to_string(h.conv_id) +
             " pos " + std::to_string(h.start_pos) + " tokens " +
             std::to_string(h.tokens) + (replay ? " (replay)" : ""));

  dinf::MsgType rtype;
  std::string out;
  // The worker computes replays exactly like normal steps.
  bool ok = forward_to_worker(dinf::MsgType::INFER_TASK, item.payload, rtype, out);
  {
    std::lock_guard<std::mutex> lock(state_mutex);
    g_busy.active = false;
  }
  if (!ok || rtype != dinf::MsgType::TASK_COMPLETE) {
    safe_print("[Infer] Worker error: " + out);
    send_to_orch(dinf::MsgType::ERROR, "conv " + std::to_string(h.conv_id) +
                                           " pos " + std::to_string(h.start_pos) +
                                           ": " + out);
    return;
  }

  const uint32_t end = h.start_pos + h.tokens;
  bool last = false;
  {
    std::lock_guard<std::mutex> lock(peer_mutex);
    last = g_is_last_node;
  }
  {
    std::lock_guard<std::mutex> lock(state_mutex);
    ConvState &cs = g_convs[h.conv_id];
    cs.processed = end;
    if (!last && !g_stateless) {
      // A resent step replaces anything logged from its position onwards.
      while (!cs.log.empty() && cs.log.back().first >= h.start_pos) {
        cs.log.pop_back();
      }
      cs.log.emplace_back(h.start_pos, out);
      if (cs.acked > h.start_pos) {
        cs.acked = h.start_pos;
      }
    }
  }

  if (replay && g_stateless) {
    // No cache here: the replay is meant for a node further down the chain.
    std::lock_guard<std::mutex> lock(peer_mutex);
    if (g_next_hop_fd == -1 ||
        !dinf::send_message(g_next_hop_fd, dinf::MsgType::REPLAY_TASK, out)) {
      abandon_next_hop_locked();
      send_to_orch(dinf::MsgType::ERROR, "replay send to next node failed");
    }
    return;
  }
  if (replay) {
    // This node's cache was what the replay had to rebuild: it ends here.
    if (item.from_orch) {
      send_to_orch(dinf::MsgType::ACK, "replayed conv " +
                                           std::to_string(h.conv_id) + " up to " +
                                           std::to_string(end) + " tokens");
    }
    return;
  }
  if (last) {
    send_to_orch(dinf::MsgType::TASK_COMPLETE, out);
    safe_print("[Infer] conv " + std::to_string(h.conv_id) + " pos " +
               std::to_string(h.start_pos) + " final: sent TASK_COMPLETE");
    return;
  }
  forward_to_next(h.conv_id, h.start_pos, end, out);
}

// ASSIGN_CHAIN / LOAD_WEIGHTS / CLEAR_CACHE: worker does it, we reply once.
void run_worker_command(const WorkItem &item) {
  dinf::MsgType w_rtype;
  std::string w_reply;
  forward_to_worker(item.type, item.payload, w_rtype, w_reply);
  if (w_rtype == dinf::MsgType::ACK) {
    if (item.type == dinf::MsgType::ASSIGN_CHAIN) {
      g_stateless = item.payload.find("\"stateless\": true") != std::string::npos;
      std::lock_guard<std::mutex> lock(state_mutex);
      g_convs.clear();
    } else if (item.type == dinf::MsgType::CLEAR_CACHE && item.payload.size() >= 8) {
      uint64_t conv = dinf::read_be64(item.payload, 0);
      {
        std::lock_guard<std::mutex> lock(state_mutex);
        g_convs.erase(conv);
      }
      std::lock_guard<std::mutex> lock(peer_mutex);
      g_pending.erase(conv);
    }
  }
  if (item.type != dinf::MsgType::LOAD_WEIGHTS) {
    safe_print("[Worker] " + w_reply);
  }
  send_to_orch(w_rtype, w_reply);
}

void compute_loop() {
  while (true) {
    WorkItem item;
    {
      std::unique_lock<std::mutex> lock(queue_mutex);
      queue_cv.wait(lock, [] { return !g_running || !g_work.empty(); });
      if (!g_running) {
        return;
      }
      item = std::move(g_work.front());
      g_work.pop_front();
    }
    if (item.type == dinf::MsgType::INFER_TASK ||
        item.type == dinf::MsgType::REPLAY_TASK) {
      run_compute(item);
    } else {
      run_worker_command(item);
    }
  }
}

// Resend a forwarded message once if the next node doesn't ACK it in time;
// after the second miss, report it so the controller can diagnose.
void ack_monitor_loop() {
  while (g_running) {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    std::vector<std::string> reports;
    {
      std::lock_guard<std::mutex> lock(peer_mutex);
      auto now = std::chrono::steady_clock::now();
      for (auto &[conv, pa] : g_pending) {
        if (pa.reported) {
          continue;
        }
        auto age = std::chrono::duration_cast<std::chrono::milliseconds>(
                       now - pa.sent)
                       .count();
        // Large activations need time to arrive: allow for a 1 MB/s link, or a
        // long prompt over slow Wi-Fi would look like a broken connection.
        const auto allowed =
            g_ack_timeout_ms + static_cast<int64_t>(pa.payload.size() / 1000);
        if (age < allowed) {
          continue;
        }
        if (pa.attempts < 2 && g_next_hop_fd != -1) {
          if (!dinf::send_message(g_next_hop_fd, dinf::MsgType::INFER_TASK, pa.payload)) {
            abandon_next_hop_locked();
          }
          pa.attempts += 1;
          pa.sent = now;
          safe_print("[HopAck] No ACK for conv " + std::to_string(conv) +
                     " up to " + std::to_string(pa.end) + ", resent once");
        } else {
          pa.reported = true;
          reports.push_back("no HOP_ACK from next node for conv " +
                            std::to_string(conv) + " up to " +
                            std::to_string(pa.end) + " after " +
                            std::to_string(pa.attempts) + " attempts");
        }
      }
    }
    for (const auto &r : reports) {
      safe_print("[HopAck] " + r);
      send_to_orch(dinf::MsgType::ERROR, r);
    }
  }
}

// Reads HOP_ACKs coming back from the next node. Owns (and closes) its fd.
void next_hop_reader(int fd) {
  dinf::MsgType type;
  std::string payload;
  while (dinf::recv_message(fd, type, payload)) {
    if (type != dinf::MsgType::HOP_ACK || payload.size() < 12) {
      continue;
    }
    uint64_t conv = dinf::read_be64(payload, 0);
    uint32_t end = dinf::read_be32(payload, 8);
    {
      std::lock_guard<std::mutex> lock(state_mutex);
      ConvState &cs = g_convs[conv];
      if (end > cs.acked) {
        cs.acked = end;
      }
    }
    std::lock_guard<std::mutex> lock(peer_mutex);
    auto it = g_pending.find(conv);
    if (it != g_pending.end() && end >= it->second.end) {
      g_pending.erase(it);
    }
  }
  // Connection gone. Under the lock: if it is still our next hop, forget it
  // BEFORE closing, so its fd number (which the OS will hand to the next new
  // socket) can never be shut down or written to by mistake.
  bool was_current = false;
  {
    std::lock_guard<std::mutex> lock(peer_mutex);
    if (g_next_hop_fd == fd) {
      g_next_hop_fd = -1;
      was_current = true;
    }
    close(fd);
  }
  if (was_current && g_running) {
    // Report it straight away: the link (or the next node) is gone.
    safe_print("[Chain] Connection to next node lost");
    send_to_orch(dinf::MsgType::ERROR, "connection to next node lost");
  }
}

// Point this node at a new next hop (or the orchestrator). The old socket is
// only shut down here; its reader thread closes it (under peer_mutex), so an
// fd number is never shut down after the OS has reused it for a new socket.
void replace_next_hop(int new_fd, bool is_last, int port = 0) {
  std::lock_guard<std::mutex> lock(peer_mutex);
  g_next_hop_port = port;
  if (g_next_hop_fd != -1) {
    shutdown(g_next_hop_fd, SHUT_RDWR);
  }
  g_next_hop_fd = new_fd;
  g_is_last_node = is_last;
  g_pending.clear();
  if (new_fd != -1) {
    std::thread(next_hop_reader, new_fd).detach();
  }
}

// REPLAY_FROM_LOG [conv u64][upto u32]: send our logged outputs covering
// tokens [0, upto) to the next node as REPLAY_TASKs, so a replacement node
// can rebuild its KV cache without the rest of the chain recomputing. FFN-only
// nodes in between compute the replay and pass it on.
void handle_replay_from_log(const std::string &payload) {
  if (payload.size() < 12) {
    send_to_orch(dinf::MsgType::ERROR, "bad REPLAY_FROM_LOG payload");
    return;
  }
  uint64_t conv = dinf::read_be64(payload, 0);
  uint32_t upto = dinf::read_be32(payload, 8);

  std::vector<std::string> entries;
  uint32_t covered = 0;
  bool ok = true;
  {
    std::lock_guard<std::mutex> lock(state_mutex);
    auto it = g_convs.find(conv);
    if (it == g_convs.end()) {
      ok = (upto == 0);
    } else {
      for (const auto &[sp, out] : it->second.log) {
        if (sp >= upto) {
          break;
        }
        dinf::ActHeader h = dinf::parse_activation_header(out);
        if (!h.ok || sp != covered) {
          ok = false;
          break;
        }
        covered = sp + h.tokens;
        entries.push_back(out);
      }
    }
  }
  if (!ok || covered != upto) {
    send_to_orch(dinf::MsgType::ERROR,
                 "cannot replay conv " + std::to_string(conv) + ": log covers 0.." +
                     std::to_string(covered) + ", need 0.." + std::to_string(upto));
    return;
  }

  const uint32_t gen = g_generation.load();
  std::lock_guard<std::mutex> lock(peer_mutex);
  if (g_next_hop_fd == -1 || g_is_last_node) {
    send_to_orch(dinf::MsgType::ERROR, "cannot replay: no next node");
    return;
  }
  for (auto &e : entries) {
    dinf::write_be32(e, dinf::ACT_GEN_OFFSET, gen); // re-stamp with the new generation
    if (!dinf::send_message(g_next_hop_fd, dinf::MsgType::REPLAY_TASK, e)) {
      abandon_next_hop_locked();
      send_to_orch(dinf::MsgType::ERROR, "replay send to next node failed");
      return;
    }
  }
  safe_print("[Replay] Sent " + std::to_string(entries.size()) +
             " logged entries (" + std::to_string(upto) + " tokens) for conv " +
             std::to_string(conv) + " to next node");
  send_to_orch(dinf::MsgType::ACK, "replayed " + std::to_string(entries.size()) +
                                       " entries (" + std::to_string(upto) +
                                       " tokens) for conv " + std::to_string(conv));
}

// Accepts activations from the previous node: check generation, ACK at once,
// then queue for computation.
void handle_peer_client(int peer_fd, std::string peer_ip) {
  safe_print("[PeerServer] Peer connected from " + peer_ip);

  dinf::MsgType type;
  std::string payload;
  while (dinf::recv_message(peer_fd, type, payload)) {
    if (type == dinf::MsgType::BANDWIDTH_PROBE) {
      dinf::send_message(peer_fd, dinf::MsgType::BANDWIDTH_PROBE, "");
      continue;
    }
    if (type != dinf::MsgType::INFER_TASK && type != dinf::MsgType::REPLAY_TASK) {
      continue;
    }
    dinf::ActHeader h = dinf::parse_activation_header(payload);
    if (!h.ok) {
      safe_print("[PeerServer] Dropped malformed activation");
      continue;
    }
    if (h.generation != g_generation.load()) {
      g_stale_rejected.fetch_add(1);
      safe_print("[Gen] Rejected stale " + dinf::msg_type_name(type) + " from " +
                 peer_ip + " (generation " + std::to_string(h.generation) +
                 ", current " + std::to_string(g_generation.load()) + ")");
      continue;
    }
    if (type == dinf::MsgType::INFER_TASK) {
      // Acknowledge receipt before computing: the previous node can now let go.
      std::string ack = dinf::be64(h.conv_id) + dinf::be32(h.start_pos + h.tokens);
      dinf::send_message(peer_fd, dinf::MsgType::HOP_ACK, ack);
    }
    enqueue_work({type, payload, false});
  }

  safe_print("[PeerServer] Peer disconnected (" + peer_ip + ")");
  close(peer_fd);
}

void run_peer_server(int listen_port) {
  g_peer_server_fd = socket(AF_INET, SOCK_STREAM, 0);
  if (g_peer_server_fd == -1) {
    perror("peer socket");
    return;
  }

  int opt = 1;
  setsockopt(g_peer_server_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = INADDR_ANY;
  addr.sin_port = htons(static_cast<uint16_t>(listen_port));

  if (bind(g_peer_server_fd, reinterpret_cast<sockaddr *>(&addr),
           sizeof(addr)) == -1) {
    perror("peer bind");
    close(g_peer_server_fd);
    g_peer_server_fd = -1;
    return;
  }

  if (listen(g_peer_server_fd, 10) == -1) {
    perror("peer listen");
    close(g_peer_server_fd);
    g_peer_server_fd = -1;
    return;
  }

  safe_print("[PeerServer] Listening for peer nodes on port " +
             std::to_string(listen_port) + "...");

  while (g_running) {
    sockaddr_in peer_addr{};
    socklen_t peer_len = sizeof(peer_addr);
    int peer_fd = accept(g_peer_server_fd,
                         reinterpret_cast<sockaddr *>(&peer_addr), &peer_len);
    if (peer_fd == -1) {
      if (!g_running) {
        break;
      }
      continue;
    }
    set_socket_options(peer_fd);

    char ip_buf[INET_ADDRSTRLEN] = {};
    inet_ntop(AF_INET, &peer_addr.sin_addr, ip_buf, sizeof(ip_buf));
    std::thread(handle_peer_client, peer_fd, std::string(ip_buf)).detach();
  }
}

// JOIN_PEER payload: "ORCH <gen>" (last node, results go to the orchestrator)
// or "<ip> <port> <gen>" (next node). The generation is optional.
void handle_join_peer(const std::string &payload) {
  std::istringstream iss(payload);
  std::string first;
  iss >> first;
  if (first == "ORCH") {
    uint32_t gen = 0;
    if (iss >> gen) {
      g_generation = gen;
    }
    replace_next_hop(-1, true);
    safe_print("[Chain] Final node, generation " + std::to_string(g_generation.load()));
    send_to_orch(dinf::MsgType::ACK, "marked as final node (generation " +
                                         std::to_string(g_generation.load()) + ")");
    return;
  }

  int next_port = 0;
  if (!(iss >> next_port)) {
    send_to_orch(dinf::MsgType::ERROR,
                 "bad JOIN_PEER payload: expected 'ORCH [gen]' or '<ip> <port> [gen]'");
    return;
  }
  uint32_t gen = g_generation.load();
  iss >> gen;

  int new_fd = connect_tcp(first, next_port);
  if (new_fd == -1) {
    send_to_orch(dinf::MsgType::ERROR, "failed to connect to peer " + first + ":" +
                                           std::to_string(next_port));
    return;
  }
  set_send_timeout(new_fd, 2000);
  g_generation = gen;
  replace_next_hop(new_fd, false, next_port);
  safe_print("[Chain] Next node " + first + ":" + std::to_string(next_port) +
             ", generation " + std::to_string(gen));
  send_to_orch(dinf::MsgType::ACK, "connected to peer " + first + ":" +
                                       std::to_string(next_port) + " (generation " +
                                       std::to_string(gen) + ")");
}

// One probe message and its (empty) answer. Returns the round trip in ms, or -1.
double probe_round_trip(int fd, int port, const std::string &data) {
  const auto start = std::chrono::steady_clock::now();
  debug_link_delay(port, 2);
  dinf::MsgType type;
  std::string reply;
  if (!dinf::send_message(fd, dinf::MsgType::BANDWIDTH_PROBE, data) ||
      !dinf::recv_message(fd, type, reply) ||
      type != dinf::MsgType::BANDWIDTH_PROBE) {
    return -1;
  }
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - start)
      .count();
}

// PROBE_LINK "<ip> <port> latency|full": measure the link to another node over
// a connection of its own. Latency is half the median of 20 small round trips
// (only our clock is used, so clocks need not agree). "full" also times a large
// transfer for bandwidth. Runs on its own thread: it must not delay heartbeats.
void probe_link(std::string payload) {
  std::istringstream iss(payload);
  std::string ip, mode;
  int port = 0;
  if (!(iss >> ip >> port >> mode)) {
    send_to_orch(dinf::MsgType::ERROR, "bad PROBE_LINK payload");
    return;
  }
  const std::string where = ip + ":" + std::to_string(port);
  const int fd = connect_tcp(ip, port, true);
  if (fd == -1) {
    send_to_orch(dinf::MsgType::ERROR, "probe cannot reach " + where);
    return;
  }
  set_send_timeout(fd, 10000);
  timeval tv{20, 0};
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

  std::vector<double> trips;
  bool ok = true;
  for (int i = 0; i < 21 && ok; ++i) {
    const double ms = probe_round_trip(fd, port, "x");
    ok = ms >= 0;
    if (i > 0) { // the first one also pays for the peer starting its thread
      trips.push_back(ms);
    }
  }
  double rtt = 0;
  double mbps = 0;
  if (ok) {
    std::sort(trips.begin(), trips.end());
    rtt = trips[trips.size() / 2];
  }
  if (ok && mode == "full") {
    // 1 MB first: it warms TCP up, and is enough by itself on a slow link.
    for (size_t bytes : {size_t{1} << 20, size_t{8} << 20}) {
      const double ms = probe_round_trip(fd, port, std::string(bytes, 'x'));
      ok = ms >= 0;
      if (!ok) {
        break;
      }
      mbps = static_cast<double>(bytes) * 8 / (std::max(ms - rtt, 0.01) * 1000);
      if (ms > 1000) {
        break;
      }
    }
  }
  close(fd);
  if (!ok) {
    send_to_orch(dinf::MsgType::ERROR, "probe to " + where + " failed");
    return;
  }
  std::ostringstream os;
  os << "{\"latency_ms\":" << rtt / 2 << ",\"mbps\":" << mbps << "}";
  send_to_orch(dinf::MsgType::ACK, os.str());
}

// Never blocks on computation, so heartbeats are always answered promptly.
void orch_receiver_loop(int orch_fd) {
  dinf::MsgType type;
  std::string payload;

  while (g_running && dinf::recv_message(orch_fd, type, payload)) {
    if (type == dinf::MsgType::HEARTBEAT_PING) {
      send_to_orch(dinf::MsgType::HEARTBEAT_PONG, build_status_json());
      continue;
    }

    if (dinf::is_binary_payload(type)) {
      if (type != dinf::MsgType::LOAD_WEIGHTS) {
        safe_print("Orchestrator [" + dinf::msg_type_name(type) + "]: (" +
                   std::to_string(payload.size()) + " bytes, binary)");
      }
    } else {
      safe_print("Orchestrator [" + dinf::msg_type_name(type) + "]: " + payload);
    }

    if (type == dinf::MsgType::DISCONNECT) {
      break; // the orchestrator refused us; the reason was printed above
    }
    if (type == dinf::MsgType::JOIN_PEER) {
      handle_join_peer(payload);
    } else if (type == dinf::MsgType::REPLAY_FROM_LOG) {
      handle_replay_from_log(payload);
    } else if (type == dinf::MsgType::PROBE_LINK) {
      std::thread(probe_link, payload).detach();
    } else if (type == dinf::MsgType::BENCHMARK ||
               type == dinf::MsgType::ASSIGN_CHAIN ||
               type == dinf::MsgType::LOAD_WEIGHTS ||
               type == dinf::MsgType::CLEAR_CACHE ||
               type == dinf::MsgType::INFER_TASK ||
               type == dinf::MsgType::REPLAY_TASK) {
      enqueue_work({type, payload, true});
    }
  }

  g_running = false;
  queue_cv.notify_all();
}

void stop_worker() {
  // A hung worker may hold worker_mutex forever: never block shutdown on it.
  std::unique_lock<std::mutex> lock(worker_mutex, std::try_to_lock);
  if (lock.owns_lock() && g_worker_fd != -1) {
    dinf::send_message(g_worker_fd, dinf::MsgType::DISCONNECT, "bye");
    close(g_worker_fd);
    g_worker_fd = -1;
  } else if (g_worker_pid > 0) {
    kill(g_worker_pid, SIGTERM);
  }
  if (g_worker_pid > 0) {
    waitpid(g_worker_pid, nullptr, 0);
  }
}

int main(int argc, char **argv) {
  std::string orch_ip = "127.0.0.1";
  int orch_port = 8080;
  std::string node_name;
  int node_port = 0;
  int ram_mb = 0;
  int positional = 0;
  bool args_ok = true;
  for (int i = 1; i < argc && args_ok; ++i) {
    const std::string arg = argv[i];
    if (arg == "--name" && i + 1 < argc) {
      node_name = argv[++i];
      args_ok = is_safe_node_name(node_name);
    } else if (arg == "--port" && i + 1 < argc) {
      node_port = std::atoi(argv[++i]);
      // The PyTorch worker listens on this port + 1000.
      args_ok = node_port >= 1024 && node_port <= 64535;
    } else if (arg == "--ram" && i + 1 < argc) {
      ram_mb = std::atoi(argv[++i]);
      args_ok = ram_mb >= 128;
    } else if (arg.rfind("-", 0) != 0 && positional == 0) {
      orch_ip = arg;
      ++positional;
    } else if (arg.rfind("-", 0) != 0 && positional == 1) {
      orch_port = std::atoi(arg.c_str());
      ++positional;
    } else {
      args_ok = false;
    }
  }
  if (!args_ok) {
    std::cerr << "Usage: ./node [orchestrator_ip] [orchestrator_port] "
                 "[--name <name>] [--port <1024-64535>] [--ram <MB>]\n"
                 "Names may use letters, digits, '-', '_' and '.'. With both "
                 "--name and --port the node starts without asking anything.\n";
    return 1;
  }
  if (const char *ack_ms = std::getenv("DINF_ACK_TIMEOUT_MS")) {
    g_ack_timeout_ms = std::max(50, std::atoi(ack_ms));
  }

  if (const char *delays = std::getenv("DINF_DEBUG_LINK_DELAY")) {
    std::istringstream iss(delays);
    int port = 0, ms = 0;
    char eq = 0, comma = 0;
    while (iss >> port >> eq >> ms) {
      g_debug_link_delay_ms[port] = ms;
      iss >> comma;
    }
  }

  // 1. Run Python hardware detector & user limit prompt
  std::string hw_json = collect_hardware_json(node_name, node_port, ram_mb);
  if (hw_json.empty()) {
    std::cerr << "Failed to collect hardware info from hardware_info.py\n";
    return 1;
  }

  // This program's version, so that a node that was updated but not recompiled is caught.
  hw_json.insert(hw_json.find('{') + 1,
                 "\"protocol\": " + std::to_string(dinf::kProtocolVersion) + ", ");

  int listen_port = extract_listen_port(hw_json);

  // 2. Start persistent PyTorch compute worker (listen_port + 1000)
  if (!start_python_worker(listen_port + 1000)) {
    if (g_worker_pid > 0) {
      kill(g_worker_pid, SIGTERM);
      waitpid(g_worker_pid, nullptr, 0);
    }
    return 1;
  }

  // 3. Start TCP server for incoming peer node connections
  std::thread peer_server_thread(run_peer_server, listen_port);

  // 4. Connect to orchestrator
  int orch_fd = connect_tcp(orch_ip, orch_port);
  if (orch_fd == -1) {
    g_running = false;
    if (g_peer_server_fd != -1) {
      shutdown(g_peer_server_fd, SHUT_RDWR);
      close(g_peer_server_fd);
    }
    peer_server_thread.join();
    stop_worker();
    return 1;
  }

  safe_print("\nConnected to orchestrator at " + orch_ip + ":" +
             std::to_string(orch_port));
  g_orch_fd = orch_fd;
  // Pings arrive every 500 ms. After 15 s of silence the orchestrator is gone
  // even if TCP hasn't noticed (Wi-Fi off, computer asleep), so recv() gives up.
  timeval silence{15, 0};
  setsockopt(orch_fd, SOL_SOCKET, SO_RCVTIMEO, &silence, sizeof(silence));

  // 5. Send hardware profile
  if (!send_to_orch(dinf::MsgType::HARDWARE_INFO, hw_json)) {
    std::cerr << "Failed to send hardware profile\n";
    g_running = false;
    close(orch_fd);
    if (g_peer_server_fd != -1) {
      shutdown(g_peer_server_fd, SHUT_RDWR);
      close(g_peer_server_fd);
    }
    peer_server_thread.join();
    stop_worker();
    return 1;
  }

  // 6. Background threads: compute, HOP_ACK monitor, orchestrator receiver
  std::thread compute_thread(compute_loop);
  std::thread ack_thread(ack_monitor_loop);
  std::thread orch_recv_thread(orch_receiver_loop, orch_fd);

  // 7. Local console
  safe_print("Node ready. Commands: 'status' or 'quit'");
  // Poll stdin instead of blocking on it, so the node also exits when the
  // orchestrator connection drops (orch_receiver_loop clears g_running).
  std::string line;
  bool stdin_open = true;
  while (g_running) {
    if (!stdin_open) {
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
      continue;
    }
    pollfd pfd{STDIN_FILENO, POLLIN, 0};
    if (poll(&pfd, 1, 200) <= 0) {
      continue;
    }
    if (!std::getline(std::cin, line)) {
      stdin_open = false; // e.g. started in the background: keep running
      continue;
    }
    if (line == "quit") {
      break;
    }
    if (line == "status") {
      safe_print(build_status_json());
    }
  }
  if (!g_running) {
    safe_print("Lost connection to the orchestrator; shutting down.");
  }

  g_running = false;
  queue_cv.notify_all();
  send_to_orch(dinf::MsgType::DISCONNECT, "graceful_exit");
  {
    // Close under the send lock so no other thread writes to a closed fd.
    std::lock_guard<std::mutex> lock(orch_send_mutex);
    shutdown(g_orch_fd, SHUT_RDWR);
    close(g_orch_fd);
    g_orch_fd = -1;
  }

  if (g_peer_server_fd != -1) {
    shutdown(g_peer_server_fd, SHUT_RDWR);
    close(g_peer_server_fd);
  }
  replace_next_hop(-1, false);

  if (orch_recv_thread.joinable()) {
    orch_recv_thread.join();
  }
  if (peer_server_thread.joinable()) {
    peer_server_thread.join();
  }
  if (ack_thread.joinable()) {
    ack_thread.join();
  }
  // The compute thread may be stuck inside a hung worker: don't wait for it.
  compute_thread.detach();
  stop_worker();
  return 0;
}
