#include "protocol.hpp"
#include <arpa/inet.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <deque>
#include <functional>
#include <sqlite3.h>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

std::mutex log_mutex;
std::mutex db_mutex;
std::mutex ctrl_send_mutex;
sqlite3 *g_db = nullptr;
std::atomic<bool> g_running{true};
int g_server_fd = -1;
int g_ctrl_fd = -1;
std::atomic<int> g_active_ctrl_fd{-1};
std::atomic<uint64_t> g_next_conv_id{1};
int g_hb_ms = 500;       // heartbeat interval
// Large payloads are sent and received in chunks of this size, so we can see
// that a transfer is progressing (a node receiving bytes is not dead).
constexpr size_t kTransferChunk = 256 * 1024;
// Test-only: cap the orchestrator's sending rate (KB/s) to imitate a slow
// link such as Wi-Fi. 0 = unlimited. Set with DINF_DEBUG_SEND_RATE_KBPS.
int g_debug_send_rate_kbps = 0;
int g_hb_misses = 3;     // missed pongs before a node counts as dead

void log_line(const std::string &msg) {
  std::lock_guard<std::mutex> lock(log_mutex);
  std::cout << msg << std::endl;
}

int64_t now_ms() {
  using namespace std::chrono;
  return duration_cast<milliseconds>(steady_clock::now().time_since_epoch())
      .count();
}

double now_unix_seconds() {
  using namespace std::chrono;
  return duration<double>(system_clock::now().time_since_epoch()).count();
}

bool should_log_to_db(dinf::MsgType type) {
  switch (type) {
  case dinf::MsgType::HEARTBEAT_PING:
  case dinf::MsgType::HEARTBEAT_PONG:
  case dinf::MsgType::BANDWIDTH_PROBE:
  case dinf::MsgType::INFER_TASK:
  case dinf::MsgType::REPLAY_TASK:
  case dinf::MsgType::TASK_COMPLETE:
    return false;
  default:
    return true;
  }
}

void log_message_to_db(int db_node_id, const std::string &direction,
                       dinf::MsgType type, const std::string &payload) {
  if (!should_log_to_db(type)) {
    return;
  }

  std::lock_guard<std::mutex> lock(db_mutex);
  if (!g_db) {
    return;
  }

  const char *sql =
      "INSERT INTO message_logs "
      "(node_id, direction, msg_type_id, msg_type_name, payload_size, "
      "payload_preview, created_at) "
      "VALUES (?, ?, ?, ?, ?, ?, ?);";

  sqlite3_stmt *stmt = nullptr;
  if (sqlite3_prepare_v2(g_db, sql, -1, &stmt, nullptr) != SQLITE_OK) {
    log_line(std::string("SQLite prepare error: ") + sqlite3_errmsg(g_db));
    return;
  }

  if (db_node_id < 0) {
    sqlite3_bind_null(stmt, 1);
  } else {
    sqlite3_bind_int(stmt, 1, db_node_id);
  }

  std::string type_name = dinf::msg_type_name(type);
  std::string preview =
      dinf::is_binary_payload(type) ? "[binary]" : payload.substr(0, 500);

  sqlite3_bind_text(stmt, 2, direction.c_str(),
                    static_cast<int>(direction.size()), SQLITE_TRANSIENT);
  sqlite3_bind_int(stmt, 3, static_cast<int>(type));
  sqlite3_bind_text(stmt, 4, type_name.c_str(),
                    static_cast<int>(type_name.size()), SQLITE_TRANSIENT);
  sqlite3_bind_int64(stmt, 5, static_cast<sqlite3_int64>(payload.size()));
  sqlite3_bind_text(stmt, 6, preview.c_str(), static_cast<int>(preview.size()),
                    SQLITE_TRANSIENT);
  sqlite3_bind_double(stmt, 7, now_unix_seconds());

  if (sqlite3_step(stmt) != SQLITE_DONE) {
    log_line(std::string("SQLite insert error: ") + sqlite3_errmsg(g_db));
  }
  sqlite3_finalize(stmt);
}

struct NodeConnection {
  int db_node_id = -1;
  int fd = -1;
  std::string ip;
  std::string name;
  std::string our_ip; // this computer's address, as this node reaches it
  int listen_port = 0;

  std::mutex queue_mutex;
  std::condition_variable queue_cv;
  std::deque<std::pair<dinf::MsgType, std::string>> send_queue;
  bool closed = false;

  // Heartbeat state: when the last pong arrived, what it reported, and whether
  // we have already declared this node lost.
  std::atomic<int64_t> last_pong_ms{0};
  // Transfer progress in each direction: any chunk moved counts as a sign of
  // life, so a heartbeat stuck behind a large message is not a false alarm.
  std::atomic<int64_t> last_send_progress_ms{0};
  std::atomic<int64_t> last_recv_progress_ms{0};
  std::mutex status_mutex;
  std::string last_status = "{}";
  std::atomic<bool> hb_lost{false};

  // Latest evidence that the node is alive: a pong, or bytes moving either way.
  int64_t last_alive_ms() const {
#ifdef DINF_TEST_PONG_ONLY
    return last_pong_ms.load(); // test build: the old pong-only rule
#else
    return std::max({last_pong_ms.load(), last_send_progress_ms.load(),
                     last_recv_progress_ms.load()});
#endif
  }

  void enqueue(dinf::MsgType type, const std::string &payload) {
    {
      std::lock_guard<std::mutex> lock(queue_mutex);
      if (closed) {
        return;
      }
      // Heartbeats jump the queue: a ping stuck behind megabytes of weights
      // would make a healthy node look dead.
      if (type == dinf::MsgType::HEARTBEAT_PING) {
        send_queue.emplace_front(type, payload);
      } else {
        send_queue.emplace_back(type, payload);
      }
    }
    queue_cv.notify_one();
  }

  void close_queue() {
    {
      std::lock_guard<std::mutex> lock(queue_mutex);
      closed = true;
    }
    queue_cv.notify_all();
  }
};

// Asynchronous event for the Python controller (no-op if none is connected).
void notify_controller(dinf::MsgType type, const std::string &msg) {
  std::lock_guard<std::mutex> lock(ctrl_send_mutex);
  int ctrl_fd = g_active_ctrl_fd.load();
  if (ctrl_fd != -1) {
    dinf::send_message(ctrl_fd, type, msg);
  }
}

std::mutex active_nodes_mutex;
std::unordered_map<int, std::shared_ptr<NodeConnection>> active_nodes;

// Same bytes on the wire as dinf::send_message, but the payload goes out in
// chunks and `progress` is stamped after each one that the OS accepts.
//
// Only LARGE transfers count as progress. A small write (a ping, an ACK) is
// accepted by the OS send buffer instantly even if the node is frozen, so it
// proves nothing. A large transfer fills that buffer within a few MB, and from
// then on a chunk is only accepted when the node actually reads.
bool send_message_progress(int fd, dinf::MsgType type, const std::string &payload,
                           std::atomic<int64_t> &progress) {
  const bool counts = payload.size() >= kTransferChunk;
  dinf::FrameHeader hdr{};
  hdr.msg_type = static_cast<uint8_t>(type);
  hdr.payload_len = htonl(static_cast<uint32_t>(payload.size()));
  if (!dinf::send_all(fd, &hdr, sizeof(hdr))) {
    return false;
  }
  size_t off = 0;
  while (off < payload.size()) {
    const size_t n = std::min(kTransferChunk, payload.size() - off);
    if (!dinf::send_all(fd, payload.data() + off, n)) {
      return false;
    }
    off += n;
    if (counts) {
      progress = now_ms();
    }
    if (g_debug_send_rate_kbps > 0) {
      std::this_thread::sleep_for(std::chrono::microseconds(
          n * 1000000ULL / (static_cast<uint64_t>(g_debug_send_rate_kbps) * 1024ULL)));
    }
  }
  return true;
}

// Same as dinf::recv_message, but reads the payload in chunks and calls
// `on_progress` whenever bytes arrive (not while waiting for a new message).
bool recv_message_progress(int fd, dinf::MsgType &type, std::string &payload,
                           const std::function<void()> &on_progress) {
  dinf::FrameHeader hdr{};
  if (!dinf::recv_all(fd, &hdr, sizeof(hdr))) {
    return false;
  }
  on_progress();
  type = static_cast<dinf::MsgType>(hdr.msg_type);
  const uint32_t len = ntohl(hdr.payload_len);
  if (len > 64 * 1024 * 1024) {
    std::cerr << "Payload too large: " << len << " bytes\n";
    return false;
  }
  payload.resize(len);
  size_t off = 0;
  while (off < len) {
    const size_t n = std::min(kTransferChunk, static_cast<size_t>(len) - off);
    if (!dinf::recv_all(fd, &payload[off], n)) {
      return false;
    }
    off += n;
    on_progress();
  }
  return true;
}

void sender_loop(std::shared_ptr<NodeConnection> conn) {
  while (true) {
    std::pair<dinf::MsgType, std::string> item;
    {
      std::unique_lock<std::mutex> lock(conn->queue_mutex);
      conn->queue_cv.wait(
          lock, [&] { return conn->closed || !conn->send_queue.empty(); });
      if (conn->closed && conn->send_queue.empty()) {
        break;
      }
      item = std::move(conn->send_queue.front());
      conn->send_queue.pop_front();
    }

    if (send_message_progress(conn->fd, item.first, item.second,
                              conn->last_send_progress_ms)) {
      log_message_to_db(conn->db_node_id, "orch_to_node", item.first,
                        item.second);
    } else {
      log_line("[Node " + std::to_string(conn->db_node_id) +
               "] Failed to send [" + dinf::msg_type_name(item.first) +
               "]; closing the connection");
      // Make the failure visible: the receiving thread's recv() fails too, so
      // the node is removed and the controller is told, instead of the queue
      // silently growing forever.
      {
        std::lock_guard<std::mutex> lock(conn->queue_mutex);
        conn->closed = true;
        conn->send_queue.clear();
      }
      shutdown(conn->fd, SHUT_RDWR);
      break;
    }
  }
}

// Value of a whole-number field in our own hardware JSON, or 0.
int extract_int(const std::string &json, const std::string &field) {
  const std::string key = "\"" + field + "\":";
  const size_t pos = json.find(key);
  return pos == std::string::npos ? 0 : std::atoi(json.c_str() + pos + key.size());
}

// Value of a string field in our own hardware JSON (names have no escapes).
std::string extract_string(const std::string &json, const std::string &field) {
  const std::string key = "\"" + field + "\":";
  size_t start = json.find(key);
  if (start == std::string::npos ||
      (start = json.find('"', start + key.size())) == std::string::npos) {
    return "";
  }
  const size_t end = json.find('"', start + 1);
  return end == std::string::npos ? "" : json.substr(start + 1, end - start - 1);
}

// The address other nodes should use for this one. A node on the orchestrator's
// own computer may have connected through 127.0.0.1, which on any other
// computer means *that* computer. Once a node from another computer is here, we
// know the address it reached us at, so we hand that out instead.
// Call with active_nodes_mutex held.
std::string reachable_ip_locked(const NodeConnection &node) {
  if (node.ip.rfind("127.", 0) != 0) {
    return node.ip;
  }
  for (const auto &[id, other] : active_nodes) {
    if (other->ip.rfind("127.", 0) != 0) {
      return other->our_ip;
    }
  }
  return node.ip;
}

// A node with this name that is still answering. Two computers with the same
// name would share one node ID, and the second would silently replace the first.
bool name_in_use(const std::string &name) {
  std::lock_guard<std::mutex> lock(active_nodes_mutex);
  for (const auto &[id, c] : active_nodes) {
    if (c->name == name && !c->hb_lost.load()) {
      return true;
    }
  }
  return false;
}

bool register_node_in_db(int conn_id, const std::string &ip,
                         const std::string &hw_json, int &db_node_id,
                         int &session_id) {
  std::string tmp_path = "/tmp/dinf_reg_" + std::to_string(conn_id) + ".json";
  {
    std::ofstream out(tmp_path);
    if (!out) {
      return false;
    }
    out << hw_json;
  }

  std::string cmd = "\"" + dinf::find_python_bin() + "\" \"../orchestrator/db_bridge.py\" register \"" +
                    ip + "\" \"" + tmp_path + "\"";
  FILE *pipe = popen(cmd.c_str(), "r");
  if (!pipe) {
    std::remove(tmp_path.c_str());
    return false;
  }

  char buf[128] = {};
  bool ok = false;
  if (fgets(buf, sizeof(buf), pipe) != nullptr) {
    std::istringstream iss(buf);
    if (iss >> db_node_id >> session_id) {
      ok = true;
    }
  }
  int rc = pclose(pipe);
  std::remove(tmp_path.c_str());
  return ok && rc == 0;
}

void disconnect_node_in_db(int db_node_id, int session_id) {
  std::string cmd = "\"" + dinf::find_python_bin() + "\" \"../orchestrator/db_bridge.py\" disconnect " +
                    std::to_string(db_node_id) + " " +
                    std::to_string(session_id);
  std::system(cmd.c_str());
}

// Send a JSON payload in-memory to an active node via its dedicated send queue.
bool send_json_to_node(int node_id, const std::string &json_payload,
                       dinf::MsgType type = dinf::MsgType::ASSIGN_CHAIN) {
  std::shared_ptr<NodeConnection> target;
  {
    std::lock_guard<std::mutex> lock(active_nodes_mutex);
    auto it = active_nodes.find(node_id);
    if (it == active_nodes.end()) {
      log_line("send_json_to_node failed: Node " + std::to_string(node_id) +
               " not active.");
      return false;
    }
    target = it->second;
  }

  target->enqueue(type, json_payload);
  return true;
}

// The chain set with `chain`, `connect` or `chain auto`: nodes in the order the
// activations travel. This is the *desired* chain only. The Python driver reads
// it from CLUSTER_STATUS, loads the weights, and sends the JOIN_PEER messages
// with the right generation when a run starts.
struct Stage {
  int node_id = 0;
  int half_layers = 0; // 0 for every stage = split the model evenly
};
std::mutex chain_mutex;
std::vector<Stage> g_chain;

std::vector<Stage> get_chain() {
  std::lock_guard<std::mutex> lock(chain_mutex);
  return g_chain;
}

// 11 half layers -> "5.5": five layers plus the attention of the next one.
std::string layers_to_string(int half_layers) {
  return std::to_string(half_layers / 2) + (half_layers % 2 ? ".5" : "");
}

std::string chain_to_string(const std::vector<Stage> &chain) {
  std::string out;
  for (size_t i = 0; i < chain.size(); ++i) {
    out += (i ? " -> " : "") + std::to_string(chain[i].node_id);
    if (chain[i].half_layers > 0) {
      out += " (" + layers_to_string(chain[i].half_layers) + " layers)";
    }
  }
  return out.empty() ? "(empty)" : out;
}

bool node_is_connected(int node_id) {
  std::lock_guard<std::mutex> lock(active_nodes_mutex);
  return active_nodes.count(node_id) > 0;
}

// Replace the whole chain. Returns "" or the reason why nothing was changed.
std::string set_chain(const std::vector<Stage> &chain) {
  for (size_t i = 0; i < chain.size(); ++i) {
    const std::string id = std::to_string(chain[i].node_id);
    if (!node_is_connected(chain[i].node_id)) {
      return "Chain not changed: node " + id + " is not connected (see 'nodes').";
    }
    for (size_t j = 0; j < i; ++j) {
      if (chain[j].node_id == chain[i].node_id) {
        return "Chain not changed: node " + id + " appears twice.";
      }
    }
  }
  {
    std::lock_guard<std::mutex> lock(chain_mutex);
    g_chain = chain;
  }
  log_line("Chain: " + chain_to_string(chain));
  return "";
}

// `connect a b`: grow the chain by one link, at its end (a is the last node)
// or at its start (b is the first node). The first link starts a new chain.
// Layer counts no longer fit a longer chain, so it goes back to an even split.
std::string connect_two_nodes(int from, int to) {
  std::vector<Stage> chain = get_chain();
  for (Stage &s : chain) {
    s.half_layers = 0;
  }
  if (chain.empty()) {
    chain = {{from, 0}, {to, 0}};
  } else if (chain.back().node_id == from) {
    chain.push_back({to, 0});
  } else if (chain.front().node_id == to) {
    chain.insert(chain.begin(), {from, 0});
  } else {
    return "Chain not changed: " + std::to_string(from) + " -> " +
           std::to_string(to) + " does not extend " + chain_to_string(chain) +
           ". Use 'chain <id> <id> ...' to replace it.";
  }
  return set_chain(chain);
}

// Read "2 1 3" (even split) or "2:5.5 1:6.5" (node:layers, for every node).
// Halves are allowed because a layer can be cut between attention and FFN.
bool parse_chain(const std::string &text, std::vector<Stage> &chain) {
  std::istringstream iss(text);
  std::string word;
  while (iss >> word) {
    std::istringstream item(word);
    Stage s;
    char colon = 0;
    if (!(item >> s.node_id)) {
      return false;
    }
    if (item >> colon) {
      double layers = 0;
      if (colon != ':' || !(item >> layers) || layers < 0.5 || layers > 10000 ||
          layers * 2 != static_cast<int>(layers * 2)) {
        return false;
      }
      s.half_layers = static_cast<int>(layers * 2);
    }
    if (item >> colon) {
      return false; // something left over, such as "2:6x"
    }
    chain.push_back(s);
    if ((s.half_layers > 0) != (chain.front().half_layers > 0)) {
      return false; // layer counts for some nodes only
    }
  }
  return !chain.empty();
}

// `chain auto [min_nodes]`: orchestrator/measure.py measures the nodes, plans
// the fastest chain and sets it through the control port (SET_CHAIN).
void run_chain_auto(const std::string &arg) {
  std::istringstream iss(arg);
  int min_nodes = 1;
  std::string rest;
  if ((!arg.empty() && !(iss >> min_nodes)) || iss >> rest || min_nodes < 1) {
    log_line("Usage: chain auto [minimum number of nodes]");
    return;
  }
  const std::string cmd = "\"" + dinf::find_python_bin() +
                          "\" \"../orchestrator/measure.py\" --min-nodes " +
                          std::to_string(min_nodes);
  if (std::system(cmd.c_str()) != 0) {
    log_line("Chain not changed: chain auto failed.");
  }
}

void print_nodes() {
  const std::vector<Stage> chain = get_chain();
  std::lock_guard<std::mutex> lock(active_nodes_mutex);
  if (active_nodes.empty()) {
    log_line("No active nodes.");
  }
  for (const auto &[id, c] : active_nodes) {
    std::string role = "  (spare)";
    for (size_t i = 0; i < chain.size(); ++i) {
      if (chain[i].node_id == id) {
        role = "  (stage " + std::to_string(i + 1) + ")";
      }
    }
    log_line("  node_id=" + std::to_string(id) + " (" + c->name + ") -> " +
             reachable_ip_locked(*c) + ":" +
             std::to_string(c->listen_port) + role);
  }
}

void handle_node(int node_fd, int conn_id, std::string node_ip) {
  log_line("[Conn " + std::to_string(conn_id) + "] Connected from " + node_ip +
           " (fd=" + std::to_string(node_fd) + ")");

  int db_node_id = -1;
  int session_id = -1;
  std::shared_ptr<NodeConnection> conn;
  std::thread sender_thread;

  dinf::MsgType type;
  std::string msg;

  auto on_recv_progress = [&conn]() {
    if (conn) {
      conn->last_recv_progress_ms = now_ms();
    }
  };
  while (recv_message_progress(node_fd, type, msg, on_recv_progress)) {
    if (type == dinf::MsgType::HARDWARE_INFO && db_node_id == -1) {
      const std::string name = extract_string(msg, "node_name");
      const int version = extract_int(msg, "protocol");
      std::string refusal;
      if (version != dinf::kProtocolVersion) {
        refusal = "node '" + name + "' at " + node_ip + " runs " +
                  (version < dinf::kProtocolVersion ? "an older" : "a newer") +
                  " version than the orchestrator; run 'git pull' and recompile "
                  "on both computers";
      } else if (name_in_use(name)) {
        refusal = "a node named '" + name +
                  "' is already connected; choose another --name";
      }
      if (!refusal.empty()) {
        log_line("[Conn " + std::to_string(conn_id) + "] Refused: " + refusal);
        dinf::send_message(node_fd, dinf::MsgType::DISCONNECT, refusal);
        break;
      }
      if (register_node_in_db(conn_id, node_ip, msg, db_node_id, session_id)) {
        conn = std::make_shared<NodeConnection>();
        conn->db_node_id = db_node_id;
        conn->fd = node_fd;
        conn->ip = node_ip;
        conn->name = name;
        sockaddr_in ours{};
        socklen_t ours_len = sizeof(ours);
        char our_ip[INET_ADDRSTRLEN] = {};
        if (getsockname(node_fd, reinterpret_cast<sockaddr *>(&ours), &ours_len) == 0) {
          inet_ntop(AF_INET, &ours.sin_addr, our_ip, sizeof(our_ip));
        }
        conn->our_ip = our_ip;
        conn->listen_port = extract_int(msg, "listen_port");
        conn->last_pong_ms = now_ms();

        {
          std::lock_guard<std::mutex> lock(active_nodes_mutex);
          active_nodes[db_node_id] = conn;
        }
        sender_thread = std::thread(sender_loop, conn);

        log_message_to_db(db_node_id, "node_to_orch", type, msg);
        log_line("[Conn " + std::to_string(conn_id) +
                 "] Registered in DB as node_id=" + std::to_string(db_node_id) +
                 ", session_id=" + std::to_string(session_id) +
                 ", listen_port=" + std::to_string(conn->listen_port));

        std::string reply = "registered node_id=" + std::to_string(db_node_id) +
                            ", session_id=" + std::to_string(session_id);
        conn->enqueue(dinf::MsgType::ACK, reply);
      } else {
        log_message_to_db(-1, "node_to_orch", type, msg);
        log_line("[Conn " + std::to_string(conn_id) +
                 "] Failed to register in DB");
        dinf::send_message(node_fd, dinf::MsgType::ERROR,
                           "registration failed");
      }
      continue;
    }

    log_message_to_db(db_node_id, "node_to_orch", type, msg);
    if (should_log_to_db(type)) {
      if (dinf::is_binary_payload(type)) {
        log_line("[Node " + std::to_string(db_node_id) + "] [" +
                 dinf::msg_type_name(type) + "] (" +
                 std::to_string(msg.size()) + " bytes, binary)");
      } else {
        log_line("[Node " + std::to_string(db_node_id) + "] [" +
                 dinf::msg_type_name(type) + "] (" +
                 std::to_string(msg.size()) + " bytes): " + msg);
      }
    }

    if (type == dinf::MsgType::DISCONNECT) {
      break;
    } else if (type == dinf::MsgType::TASK_COMPLETE) {
      // Read the controller fd under the lock so it can't be closed meanwhile.
      std::lock_guard<std::mutex> lock(ctrl_send_mutex);
      int ctrl_fd = g_active_ctrl_fd.load();
      if (ctrl_fd != -1) {
        dinf::send_message(ctrl_fd, dinf::MsgType::TASK_COMPLETE, msg);
      }
      // If this was a dedicated return-only socket (not registered as a node),
      // keep listening for further TASK_COMPLETE tensors without DB noise.
    } else if ((type == dinf::MsgType::ACK || type == dinf::MsgType::ERROR) &&
               conn) {
      // Node errors use NODE_ERROR (not ERROR) so Python can tell them apart
      // from the orchestrator's own replies to its control commands.
      dinf::MsgType fwd_type = (type == dinf::MsgType::ACK)
                                   ? dinf::MsgType::NODE_ACK
                                   : dinf::MsgType::NODE_ERROR;
      std::string tagged = "[node " + std::to_string(db_node_id) + "] " + msg;
      std::lock_guard<std::mutex> lock(ctrl_send_mutex);
      int ctrl_fd = g_active_ctrl_fd.load();
      if (ctrl_fd != -1) {
        dinf::send_message(ctrl_fd, fwd_type, tagged);
      }
    } else if (type == dinf::MsgType::HEARTBEAT_PONG && conn) {
      conn->last_pong_ms = now_ms();
      {
        std::lock_guard<std::mutex> lock(conn->status_mutex);
        conn->last_status = msg.empty() ? "{}" : msg;
      }
      if (conn->hb_lost.exchange(false)) {
        log_line("[Heartbeat] Node " + std::to_string(db_node_id) +
                 " is answering again");
      }
    } else if (type == dinf::MsgType::RESOURCE_EXHAUSTED && conn) {
      conn->enqueue(dinf::MsgType::ACK,
                    "resource alert noted, pausing task dispatch");
    }
  }

  if (conn) {
    {
      std::lock_guard<std::mutex> lock(active_nodes_mutex);
      // Only if it is still ours: the node may already have reconnected.
      auto it = active_nodes.find(db_node_id);
      if (it != active_nodes.end() && it->second == conn) {
        active_nodes.erase(it);
      }
    }
    // Tell a waiting Python controller, so it fails fast instead of hanging.
    notify_controller(dinf::MsgType::NODE_ERROR,
                      "[node " + std::to_string(db_node_id) + "] disconnected");
    conn->close_queue();
    if (sender_thread.joinable()) {
      sender_thread.join();
    }
  }

  if (db_node_id != -1 && session_id != -1) {
    disconnect_node_in_db(db_node_id, session_id);
    log_line("[Node " + std::to_string(db_node_id) + "] Session " +
             std::to_string(session_id) + " closed in DB");
  } else {
    log_line("[Conn " + std::to_string(conn_id) + "] Disconnected");
  }

  close(node_fd);
}

// Ping every node every g_hb_ms. A node that misses g_hb_misses pongs in a
// row is declared lost (once) and the Python controller is told. Pongs carry
// the node's status (per-conversation counters, progress, ACKs).
void heartbeat_loop() {
  while (g_running) {
    std::this_thread::sleep_for(std::chrono::milliseconds(g_hb_ms));
    std::vector<std::shared_ptr<NodeConnection>> nodes;
    {
      std::lock_guard<std::mutex> lock(active_nodes_mutex);
      for (const auto &[id, c] : active_nodes) {
        nodes.push_back(c);
      }
    }
    const int64_t now = now_ms();
    for (const auto &c : nodes) {
      c->enqueue(dinf::MsgType::HEARTBEAT_PING, "");
      const int64_t silent = now - c->last_alive_ms();
      if (silent > static_cast<int64_t>(g_hb_ms) * g_hb_misses + g_hb_ms / 2 &&
          !c->hb_lost.exchange(true)) {
        std::string msg = "[node " + std::to_string(c->db_node_id) +
                          "] heartbeat lost (no pong and no transfer progress for " +
                          std::to_string(silent) + " ms)";
        log_line("[Heartbeat] " + msg);
        notify_controller(dinf::MsgType::NODE_ERROR, msg);
      }
    }
  }
}

// JSON snapshot of every connected node for the Python controller.
std::string cluster_status_json() {
  std::vector<std::shared_ptr<NodeConnection>> nodes;
  std::vector<std::string> ips;
  {
    std::lock_guard<std::mutex> lock(active_nodes_mutex);
    for (const auto &[id, c] : active_nodes) {
      nodes.push_back(c);
      ips.push_back(reachable_ip_locked(*c));
    }
  }
  const int64_t now = now_ms();
  std::ostringstream os;
  os << "{\"protocol\":" << dinf::kProtocolVersion << ",\"hb_ms\":" << g_hb_ms << ",\"hb_misses\":" << g_hb_misses
     << ",\"chain\":[";
  const std::vector<Stage> chain = get_chain();
  for (size_t i = 0; i < chain.size(); ++i) {
    os << (i ? "," : "") << chain[i].node_id;
  }
  os << "],\"chain_layers\":["; // empty = split evenly
  for (size_t i = 0; i < chain.size() && chain[i].half_layers > 0; ++i) {
    os << (i ? "," : "") << layers_to_string(chain[i].half_layers);
  }
  os << "],\"nodes\":[";
  bool first = true;
  for (size_t i = 0; i < nodes.size(); ++i) {
    const auto &c = nodes[i];
    const int64_t silent = now - c->last_alive_ms();
    const int64_t since_pong = now - c->last_pong_ms.load();
    const int64_t last_progress = std::max(c->last_send_progress_ms.load(),
                                           c->last_recv_progress_ms.load());
    const int64_t since_progress = last_progress > 0 ? now - last_progress : -1;
    const bool alive = !c->hb_lost.load() &&
                       silent <= static_cast<int64_t>(g_hb_ms) * g_hb_misses;
    std::string status;
    {
      std::lock_guard<std::mutex> lock(c->status_mutex);
      status = c->last_status;
    }
    if (!first) {
      os << ",";
    }
    first = false;
    os << "{\"id\":" << c->db_node_id << ",\"ip\":\"" << ips[i]
       << "\",\"port\":" << c->listen_port << ",\"alive\":"
       << (alive ? "true" : "false") << ",\"ms_since_pong\":" << since_pong
       << ",\"ms_since_progress\":" << since_progress
       << ",\"status\":" << status << "}";
  }
  os << "]}";
  return os.str();
}

// Send small messages at once. Otherwise Nagle's algorithm holds back the end of
// a message until the other side's delayed ACK arrives: about 40 ms per token.
void set_no_delay(int fd) {
  int one = 1;
  setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
}

void accept_loop() {
  int next_conn_id = 1;
  while (g_running) {
    sockaddr_in node_addr{};
    socklen_t node_len = sizeof(node_addr);
    int node_fd = accept(g_server_fd, reinterpret_cast<sockaddr *>(&node_addr),
                         &node_len);

    if (node_fd == -1) {
      if (!g_running) {
        break;
      }
      continue;
    }

#ifdef __APPLE__
    int no_sigpipe = 1;
    setsockopt(node_fd, SOL_SOCKET, SO_NOSIGPIPE, &no_sigpipe,
               sizeof(no_sigpipe));
#endif
    set_no_delay(node_fd);

    char ip_buf[INET_ADDRSTRLEN] = {};
    inet_ntop(AF_INET, &node_addr.sin_addr, ip_buf, sizeof(ip_buf));
    std::string node_ip = ip_buf;

    int conn_id = next_conn_id++;
    std::thread(handle_node, node_fd, conn_id, node_ip).detach();
  }
}

void handle_control_client(int ctrl_fd) {
  // One controller at a time: node events go to a single connection, so a
  // second one (say `chain auto` during a run) would steal the first one's.
  // Wait briefly in case the previous one is just closing.
  int none = -1;
  for (int i = 0; !g_active_ctrl_fd.compare_exchange_strong(none, ctrl_fd); ++i) {
    none = -1;
    if (i == 20) {
      dinf::send_message(ctrl_fd, dinf::MsgType::ERROR,
                         "the orchestrator is busy with another run or 'chain auto'");
      shutdown(ctrl_fd, SHUT_WR);
      timeval tv{2, 0};
      setsockopt(ctrl_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
      char buf[256];
      while (recv(ctrl_fd, buf, sizeof(buf), 0) > 0) { // let it read the reason
      }
      close(ctrl_fd);
      return;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  log_line("[Control] Python controller connected");
  dinf::MsgType type;
  std::string raw_payload;

  while (g_running && dinf::recv_message(ctrl_fd, type, raw_payload)) {
    if (type == dinf::MsgType::ALLOC_CONV_ID) {
      uint64_t conv_id = g_next_conv_id.fetch_add(1);
      std::string out(8, '\0');
      for (int i = 0; i < 8; ++i) {
        out[7 - i] = static_cast<char>((conv_id >> (i * 8)) & 0xFF);
      }
      std::lock_guard<std::mutex> lock(ctrl_send_mutex);
      dinf::send_message(ctrl_fd, dinf::MsgType::ALLOC_CONV_ID, out);
      continue;
    }

    if (type == dinf::MsgType::CLUSTER_STATUS) {
      std::string status = cluster_status_json();
      std::lock_guard<std::mutex> lock(ctrl_send_mutex);
      dinf::send_message(ctrl_fd, dinf::MsgType::CLUSTER_STATUS, status);
      continue;
    }

    if (type == dinf::MsgType::SET_CHAIN) {
      std::vector<Stage> chain;
      const std::string error = parse_chain(raw_payload, chain)
                                    ? set_chain(chain)
                                    : "bad SET_CHAIN payload";
      std::lock_guard<std::mutex> lock(ctrl_send_mutex);
      dinf::send_message(ctrl_fd,
                         error.empty() ? dinf::MsgType::ACK : dinf::MsgType::ERROR,
                         error.empty() ? "chain set" : error);
      continue;
    }

    if (raw_payload.size() < 4) {
      std::lock_guard<std::mutex> lock(ctrl_send_mutex);
      dinf::send_message(ctrl_fd, dinf::MsgType::ERROR,
                         "control payload must include 4-byte target node_id");
      continue;
    }

    uint32_t net_id = 0;
    std::memcpy(&net_id, raw_payload.data(), 4);
    int target_node_id = static_cast<int>(ntohl(net_id));
    std::string payload = raw_payload.substr(4);

    if (send_json_to_node(target_node_id, payload, type)) {
      std::lock_guard<std::mutex> lock(ctrl_send_mutex);
      dinf::send_message(ctrl_fd, dinf::MsgType::ACK,
                         "queued " + dinf::msg_type_name(type) + " for node " +
                             std::to_string(target_node_id));
    } else {
      std::lock_guard<std::mutex> lock(ctrl_send_mutex);
      dinf::send_message(ctrl_fd, dinf::MsgType::ERROR,
                         "node " + std::to_string(target_node_id) +
                             " not active");
    }
  }

  {
    // Clear and close under the send lock so node threads never write to a
    // closed (or reused) fd.
    std::lock_guard<std::mutex> lock(ctrl_send_mutex);
    int expected = ctrl_fd;
    g_active_ctrl_fd.compare_exchange_strong(expected, -1);
    close(ctrl_fd);
  }
  log_line("[Control] Python controller disconnected");
}

void control_accept_loop() {
  while (g_running) {
    int ctrl_fd = accept(g_ctrl_fd, nullptr, nullptr);
    if (ctrl_fd == -1) {
      if (!g_running) {
        break;
      }
      continue;
    }
#ifdef __APPLE__
    int no_sigpipe = 1;
    setsockopt(ctrl_fd, SOL_SOCKET, SO_NOSIGPIPE, &no_sigpipe,
               sizeof(no_sigpipe));
#endif
    set_no_delay(ctrl_fd);
    std::thread(handle_control_client, ctrl_fd).detach();
  }
}

int main() {
  if (const char *hb = std::getenv("DINF_HB_MS")) {
    g_hb_ms = std::max(50, std::atoi(hb));
  }
  if (const char *rate = std::getenv("DINF_DEBUG_SEND_RATE_KBPS")) {
    g_debug_send_rate_kbps = std::max(0, std::atoi(rate));
    if (g_debug_send_rate_kbps > 0) {
      log_line("[Test] Sending rate capped at " + std::to_string(g_debug_send_rate_kbps) +
               " KB/s");
    }
  }
  if (std::system(("\"" + dinf::find_python_bin() + "\" \"../orchestrator/db_bridge.py\" init").c_str()) != 0) {
    std::cerr << "Failed to initialize SQLite database\n";
    return 1;
  }

  if (sqlite3_open("../orchestrator/cluster.db", &g_db) != SQLITE_OK) {
    std::cerr << "Failed to open cluster.db: " << sqlite3_errmsg(g_db) << "\n";
    return 1;
  }
  sqlite3_busy_timeout(g_db, 15000);

  g_server_fd = socket(AF_INET, SOCK_STREAM, 0);
  if (g_server_fd == -1) {
    perror("socket");
    sqlite3_close(g_db);
    return 1;
  }

  int opt = 1;
  setsockopt(g_server_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

  sockaddr_in server_addr{};
  server_addr.sin_family = AF_INET;
  server_addr.sin_addr.s_addr = INADDR_ANY;
  server_addr.sin_port = htons(8080);

  if (bind(g_server_fd, reinterpret_cast<sockaddr *>(&server_addr),
           sizeof(server_addr)) == -1) {
    perror("bind");
    close(g_server_fd);
    sqlite3_close(g_db);
    return 1;
  }

  if (listen(g_server_fd, 10) == -1) {
    perror("listen");
    close(g_server_fd);
    sqlite3_close(g_db);
    return 1;
  }

  // Localhost-only control socket for Python Orchestrator (127.0.0.1:8079)
  g_ctrl_fd = socket(AF_INET, SOCK_STREAM, 0);
  if (g_ctrl_fd == -1) {
    perror("control socket");
    close(g_server_fd);
    sqlite3_close(g_db);
    return 1;
  }
  setsockopt(g_ctrl_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

  sockaddr_in ctrl_addr{};
  ctrl_addr.sin_family = AF_INET;
  ctrl_addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  ctrl_addr.sin_port = htons(8079);

  if (bind(g_ctrl_fd, reinterpret_cast<sockaddr *>(&ctrl_addr),
           sizeof(ctrl_addr)) == -1) {
    perror("control bind");
    close(g_ctrl_fd);
    close(g_server_fd);
    sqlite3_close(g_db);
    return 1;
  }

  if (listen(g_ctrl_fd, 5) == -1) {
    perror("control listen");
    close(g_ctrl_fd);
    close(g_server_fd);
    sqlite3_close(g_db);
    return 1;
  }

  log_line("Orchestrator listening on :8080 (nodes) and 127.0.0.1:8079 (Python "
           "control)...");
  std::thread accept_thread(accept_loop);
  std::thread ctrl_thread(control_accept_loop);
  std::thread hb_thread(heartbeat_loop);

  log_line("Commands:\n"
           "  nodes                     List active nodes\n"
           "  chain auto [min_nodes]    Measure the nodes and pick the fastest chain\n"
           "  chain <id> <id> ...       Set the chain, in this order (even split)\n"
           "  chain <id>:<layers> ...   Set the chain and each node's layers (5.5 = 5 + an attention)\n"
           "  connect <id1> <id2>       Add the link id1 -> id2 to the chain\n"
           "  chain                     Show the chain\n"
           "  chain clear               Empty the chain\n"
           "  ping <id>                 Send HEARTBEAT_PING to node\n"
           "  quit                      Shut down orchestrator");

  std::string line;
  while (std::getline(std::cin, line)) {
    if (line == "quit") {
      break;
    } else if (line == "nodes") {
      print_nodes();
    } else if (line.rfind("connect ", 0) == 0) {
      std::istringstream iss(line.substr(8));
      int from = 0, to = 0;
      std::string rest;
      std::string error = "Usage: connect <from_id> <to_id>";
      if (iss >> from >> to && !(iss >> rest)) {
        error = connect_two_nodes(from, to);
      }
      if (!error.empty()) {
        log_line(error);
      }
    } else if (line == "chain") {
      log_line("Chain: " + chain_to_string(get_chain()));
    } else if (line == "chain clear") {
      set_chain({});
    } else if (line == "chain auto" || line.rfind("chain auto ", 0) == 0) {
      run_chain_auto(line.substr(10));
    } else if (line.rfind("chain ", 0) == 0) {
      std::vector<Stage> chain;
      std::string error = "Usage: chain <id> <id> ...   or   chain <id>:<layers> ...   "
                          "(also 'chain', 'chain auto', 'chain clear')";
      if (parse_chain(line.substr(6), chain)) {
        error = set_chain(chain);
      }
      if (!error.empty()) {
        log_line(error);
      }
    } else if (line.rfind("ping ", 0) == 0) {
      int id = 0;
      std::istringstream iss(line.substr(5));
      if (iss >> id) {
        send_json_to_node(id, "ping", dinf::MsgType::HEARTBEAT_PING);
      }
    } else if (line.rfind("send ", 0) == 0) {
      std::istringstream iss(line.substr(5));
      int id = 0;
      std::string json_payload;
      if (iss >> id && std::getline(iss >> std::ws, json_payload)) {
        send_json_to_node(id, json_payload);
      } else {
        log_line("Usage: send <node_id> <json_payload>");
      }
    }
  }

  g_running = false;
  shutdown(g_server_fd, SHUT_RDWR);
  close(g_server_fd);
  shutdown(g_ctrl_fd, SHUT_RDWR);
  close(g_ctrl_fd);
  if (accept_thread.joinable()) {
    accept_thread.join();
  }
  if (ctrl_thread.joinable()) {
    ctrl_thread.join();
  }
  if (hb_thread.joinable()) {
    hb_thread.join();
  }
  sqlite3_close(g_db);
  return 0;
}
