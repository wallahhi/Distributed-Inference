#include "protocol.hpp"
#include <arpa/inet.h>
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
#include <queue>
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

void log_line(const std::string &msg) {
  std::lock_guard<std::mutex> lock(log_mutex);
  std::cout << msg << std::endl;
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
  int listen_port = 0;

  std::mutex queue_mutex;
  std::condition_variable queue_cv;
  std::queue<std::pair<dinf::MsgType, std::string>> send_queue;
  bool closed = false;

  void enqueue(dinf::MsgType type, const std::string &payload) {
    {
      std::lock_guard<std::mutex> lock(queue_mutex);
      if (closed) {
        return;
      }
      send_queue.emplace(type, payload);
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

std::mutex active_nodes_mutex;
std::unordered_map<int, std::shared_ptr<NodeConnection>> active_nodes;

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
      conn->send_queue.pop();
    }

    if (dinf::send_message(conn->fd, item.first, item.second)) {
      log_message_to_db(conn->db_node_id, "orch_to_node", item.first,
                        item.second);
    } else {
      log_line("[Node " + std::to_string(conn->db_node_id) +
               "] Failed to send [" + dinf::msg_type_name(item.first) + "]");
      break;
    }
  }
}

int extract_listen_port(const std::string &hw_json) {
  const std::string key = "\"listen_port\":";
  size_t pos = hw_json.find(key);
  if (pos == std::string::npos) {
    return 0;
  }
  pos += key.size();
  while (pos < hw_json.size() && hw_json[pos] == ' ') {
    ++pos;
  }
  try {
    return std::stoi(hw_json.substr(pos));
  } catch (...) {
    return 0;
  }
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

  std::string cmd = "python3 \"../orchestrator/db_bridge.py\" register \"" +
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
  std::string cmd = "python3 \"../orchestrator/db_bridge.py\" disconnect " +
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

// Placeholder: will return the ordered list of node_ids forming the chain.
// Algorithm to be implemented later.
std::vector<int> decide_node_chain() {
  // TODO: Implement chain selection algorithm using cluster.db hardware stats.
  return {};
}

// Establish a TCP connection from sender_id -> listener_id by sending
// listener's IP and listen_port to the sender via JOIN_PEER.
bool connect_two_nodes(int sender_id, int listener_id) {
  std::shared_ptr<NodeConnection> sender;
  std::shared_ptr<NodeConnection> listener;
  {
    std::lock_guard<std::mutex> lock(active_nodes_mutex);
    auto it_s = active_nodes.find(sender_id);
    if (it_s == active_nodes.end()) {
      log_line("connect_two_nodes failed: sender node_id not active");
      return false;
    }
    sender = it_s->second;

    if (listener_id != 0) {
      auto it_l = active_nodes.find(listener_id);
      if (it_l == active_nodes.end()) {
        log_line("connect_two_nodes failed: listener node_id not active");
        return false;
      }
      listener = it_l->second;
    }
  }

  std::string target =
      (listener_id == 0)
          ? "127.0.0.1 8080"
          : (listener->ip + " " + std::to_string(listener->listen_port));
  sender->enqueue(dinf::MsgType::JOIN_PEER, target);
  log_line("Instructed Node " + std::to_string(sender_id) +
           " to connect to " +
           (listener_id == 0 ? "Orchestrator" : "Node " + std::to_string(listener_id)) +
           " (" + target + ")");
  return true;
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

  while (dinf::recv_message(node_fd, type, msg)) {
    if (type == dinf::MsgType::HARDWARE_INFO && db_node_id == -1) {
      if (register_node_in_db(conn_id, node_ip, msg, db_node_id, session_id)) {
        conn = std::make_shared<NodeConnection>();
        conn->db_node_id = db_node_id;
        conn->fd = node_fd;
        conn->ip = node_ip;
        conn->listen_port = extract_listen_port(msg);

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
    } else if (type == dinf::MsgType::HEARTBEAT_PING && conn) {
      conn->enqueue(dinf::MsgType::HEARTBEAT_PONG, "pong");
    } else if (type == dinf::MsgType::RESOURCE_EXHAUSTED && conn) {
      conn->enqueue(dinf::MsgType::ACK,
                    "resource alert noted, pausing task dispatch");
    }
  }

  if (conn) {
    {
      std::lock_guard<std::mutex> lock(active_nodes_mutex);
      active_nodes.erase(db_node_id);
    }
    {
      // Tell a waiting Python controller, so it fails fast instead of hanging.
      std::lock_guard<std::mutex> lock(ctrl_send_mutex);
      int ctrl_fd = g_active_ctrl_fd.load();
      if (ctrl_fd != -1) {
        dinf::send_message(ctrl_fd, dinf::MsgType::ERROR,
                           "[node " + std::to_string(db_node_id) +
                               "] disconnected");
      }
    }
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

    char ip_buf[INET_ADDRSTRLEN] = {};
    inet_ntop(AF_INET, &node_addr.sin_addr, ip_buf, sizeof(ip_buf));
    std::string node_ip = ip_buf;

    int conn_id = next_conn_id++;
    std::thread(handle_node, node_fd, conn_id, node_ip).detach();
  }
}

void handle_control_client(int ctrl_fd) {
  log_line("[Control] Python controller connected");
  g_active_ctrl_fd.store(ctrl_fd);
  dinf::MsgType type;
  std::string raw_payload;

  while (g_running && dinf::recv_message(ctrl_fd, type, raw_payload)) {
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
    std::thread(handle_control_client, ctrl_fd).detach();
  }
}

int main() {
  if (std::system("python3 \"../orchestrator/db_bridge.py\" init") != 0) {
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

  log_line("Commands:\n"
           "  nodes                     List active nodes\n"
           "  connect <id1> <id2>       Link node id1 -> node id2\n"
           "  chain                     Build chain via decide_node_chain()\n"
           "  ping <id>                 Send HEARTBEAT_PING to node\n"
           "  quit                      Shut down orchestrator");

  std::string line;
  while (std::getline(std::cin, line)) {
    if (line == "quit") {
      break;
    } else if (line == "nodes") {
      std::lock_guard<std::mutex> lock(active_nodes_mutex);
      if (active_nodes.empty()) {
        log_line("No active nodes.");
      } else {
        for (const auto &[id, c] : active_nodes) {
          log_line("  node_id=" + std::to_string(id) + " -> " + c->ip + ":" +
                   std::to_string(c->listen_port));
        }
      }
    } else if (line.rfind("connect ", 0) == 0) {
      std::istringstream iss(line.substr(8));
      int id1 = 0, id2 = 0;
      if (iss >> id1 >> id2) {
        connect_two_nodes(id1, id2);
      } else {
        log_line("Usage: connect <sender_node_id> <listener_node_id>");
      }
    } else if (line == "chain") {
      std::vector<int> chain = decide_node_chain();
      if (chain.size() < 2) {
        log_line("decide_node_chain() returned fewer than 2 nodes (stub).");
      } else {
        for (size_t i = 0; i + 1 < chain.size(); ++i) {
          connect_two_nodes(chain[i], chain[i + 1]);
        }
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
  sqlite3_close(g_db);
  return 0;
}
