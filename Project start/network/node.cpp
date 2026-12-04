#include "protocol.hpp"

#include <arpa/inet.h>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

std::mutex cout_mutex;
std::mutex peer_mutex;
std::mutex worker_mutex;
std::mutex orch_send_mutex;

int g_next_hop_fd = -1;
bool g_is_last_node = false; // set by JOIN_PEER "ORCH"
int g_peer_server_fd = -1;
int g_worker_fd = -1;
int g_orch_fd = -1;
pid_t g_worker_pid = -1;
std::atomic<bool> g_running{true};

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

std::string find_python_bin() {
  if (access("/opt/anaconda3/bin/python3", X_OK) == 0) {
    return "/opt/anaconda3/bin/python3";
  }
  return "python3";
}

std::string collect_hardware_json() {
  const std::string tmp_path =
      "/tmp/dinf_hw_profile_" + std::to_string(getpid()) + ".json";
  const std::string cmd = find_python_bin() +
                          " \"../node/hardware_info.py\" --out \"" + tmp_path +
                          "\"";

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

int connect_tcp(const std::string &ip, int port, bool quiet = false) {
  int fd = socket(AF_INET, SOCK_STREAM, 0);
  if (fd == -1) {
    if (!quiet) {
      perror("socket");
    }
    return -1;
  }

#ifdef __APPLE__
  int no_sigpipe = 1;
  setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &no_sigpipe, sizeof(no_sigpipe));
#endif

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

  if (connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == -1) {
    if (!quiet) {
      perror("connect");
    }
    close(fd);
    return -1;
  }
  return fd;
}

bool start_python_worker(int worker_port) {
  pid_t pid = fork();
  if (pid < 0) {
    perror("fork worker");
    return false;
  }
  if (pid == 0) {
    std::string py = find_python_bin();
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
  if (!dinf::recv_message(g_worker_fd, reply_type, reply)) {
    reply_type = dinf::MsgType::ERROR;
    reply = "worker closed connection";
    return false;
  }
  return true;
}

void process_infer_task(const std::string &payload) {
  dinf::MsgType w_rtype;
  std::string w_out;
  if (!forward_to_worker(dinf::MsgType::INFER_TASK, payload, w_rtype, w_out) ||
      w_rtype != dinf::MsgType::TASK_COMPLETE) {
    safe_print("[Infer] Worker error: " + w_out);
    send_to_orch(dinf::MsgType::ERROR, w_out);
    return;
  }

  std::lock_guard<std::mutex> lock(peer_mutex);
  if (g_is_last_node) {
    // Final node: return the hidden state over our existing orchestrator link.
    send_to_orch(dinf::MsgType::TASK_COMPLETE, w_out);
    safe_print("[Infer] Final node: sent TASK_COMPLETE (" +
               std::to_string(w_out.size()) + " bytes) to orchestrator");
  } else if (g_next_hop_fd != -1) {
    if (!dinf::send_message(g_next_hop_fd, dinf::MsgType::INFER_TASK, w_out)) {
      safe_print("[Infer] Failed to forward INFER_TASK to next node");
      send_to_orch(dinf::MsgType::ERROR, "failed forwarding to next node");
    } else {
      safe_print("[Infer] Forwarded INFER_TASK (" +
                 std::to_string(w_out.size()) + " bytes) to next node");
    }
  } else {
    // Middle node without a next hop: never pretend to be the final node.
    safe_print("[Infer] No next hop assigned and not marked as last node");
    send_to_orch(dinf::MsgType::ERROR,
                 "no next hop assigned (send JOIN_PEER first)");
  }
}

void handle_peer_client(int peer_fd, std::string peer_ip) {
  safe_print("[PeerServer] Peer connected from " + peer_ip);

  dinf::MsgType type;
  std::string payload;
  while (dinf::recv_message(peer_fd, type, payload)) {
    if (dinf::is_binary_payload(type)) {
      safe_print("[PeerServer] Received [" + dinf::msg_type_name(type) +
                 "]: (" + std::to_string(payload.size()) + " bytes, binary)");
    } else {
      safe_print("[PeerServer] Received [" + dinf::msg_type_name(type) +
                 "]: " + payload);
    }

    if (type == dinf::MsgType::NODE_DATA) {
      std::string reply = "Node received (" + std::to_string(payload.size()) +
                          " bytes): " + payload;
      if (!dinf::send_message(peer_fd, dinf::MsgType::NODE_ACK, reply)) {
        break;
      }
    } else if (type == dinf::MsgType::INFER_TASK) {
      process_infer_task(payload);
    }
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

#ifdef __APPLE__
    int no_sigpipe = 1;
    setsockopt(peer_fd, SOL_SOCKET, SO_NOSIGPIPE, &no_sigpipe,
               sizeof(no_sigpipe));
#endif

    char ip_buf[INET_ADDRSTRLEN] = {};
    inet_ntop(AF_INET, &peer_addr.sin_addr, ip_buf, sizeof(ip_buf));
    std::thread(handle_peer_client, peer_fd, std::string(ip_buf)).detach();
  }
}

void orch_receiver_loop(int orch_fd) {
  dinf::MsgType type;
  std::string payload;

  while (g_running && dinf::recv_message(orch_fd, type, payload)) {
    if (dinf::is_binary_payload(type)) {
      safe_print("Orchestrator [" + dinf::msg_type_name(type) + "]: (" +
                 std::to_string(payload.size()) + " bytes, binary)");
    } else {
      safe_print("Orchestrator [" + dinf::msg_type_name(type) + "]: " +
                 payload);
    }

    if (type == dinf::MsgType::HEARTBEAT_PING) {
      send_to_orch(dinf::MsgType::HEARTBEAT_PONG, "pong");
    } else if (type == dinf::MsgType::JOIN_PEER) {
      // Payload is either "ORCH" (this node is last in the chain and returns
      // results over its orchestrator link) or "<ip> <port>" of the next node.
      std::istringstream iss(payload);
      std::string next_ip;
      int next_port = 0;
      if (payload == "ORCH") {
        {
          std::lock_guard<std::mutex> lock(peer_mutex);
          if (g_next_hop_fd != -1) {
            close(g_next_hop_fd);
            g_next_hop_fd = -1;
          }
          g_is_last_node = true;
        }
        safe_print("[Chain] Marked as final node (results go to orchestrator)");
        send_to_orch(dinf::MsgType::ACK, "marked as final node");
      } else if (iss >> next_ip >> next_port) {
        int new_fd = connect_tcp(next_ip, next_port);
        if (new_fd != -1) {
          {
            std::lock_guard<std::mutex> lock(peer_mutex);
            if (g_next_hop_fd != -1) {
              close(g_next_hop_fd);
            }
            g_next_hop_fd = new_fd;
            g_is_last_node = false;
          }
          safe_print("[Chain] Connected to next node at " + next_ip + ":" +
                     std::to_string(next_port));
          send_to_orch(dinf::MsgType::ACK,
                       "connected to peer " + next_ip + ":" +
                           std::to_string(next_port));
        } else {
          send_to_orch(dinf::MsgType::ERROR, "failed to connect to peer " +
                                                 next_ip + ":" +
                                                 std::to_string(next_port));
        }
      } else {
        send_to_orch(dinf::MsgType::ERROR,
                     "bad JOIN_PEER payload: expected 'ORCH' or '<ip> <port>'");
      }
    } else if (type == dinf::MsgType::ASSIGN_CHAIN ||
               type == dinf::MsgType::LOAD_WEIGHTS) {
      dinf::MsgType w_rtype;
      std::string w_reply;
      forward_to_worker(type, payload, w_rtype, w_reply);
      safe_print("[Worker] " + w_reply);
      send_to_orch(w_rtype, w_reply);
    } else if (type == dinf::MsgType::INFER_TASK) {
      process_infer_task(payload);
    }
  }

  g_running = false;
}

int main() {
  // 1. Run Python hardware detector & user limit prompt
  std::string hw_json = collect_hardware_json();
  if (hw_json.empty()) {
    std::cerr << "Failed to collect hardware info from hardware_info.py\n";
    return 1;
  }

  int listen_port = extract_listen_port(hw_json);

  // 2. Start persistent PyTorch compute worker (listen_port + 1000)
  if (!start_python_worker(listen_port + 1000)) {
    if (g_worker_pid > 0) {
      kill(g_worker_pid, SIGTERM);
      waitpid(g_worker_pid, nullptr, 0);
    }
    return 1;
  }

  // 3. Start TCP server for incoming peer node connections (non-detached)
  std::thread peer_server_thread(run_peer_server, listen_port);

  // 4. Connect to orchestrator
  const std::string orch_ip = "127.0.0.1";
  const int orch_port = 8080;
  int orch_fd = connect_tcp(orch_ip, orch_port);
  if (orch_fd == -1) {
    g_running = false;
    if (g_peer_server_fd != -1) {
      shutdown(g_peer_server_fd, SHUT_RDWR);
      close(g_peer_server_fd);
    }
    peer_server_thread.join();
    if (g_worker_fd != -1) {
      dinf::send_message(g_worker_fd, dinf::MsgType::DISCONNECT, "bye");
      close(g_worker_fd);
    }
    if (g_worker_pid > 0) {
      waitpid(g_worker_pid, nullptr, 0);
    }
    return 1;
  }

  safe_print("\nConnected to orchestrator at " + orch_ip + ":" +
             std::to_string(orch_port));
  g_orch_fd = orch_fd;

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
    if (g_worker_fd != -1) {
      dinf::send_message(g_worker_fd, dinf::MsgType::DISCONNECT, "bye");
      close(g_worker_fd);
    }
    if (g_worker_pid > 0) {
      waitpid(g_worker_pid, nullptr, 0);
    }
    return 1;
  }

  // 6. Start background receiver for Orchestrator commands
  std::thread orch_recv_thread(orch_receiver_loop, orch_fd);

  // 7. Local loop: only /peer <msg> (uses orchestrator-assigned peer) and quit
  safe_print("Node ready. Commands: '/peer <msg>' or 'quit':");
  std::string line;
  while (g_running && std::getline(std::cin, line)) {
    if (line == "quit") {
      break;
    }
    if (line.rfind("/peer ", 0) == 0) {
      std::string data = line.substr(6);
      std::lock_guard<std::mutex> lock(peer_mutex);
      if (g_next_hop_fd == -1) {
        safe_print("No peer assigned yet by orchestrator.");
        continue;
      }
      if (!dinf::send_message(g_next_hop_fd, dinf::MsgType::NODE_DATA, data)) {
        safe_print("Failed to send NODE_DATA to peer");
        close(g_next_hop_fd);
        g_next_hop_fd = -1;
        continue;
      }
      dinf::MsgType reply_type;
      std::string reply;
      if (!dinf::recv_message(g_next_hop_fd, reply_type, reply)) {
        safe_print("Peer disconnected");
        close(g_next_hop_fd);
        g_next_hop_fd = -1;
        continue;
      }
      safe_print("Peer [" + dinf::msg_type_name(reply_type) + "]: " + reply);
    }
  }

  g_running = false;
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

  {
    std::lock_guard<std::mutex> lock(peer_mutex);
    if (g_next_hop_fd != -1) {
      close(g_next_hop_fd);
      g_next_hop_fd = -1;
    }
  }

  if (orch_recv_thread.joinable()) {
    orch_recv_thread.join();
  }
  if (peer_server_thread.joinable()) {
    peer_server_thread.join();
  }

  {
    std::lock_guard<std::mutex> lock(worker_mutex);
    if (g_worker_fd != -1) {
      dinf::send_message(g_worker_fd, dinf::MsgType::DISCONNECT, "bye");
      close(g_worker_fd);
      g_worker_fd = -1;
    }
  }
  if (g_worker_pid > 0) {
    waitpid(g_worker_pid, nullptr, 0);
  }

  return 0;
}
