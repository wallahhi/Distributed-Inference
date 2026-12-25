# Distributed LLM Inference

Run one language model across a chain of computers. Each computer (a **node**) holds a few of the model's layers. To produce a token, activations pass from node to node, and if a node fails mid-sentence, a spare takes over without losing the conversation.

I built this from scratch in C++ and Python to learn backend and distributed systems design. It currently runs GPT-2 small (124M).

- **Custom binary protocol** over TCP, with direct node-to-node transfer of activations
- **Chains you build yourself** from the orchestrator terminal: `chain 2 1 3`
- **KV cache on the nodes**, checked for consistency before every step
- **Fault tolerance**: heartbeats, per-hop acknowledgements, replay logs, and automatic recovery onto spare nodes

## How it works

```mermaid
flowchart LR
    D["Python driver<br/>embeddings, output head, recovery"] <--> O["Orchestrator (C++)<br/>routing, heartbeats, your chain"]
    O -->|first input| N1["Node 2<br/>layers 0-3"]
    N1 -->|activations| N2["Node 1<br/>layers 4-7"]
    N2 -->|activations| N3["Node 3<br/>layers 8-11"]
    N3 -->|last output| O
    S["Node 4 (spare)"] -.-> O
```

Each node is a C++ process for networking plus a Python process that runs PyTorch.

1. You start the orchestrator and some nodes, then type the chain you want.
2. The driver splits the layers evenly over that chain, sends each node its weights and connects the nodes in order.
3. For each token, the driver sends the embedded input to the first node. Each node runs its layers and passes the result on. The last node's output returns to the driver, which picks the next token.

## Requirements

- macOS or Linux, a C++17 compiler
- SQLite headers (included on macOS with Xcode Command Line Tools; `sudo apt install libsqlite3-dev` on Debian/Ubuntu)
- Python 3.10 or newer

## Quick start: three nodes and a spare on one computer

**1. Install, build and get the weights**

```bash
git clone https://github.com/wallahhi/Distributed-Inference.git
cd "Distributed-Inference/Project start"

python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

g++ -std=c++17 -O2 -pthread network/orchestrator.cpp -o network/orchestrator -lsqlite3
g++ -std=c++17 -O2 -pthread network/node.cpp -o network/node
python orchestrator/extract_weights.py --from-hf    # about 500 MB
```

**2. Start the orchestrator.** Use a new terminal for each program, activate the virtualenv in it, and run it from the `network` folder:

```bash
cd network
./orchestrator
```

**3. Start the nodes**, one terminal each:

```bash
./node --name node1 --port 8081
./node --name node2 --port 8082
./node --name node3 --port 8083
./node --name node4 --port 8084
```

Without `--name` and `--port`, a node asks for its name, port and resource limits. Each node also uses its port + 1000 on localhost for its PyTorch process.

**4. Build the chain** in the orchestrator terminal:

```
nodes
chain 1 2 3
```

Use the IDs that `nodes` prints. Connected nodes outside the chain are spares.

**5. Generate text** from `Project start`:

```bash
python orchestrator/worker.py --prompt "The meaning of life is" --tokens 20
```

To see recovery, use `--tokens 200` and press Ctrl+C in a chain node's terminal while text is being generated.

### On several computers

Start each node with the orchestrator's LAN address: `./node 192.168.1.10 --name laptop --port 8081`. Use that address even for a node on the orchestrator's own computer. If it connects through 127.0.0.1, the other nodes are told to reach it at 127.0.0.1 and will fail. Allow port 8080 on the orchestrator and each node's port through the firewall.

> **Only use a network you trust.** There is no authentication or encryption yet.

## Building chains

These commands go in the orchestrator terminal:

| Command | What it does |
| --- | --- |
| `nodes` | List connected nodes and whether each is a stage or a spare |
| `chain 2 1 3` | Set the chain, in this order |
| `connect 3 4` | Add one link at the end or start of the chain |
| `chain` | Show the chain |
| `chain clear` | Empty the chain |
| `ping 2` | Ping a node |
| `quit` | Shut down |

- The chain is read when a run starts. Changing it during a run affects only the next run.
- A run refuses to start if no chain is set or if a node in it is down.
- If a node is replaced during a run, your saved chain stays as you typed it. The driver prints the `chain` command that keeps the repaired one.
- Chains are chosen by hand; there is no automatic placement yet. Hardware details are recorded but not used.

## Fault tolerance

| Problem | How it is noticed | What happens |
| --- | --- | --- |
| Node crashes or freezes | Connection closes, or 3 heartbeats (500 ms apart) are missed | Replaced with a spare |
| Node hangs while computing | Busy, but no layer finished for 3 s | Replaced with a spare |
| PyTorch process dies | Reported in the node's heartbeat | Replaced with a spare |
| Link between two nodes breaks | Connection closes, or no acknowledgement after a resend | Reconnected first; the node is replaced if it happens again |
| Replaced node comes back | Its messages carry an old chain generation | Messages rejected |

Each node keeps a log of its outputs. When a node is replaced, the node before it replays that log so the spare can rebuild its KV cache, then generation continues. If the log is lost too (two neighbours fail together), the driver runs the whole conversation through the chain again. Without a spare, the run stops with an error.

Resending a step is always safe: a node whose cache is ahead cuts it back, and a node whose cache is behind refuses to compute instead of giving wrong output.

## Tests

```bash
python tests/test_end_to_end.py    # from "Project start", after building
```

This starts a real orchestrator and four nodes on localhost with random weights. It checks the chain commands, compares the tokens with the same model run in one process, then kills a node mid-run and checks that the tokens still match. Stop any running cluster first.

## Protocol

Every message is `[type: 1 byte][length: 4 bytes, big-endian][payload]`, up to 64 MB. Activations have this payload:

```
[conv_id u64][start_pos u32][generation u32][ndim u8][shape u32 x ndim][float32 data]
```

`start_pos` is how many tokens the KV cache must already hold, and `generation` is the version of the chain. The message types are listed in [`protocol.hpp`](Project%20start/network/protocol.hpp).

## Code layout

```
Project start/
├── network/
│   ├── orchestrator.cpp     node connections, heartbeats, chain commands
│   ├── node.cpp             peer links, acknowledgements, replay log
│   └── protocol.hpp         message types and framing
├── node/
│   ├── worker.py            PyTorch process: weights and KV cache
│   ├── operations.py        layer operations
│   └── hardware_info.py     hardware detection and node settings
├── orchestrator/
│   ├── worker.py            driver: setup, generation, recovery
│   ├── controller.py        client for the orchestrator's control port
│   ├── instructions.py      layer instructions and layer split
│   ├── extract_weights.py   GPT-2 weights to a .pt file
│   └── db.py, db_bridge.py  SQLite node registry and message log
└── tests/
    └── test_end_to_end.py
```

## Settings

| Setting | Default | Meaning |
| --- | --- | --- |
| `--layers` | 12 | Layers to run; fewer than 12 gives nonsense text |
| `--tokens` | 20 | Tokens to generate |
| `--hang-ms` | 3000 | How long a busy node may go without finishing a layer |
| `DINF_PYTHON` | active virtualenv | Python used by the C++ programs |
| `DINF_HB_MS` | 500 | Heartbeat interval in ms (orchestrator) |
| `DINF_ACK_TIMEOUT_MS` | 1000 | Wait in ms for an acknowledgement before resending (node) |

## Limitations

- One conversation at a time, with no batching
- If the orchestrator stops, the run is lost
- GPT-2 only, with greedy decoding and a 1,024-token context
- Tested with all nodes on one computer, not yet across a real network
