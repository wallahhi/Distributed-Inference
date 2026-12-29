# Distributed LLM Inference

Run one language model across a chain of computers. Each computer (a **node**) holds a few of the model's layers. To produce a token, activations pass from node to node, and if a node fails mid-sentence, a spare takes over without losing the conversation.

I built this from scratch in C++ and Python to learn backend and distributed systems design. It runs GPT-2 by default, and dense models of the Llama, Mistral, Qwen2 and Qwen3 families from Hugging Face.

- **Custom binary protocol** over TCP, with direct node-to-node transfer of activations
- **Automatic chaining**: `chain auto` measures every node and link, then picks the fastest chain. You can also set one by hand.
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

1. You start the orchestrator and some nodes, then type `chain auto` or the chain you want.
2. The driver splits the layers over that chain, sends each node its weights and connects the nodes in order.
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

Without `--name` and `--port`, a node asks for its name, port and resource limits. With them, it offers half of the computer's RAM; use `--ram 2000` to offer 2,000 MB instead. Each node also uses its port + 1000 on localhost for its PyTorch process.

**4. Build the chain** in the orchestrator terminal:

```
nodes
chain auto 3
```

`3` means "use at least three nodes". Plain `chain auto` picks whatever is fastest, which for a model as small as GPT-2 is often a single node. Connected nodes outside the chain are spares.

**5. Generate text** from `Project start`:

```bash
python orchestrator/worker.py --prompt "The meaning of life is" --tokens 20
```

To see recovery, use `--tokens 200` and press Ctrl+C in a chain node's terminal while text is being generated.

### Another model

Choose a model on the orchestrator's computer, then build a new chain for it:

```bash
python orchestrator/use_model.py Qwen/Qwen3-0.6B    # download once; also takes a local folder
```

Then type `chain auto` and run `orchestrator/worker.py` as before. `use_model.py gpt2` goes back to GPT-2.

The program reads the model's `config.json`, finds its family and with it the breakpoints, and compares every weight name and shape with what it expects. Only then does it download the weights. A model it can't run correctly is refused with the reason.

| Family (`model_type`) | Examples |
| --- | --- |
| `gpt2` | GPT-2 |
| `llama` | Llama 2, Llama 3.x text models |
| `mistral` | Mistral 7B |
| `qwen2`, `qwen3` | Qwen2.5, Qwen3 (dense models) |

Not supported yet: mixture-of-experts models, Qwen3.5 (its Gated DeltaNet layers can't be cut back after a failure), and quantized weights. Conversations are limited to 2,048 tokens unless you pass `--context`, because a longer KV cache needs more memory.

To add a family, describe its two blocks in `orchestrator/models.py` and add it to `tests/test_models.py`, which compares it with Hugging Face's own code.

### On several computers

1. Put the computers on the same network, and the **same version** of this repository on each. A computer that only runs a node needs the compiled `node` program and the Python packages, but not the weights. On Windows, use WSL2 in mirrored networking mode so that other computers can reach the node.
2. On the main computer, start `./orchestrator` and find its address: `ipconfig getifaddr en0` on a Mac, `hostname -I` on Linux.
3. On each other computer, start a node with that address and a name of its own:

   ```bash
   ./node 192.168.1.10 --name laptop --port 8081
   ```

4. Start a node on the main computer too: `./node --name main --port 8081`.
5. Type `nodes` in the orchestrator terminal. Every address should be a real one such as `192.168.1.x`, not `127.0.0.1`. Then type `chain auto 2`.

If it doesn't work:

- **A node can't connect, or `chain auto` prints `no link`:** a firewall is blocking it. Allow port 8080 on the main computer and each node's own port. On a Mac, click Allow when asked about incoming connections. Guest Wi-Fi often stops devices from reaching each other.
- **`older version` or `newer version`:** run `git pull` and recompile on both computers.
- **A node keeps dropping out:** the computer may be going to sleep. On a Mac, start the node with `caffeinate -i ./node ...`.

> **Only use a network you trust.** There is no authentication or encryption yet.

## Building chains

These commands go in the orchestrator terminal:

| Command | What it does |
| --- | --- |
| `nodes` | List connected nodes and whether each is a stage or a spare |
| `chain auto` | Measure the nodes and set the fastest chain |
| `chain auto 3` | The same, with at least three nodes |
| `chain 2 1 3` | Set the chain in this order, with an even layer split |
| `chain 2:6 1:4 3:2` | Set the order and each node's layers |
| `chain 2:5.5 1:6.5` | Cut a layer in two: `.5` is an attention without its FFN |
| `connect 3 4` | Add one link at the end or start of the chain (back to an even split) |
| `chain` | Show the chain |
| `chain clear` | Empty the chain |
| `ping 2` | Ping a node |
| `quit` | Shut down |

- The chain is read when a run starts. Changing it during a run affects only the next run.
- A run refuses to start if no chain is set or if a node in it is down.
- If a node is replaced during a run, your saved chain stays as you typed it. The driver prints the `chain` command that keeps the repaired one.

### Splitting a layer

A layer can be cut in one place, between its attention and its FFN:

```
x -> [ norm, attention, + x ] -> h -> [ norm, FFN, + h ] -> next layer
```

Only the hidden state crosses these breakpoints, so each half is a **block** that can run on its own node. An attention block keeps its KV cache; an FFN block keeps no state. In `chain 2:5.5 1:6.5`, node 2 runs layers 0-4 and the attention of layer 5, and node 1 runs the FFN of layer 5 and layers 6-11.

Layers stay whole unless you cut them yourself, or `chain auto` finds that whole layers don't fit in the nodes' memory.

### How `chain auto` decides

1. **Speed:** each node times blocks of the current model. This gives the time per attention and per FFN, plus a fixed cost for using the node at all.
2. **Memory:** the RAM (or CUDA GPU memory) the node offers, minus 512 MB, sets how many layers fit. A GPT-2 layer needs about 33 MB: 15 MB for the attention with its KV cache, and 18 MB for the FFN. `use_model.py` prints these sizes for the current model.
3. **Links:** every pair of nodes measures latency (20 small round trips) and bandwidth (up to 8 MB), one pair at a time.
4. **Split:** for every group of nodes, layers are shared out by speed, within each node's memory.
5. **Target:** groups whose slowest node can't manage 20 tokens per second are dropped. If none can, the best one is used with a warning.
6. **Order:** dynamic programming finds the cheapest order through each group, including the links to and from the orchestrator.
7. The group with the lowest predicted time for a 128-token prompt and 64 new tokens wins.

If no chain of whole layers is possible, it searches again with cuts between attention and FFN allowed, and uses as few cuts as it can.

This is exact for up to 12 nodes, or 8 when layers have to be cut. Beyond that, only the 12 fastest nodes, or the 8 with the most memory, are considered. After a run, the driver prints the real time per token next to the prediction.

Run `chain auto` again when nodes join or conditions change. Measure while the computers are otherwise idle. If several nodes share one computer, they compete for its CPU, so real runs are somewhat slower than predicted. To change the target, run `python orchestrator/measure.py --target 50` while the orchestrator is running.

## Fault tolerance

| Problem | How it is noticed | What happens |
| --- | --- | --- |
| Node crashes or freezes | Connection closes, or 3 heartbeats (500 ms apart) are missed | Replaced with a spare |
| Node hangs while computing | Busy, but no layer finished for 3 s | Replaced with a spare |
| PyTorch process dies | Reported in the node's heartbeat | Replaced with a spare |
| Link between two nodes breaks | Connection closes, or no acknowledgement after a resend | Reconnected first; the node is replaced if it happens again |
| Replaced node comes back | Its messages carry an old chain generation | Messages rejected |

Each node with an attention block keeps a log of its outputs. When such a node is replaced, the nearest earlier one replays its log so the spare can rebuild its KV cache, then generation continues. A node with only FFN blocks has no cache: its spare needs just the weights, and replays for later nodes pass through it. The spare is the one that `chain auto` measured as fastest for that position and that has enough memory; without measurements it is the lowest ID. If the log is lost too (both of those nodes fail together), the driver runs the whole conversation through the chain again. Without a spare, the run stops with an error.

Resending a step is always safe: a node whose cache is ahead cuts it back, and a node whose cache is behind refuses to compute instead of giving wrong output.

## Tests

```bash
# from "Project start", after building
python tests/test_planner.py       # the chain algorithm, compared with brute force
python tests/test_blocks.py        # cutting layers, recovery around the cuts, version checks
python tests/test_models.py        # every model family against Hugging Face, Qwen3 on a cluster
python tests/test_end_to_end.py    # manual chains, correct tokens, recovery
python tests/test_chain_auto.py    # chain auto on unequal nodes and links
```

`test_end_to_end.py` starts a real orchestrator and four nodes on localhost with random weights. It checks the chain commands, compares the tokens with the same model run in one process, then kills a node mid-run and checks that the tokens still match. Stop any running cluster first.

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
│   ├── operations.py        runs the blocks
│   └── hardware_info.py     hardware detection and node settings
├── orchestrator/
│   ├── worker.py            driver: setup, generation, recovery
│   ├── measure.py           `chain auto`: measures nodes and links
│   ├── planner.py           the chain algorithm
│   ├── controller.py        client for the orchestrator's control port
│   ├── models.py            model families: breakpoints and operations
│   ├── use_model.py         chooses, checks and downloads a model
│   ├── instructions.py      what each node is told to run
│   ├── extract_weights.py   GPT-2 weights to a .pt file
│   └── db.py, db_bridge.py  SQLite node registry and message log
└── tests/
    ├── test_planner.py
    ├── test_blocks.py
    ├── test_models.py
    ├── test_end_to_end.py
    └── test_chain_auto.py
```

## Settings

| Setting | Default | Meaning |
| --- | --- | --- |
| `--layers` | all | Layers to run; fewer gives nonsense text |
| `--tokens` | 20 | Tokens to generate |
| `--hang-ms` | 3000 | How long a busy node may go without finishing a layer |
| `DINF_PYTHON` | active virtualenv | Python used by the C++ programs |
| `DINF_HB_MS` | 500 | Heartbeat interval in ms (orchestrator) |
| `DINF_ACK_TIMEOUT_MS` | 1000 | Wait in ms for an acknowledgement before resending (node) |

## Limitations

- One conversation at a time, with no batching
- `chain auto` plans once; it doesn't rebalance during a run
- If the orchestrator stops, the run is lost
- Weights are computed in float32, which takes twice the memory of the usual 16-bit files
- Greedy decoding only, and no chat template: the model continues your text
- Tried on two real MacBooks over Wi-Fi (34.6 ms per token, even split); recovery and `chain auto` have so far been tested only on one computer and across simulated ones
