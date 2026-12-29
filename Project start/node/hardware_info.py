import argparse
import json
import os
import platform
import socket
import struct
import subprocess


def run_cmd(cmd: list[str]) -> str:
    """Run a command and return stripped stdout, or empty string on failure."""
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True)
        return out.strip()
    except Exception:
        return ""


def detect_cpu_model(system: str) -> str:
    if system == "Darwin":
        model = run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"])
        if model:
            return model
    elif system == "Linux":
        try:
            with open("/proc/cpuinfo", "r") as f:
                for line in f:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or "Unknown CPU"


def detect_total_ram_mb(system: str) -> int:
    if system == "Darwin":
        mem_bytes = run_cmd(["sysctl", "-n", "hw.memsize"])
        if mem_bytes.isdigit():
            return int(mem_bytes) // (1024 * 1024)
    elif system == "Linux":
        try:
            with open("/proc/meminfo", "r") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return kb // 1024
        except OSError:
            pass
    return 0


def detect_gpu(system: str, arch: str, total_ram_mb: int) -> dict:
    # 1. Check NVIDIA CUDA GPU via nvidia-smi
    smi = run_cmd([
        "nvidia-smi",
        "--query-gpu=name,memory.total",
        "--format=csv,noheader,nounits",
    ])
    if smi and "," in smi:
        name, vram = smi.splitlines()[0].split(",", 1)
        return {
            "gpu_name": name.strip(),
            "gpu_backend": "cuda",
            "cuda_available": True,
            "total_vram_mb": int(float(vram.strip())),
        }

    # 2. Apple Silicon unified memory (Metal)
    if system == "Darwin" and arch == "arm64":
        return {
            "gpu_name": "Apple Silicon GPU (Metal)",
            "gpu_backend": "metal",
            "cuda_available": False,
            "total_vram_mb": total_ram_mb,
        }

    return {
        "gpu_name": "None",
        "gpu_backend": "cpu",
        "cuda_available": False,
        "total_vram_mb": 0,
    }


def detect_hardware() -> dict:
    system = platform.system()
    arch = platform.machine()
    hostname = socket.gethostname()
    total_cores = os.cpu_count() or 1
    total_ram_mb = detect_total_ram_mb(system)
    gpu = detect_gpu(system, arch, total_ram_mb)

    return {
        "hostname": hostname,
        "os": "macOS" if system == "Darwin" else system,
        "arch": arch,
        "cpu_model": detect_cpu_model(system),
        "total_cores": total_cores,
        "total_ram_mb": total_ram_mb,
        **gpu,
    }


def prompt_int(label: str, default: int, min_val: int, max_val: int) -> int:
    while True:
        raw = input(f"{label} [{min_val}-{max_val}, default={default}]: ").strip()
        if not raw:
            return default
        try:
            val = int(raw)
            if min_val <= val <= max_val:
                return val
        except ValueError:
            pass
        print(f"  Invalid value. Enter a number between {min_val} and {max_val}.")


def default_limits(hw: dict, node_name: str, listen_port: int, ram_mb: int | None = None) -> dict:
    """Same defaults as the prompts (half of the machine), without asking."""
    return {
        **hw,
        "node_name": node_name,
        "listen_port": listen_port,
        "allocated_cores": max(1, hw["total_cores"] // 2),
        "allocated_ram_mb": ram_mb or max(256, hw["total_ram_mb"] // 2),
        "allocated_vram_mb": hw["total_vram_mb"] // 2,
    }


def prompt_user_limits(
    hw: dict, node_name: str | None = None, listen_port: int | None = None, ram_mb: int | None = None
) -> dict:
    print("\n=== Detected Hardware ===")
    print(f"  OS / Arch : {hw['os']} ({hw['arch']})")
    print(f"  Hostname  : {hw['hostname']}")
    print(f"  CPU       : {hw['cpu_model']} ({hw['total_cores']} cores)")
    print(f"  Total RAM : {hw['total_ram_mb']} MB")
    cuda_str = "yes" if hw["cuda_available"] else "no"
    print(f"  GPU       : {hw['gpu_name']} [backend={hw['gpu_backend']}, CUDA={cuda_str}]")
    print(f"  Total VRAM: {hw['total_vram_mb']} MB")
    print("=========================\n")

    print("Configure compute limits for this node (press Enter for defaults):")
    if node_name is None:
        node_name = input(f"Node name [default={hw['hostname']}]: ").strip() or hw["hostname"]
    if listen_port is None:
        listen_port = prompt_int("Listen port for inference traffic", 8081, 1024, 64535)
    allocated_cores = prompt_int(
        "CPU cores to allocate", max(1, hw["total_cores"] // 2), 1, hw["total_cores"]
    )
    max_ram = max(128, hw["total_ram_mb"])
    allocated_ram_mb = ram_mb or prompt_int(
        "RAM to allocate (MB)", max(256, hw["total_ram_mb"] // 2), 128, max_ram
    )

    if hw["total_vram_mb"] > 0:
        allocated_vram_mb = prompt_int(
            "VRAM to allocate (MB)", hw["total_vram_mb"] // 2, 0, hw["total_vram_mb"]
        )
    else:
        allocated_vram_mb = 0

    return {
        **hw,
        "node_name": node_name,
        "listen_port": listen_port,
        "allocated_cores": allocated_cores,
        "allocated_ram_mb": allocated_ram_mb,
        "allocated_vram_mb": allocated_vram_mb,
    }


def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("Socket closed while reading")
        buf.extend(chunk)
    return bytes(buf)


def send_message(sock: socket.socket, payload: bytes) -> None:
    # 4-byte big-endian length prefix + payload (matches C++ protocol.hpp)
    header = struct.pack("!I", len(payload))
    sock.sendall(header + payload)


def recv_message(sock: socket.socket) -> bytes:
    (length,) = struct.unpack("!I", recv_exact(sock, 4))
    return recv_exact(sock, length) if length > 0 else b""


def send_to_orchestrator(profile: dict, host: str = "127.0.0.1", port: int = 8080) -> None:
    payload = json.dumps(profile).encode("utf-8")
    with socket.create_connection((host, port), timeout=10) as sock:
        print(f"\nConnected to orchestrator at {host}:{port}")
        send_message(sock, payload)
        reply = recv_message(sock).decode("utf-8")
        print(f"Orchestrator replied: {reply}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Detect node hardware and compute limits.")
    parser.add_argument(
        "--out",
        help="Write hardware profile JSON to this file instead of sending over TCP.",
    )
    parser.add_argument("--name", help="Node name (asked for if omitted)")
    parser.add_argument("--port", type=int, help="Listen port (asked for if omitted)")
    parser.add_argument("--ram", type=int, help="RAM to allocate in MB (default: half)")
    args = parser.parse_args()

    hw = detect_hardware()
    if args.name is not None and args.port is not None:
        profile = default_limits(hw, args.name, args.port, args.ram)
    else:
        profile = prompt_user_limits(hw, args.name, args.port, args.ram)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(profile, f)
    else:
        send_to_orchestrator(profile)

