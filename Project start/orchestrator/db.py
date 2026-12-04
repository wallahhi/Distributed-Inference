import sqlite3
import time
from pathlib import Path
from typing import Any, Optional

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "cluster.db"


def get_connection(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys enabled and dict-like rows."""
    conn = sqlite3.connect(str(db_path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 15000;")
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: str | Path = DEFAULT_DB_PATH) -> None:
    """Create the users, nodes, and timestamps tables if they do not exist."""
    with get_connection(db_path) as conn:
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_name TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                credits REAL NOT NULL DEFAULT 0.0,
                created_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS nodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                node_name TEXT NOT NULL,
                hostname TEXT NOT NULL,
                os TEXT NOT NULL,
                arch TEXT NOT NULL,
                cpu_model TEXT NOT NULL,
                total_cores INTEGER NOT NULL,
                allocated_cores INTEGER NOT NULL,
                total_ram_mb INTEGER NOT NULL,
                allocated_ram_mb INTEGER NOT NULL,
                gpu_name TEXT NOT NULL,
                gpu_backend TEXT NOT NULL,
                cuda_available INTEGER NOT NULL DEFAULT 0,
                total_vram_mb INTEGER NOT NULL DEFAULT 0,
                allocated_vram_mb INTEGER NOT NULL DEFAULT 0,
                ip_address TEXT NOT NULL,
                listen_port INTEGER NOT NULL,
                bandwidth_mbps REAL NOT NULL DEFAULT 0.0,
                latency_ms REAL NOT NULL DEFAULT 0.0,
                status TEXT NOT NULL DEFAULT 'offline',
                connect_count INTEGER NOT NULL DEFAULT 0,
                first_seen_at REAL NOT NULL,
                last_seen_at REAL NOT NULL,
                UNIQUE(user_id, node_name),
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS timestamps (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                node_id INTEGER NOT NULL,
                start_time REAL NOT NULL,
                end_time REAL,
                total_time_seconds REAL,
                FOREIGN KEY (node_id) REFERENCES nodes(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS message_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                node_id INTEGER,
                direction TEXT NOT NULL,
                msg_type_id INTEGER NOT NULL,
                msg_type_name TEXT NOT NULL,
                payload_size INTEGER NOT NULL,
                payload_preview TEXT NOT NULL,
                created_at REAL NOT NULL,
                FOREIGN KEY (node_id) REFERENCES nodes(id) ON DELETE SET NULL
            );

            CREATE INDEX IF NOT EXISTS idx_nodes_status ON nodes(status);
            CREATE INDEX IF NOT EXISTS idx_timestamps_node_id ON timestamps(node_id);
            CREATE INDEX IF NOT EXISTS idx_message_logs_node_id ON message_logs(node_id);
            """
        )


def create_user(
    conn: sqlite3.Connection, user_name: str, password_hash: str
) -> int:
    """Create a user or return existing user's id (race-safe)."""
    conn.execute(
        "INSERT OR IGNORE INTO users (user_name, password_hash, credits, created_at) VALUES (?, ?, 0.0, ?)",
        (user_name, password_hash, time.time()),
    )
    conn.commit()
    row = conn.execute(
        "SELECT id FROM users WHERE user_name = ?", (user_name,)
    ).fetchone()
    return int(row["id"])


def upsert_node(
    conn: sqlite3.Connection,
    user_id: int,
    profile: dict[str, Any],
    ip_address: str,
) -> int:
    """Insert or update a node's hardware profile and mark it online."""
    now = time.time()
    node_name = profile["node_name"]

    existing = conn.execute(
        "SELECT id FROM nodes WHERE user_id = ? AND node_name = ?",
        (user_id, node_name),
    ).fetchone()

    if existing:
        node_id = int(existing["id"])
        conn.execute(
            """
            UPDATE nodes SET
                hostname = ?, os = ?, arch = ?, cpu_model = ?,
                total_cores = ?, allocated_cores = ?,
                total_ram_mb = ?, allocated_ram_mb = ?,
                gpu_name = ?, gpu_backend = ?, cuda_available = ?,
                total_vram_mb = ?, allocated_vram_mb = ?,
                ip_address = ?, listen_port = ?,
                status = 'online',
                connect_count = connect_count + 1,
                last_seen_at = ?
            WHERE id = ?
            """,
            (
                profile["hostname"],
                profile["os"],
                profile["arch"],
                profile["cpu_model"],
                profile["total_cores"],
                profile["allocated_cores"],
                profile["total_ram_mb"],
                profile["allocated_ram_mb"],
                profile["gpu_name"],
                profile["gpu_backend"],
                1 if profile.get("cuda_available") else 0,
                profile.get("total_vram_mb", 0),
                profile.get("allocated_vram_mb", 0),
                ip_address,
                profile["listen_port"],
                now,
                node_id,
            ),
        )
    else:
        cur = conn.execute(
            """
            INSERT INTO nodes (
                user_id, node_name, hostname, os, arch, cpu_model,
                total_cores, allocated_cores, total_ram_mb, allocated_ram_mb,
                gpu_name, gpu_backend, cuda_available,
                total_vram_mb, allocated_vram_mb,
                ip_address, listen_port, status, connect_count,
                first_seen_at, last_seen_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'online', 1, ?, ?)
            """,
            (
                user_id,
                node_name,
                profile["hostname"],
                profile["os"],
                profile["arch"],
                profile["cpu_model"],
                profile["total_cores"],
                profile["allocated_cores"],
                profile["total_ram_mb"],
                profile["allocated_ram_mb"],
                profile["gpu_name"],
                profile["gpu_backend"],
                1 if profile.get("cuda_available") else 0,
                profile.get("total_vram_mb", 0),
                profile.get("allocated_vram_mb", 0),
                ip_address,
                profile["listen_port"],
                now,
                now,
            ),
        )
        node_id = int(cur.lastrowid)

    conn.commit()
    return node_id


def start_session(conn: sqlite3.Connection, node_id: int) -> int:
    """Start a new connection timestamp row for a node."""
    now = time.time()
    # Close any stale unclosed session (e.g. from a prior crash)
    conn.execute(
        """
        UPDATE timestamps
        SET end_time = ?, total_time_seconds = MAX(0.0, ? - start_time)
        WHERE node_id = ? AND end_time IS NULL
        """,
        (now, now, node_id),
    )
    cur = conn.execute(
        "INSERT INTO timestamps (node_id, start_time) VALUES (?, ?)",
        (node_id, now),
    )
    conn.commit()
    return int(cur.lastrowid)


def end_session(
    conn: sqlite3.Connection, node_id: int, session_id: Optional[int] = None
) -> None:
    """Close the active session timestamp and mark the node offline."""
    now = time.time()
    if session_id is not None:
        conn.execute(
            """
            UPDATE timestamps
            SET end_time = ?, total_time_seconds = MAX(0.0, ? - start_time)
            WHERE id = ? AND end_time IS NULL
            """,
            (now, now, session_id),
        )
    else:
        conn.execute(
            """
            UPDATE timestamps
            SET end_time = ?, total_time_seconds = MAX(0.0, ? - start_time)
            WHERE node_id = ? AND end_time IS NULL
            """,
            (now, now, node_id),
        )

    conn.execute(
        "UPDATE nodes SET status = 'offline', last_seen_at = ? WHERE id = ?",
        (now, node_id),
    )
    conn.commit()


def get_online_nodes(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Return all currently online nodes ordered by available VRAM/RAM."""
    rows = conn.execute(
        """
        SELECT * FROM nodes
        WHERE status = 'online'
        ORDER BY allocated_vram_mb DESC, allocated_ram_mb DESC
        """
    ).fetchall()
    return [dict(r) for r in rows]


def get_node_uptime_stats(conn: sqlite3.Connection, node_id: int) -> dict[str, Any]:
    """Compute total contributed seconds and average uptime percentage for a node."""
    node = conn.execute(
        "SELECT first_seen_at, connect_count FROM nodes WHERE id = ?", (node_id,)
    ).fetchone()
    if not node:
        return {"total_time_seconds": 0.0, "connect_count": 0, "avg_uptime_pct": 0.0}

    now = time.time()
    rows = conn.execute(
        "SELECT start_time, end_time, total_time_seconds FROM timestamps WHERE node_id = ?",
        (node_id,),
    ).fetchall()

    total_seconds = 0.0
    for r in rows:
        if r["total_time_seconds"] is not None:
            total_seconds += float(r["total_time_seconds"])
        else:
            total_seconds += max(0.0, now - float(r["start_time"]))

    lifetime = max(1.0, now - float(node["first_seen_at"]))
    avg_uptime_pct = min(100.0, (total_seconds / lifetime) * 100.0)
    return {
        "total_time_seconds": round(total_seconds, 2),
        "connect_count": int(node["connect_count"]),
        "avg_uptime_pct": round(avg_uptime_pct, 2),
    }


def log_message(
    conn: sqlite3.Connection,
    node_id: Optional[int],
    direction: str,
    msg_type_id: int,
    msg_type_name: str,
    payload: str,
) -> None:
    """Record a message exchanged between orchestrator and node."""
    preview = payload[:500]
    conn.execute(
        """
        INSERT INTO message_logs (
            node_id, direction, msg_type_id, msg_type_name,
            payload_size, payload_preview, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            node_id,
            direction,
            msg_type_id,
            msg_type_name,
            len(payload),
            preview,
            time.time(),
        ),
    )
    conn.commit()


if __name__ == "__main__":
    test_db = "/tmp/test_cluster.db"
    init_db(test_db)
    with get_connection(test_db) as conn:
        uid = create_user(conn, "vishesh", "hashed_secret_placeholder")
        sample_hw = {
            "node_name": "macbook-m4",
            "hostname": "Visheshs-MacBook-Air.local",
            "os": "macOS",
            "arch": "arm64",
            "cpu_model": "Apple M4",
            "total_cores": 10,
            "allocated_cores": 5,
            "total_ram_mb": 16384,
            "allocated_ram_mb": 8192,
            "gpu_name": "Apple Silicon GPU (Metal)",
            "gpu_backend": "metal",
            "cuda_available": False,
            "total_vram_mb": 16384,
            "allocated_vram_mb": 8192,
            "listen_port": 8081,
        }
        nid = upsert_node(conn, uid, sample_hw, "127.0.0.1")
        sid = start_session(conn, nid)
        print("Online nodes:", get_online_nodes(conn))
        time.sleep(0.1)
        end_session(conn, nid, sid)
        print("Uptime stats:", get_node_uptime_stats(conn, nid))
    Path(test_db).unlink(missing_ok=True)

