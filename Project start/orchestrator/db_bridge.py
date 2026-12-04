import argparse
import json
import time
from typing import Optional

from db import (
    create_user,
    end_session,
    get_connection,
    init_db,
    log_message,
    start_session,
    upsert_node,
)


def cmd_init() -> None:
    init_db()
    # The orchestrator is (re)starting, so no node can be connected yet.
    # Clear 'online' flags and open sessions left behind by a crash.
    now = time.time()
    with get_connection() as conn:
        conn.execute(
            """
            UPDATE timestamps
            SET end_time = ?, total_time_seconds = MAX(0.0, ? - start_time)
            WHERE end_time IS NULL
            """,
            (now, now),
        )
        conn.execute("UPDATE nodes SET status = 'offline' WHERE status = 'online'")
        conn.commit()


def cmd_register(ip_address: str, json_path: str) -> None:
    with open(json_path, "r", encoding="utf-8") as f:
        profile = json.load(f)

    user_name = profile.get("user_name", "default_user")
    password_hash = profile.get("password_hash", "placeholder_hash")

    with get_connection() as conn:
        user_id = create_user(conn, user_name, password_hash)
        node_id = upsert_node(conn, user_id, profile, ip_address)
        session_id = start_session(conn, node_id)

    print(f"{node_id} {session_id}")


def cmd_disconnect(node_id: int, session_id: int) -> None:
    with get_connection() as conn:
        end_session(conn, node_id, session_id)


def cmd_log(
    node_id: Optional[int],
    direction: str,
    msg_type_id: int,
    msg_type_name: str,
    payload_path: str,
) -> None:
    with open(payload_path, "r", encoding="utf-8", errors="replace") as f:
        payload = f.read()

    nid = None if node_id is None or node_id < 0 else node_id
    with get_connection() as conn:
        log_message(conn, nid, direction, msg_type_id, msg_type_name, payload)


def main() -> None:
    parser = argparse.ArgumentParser(description="Bridge between C++ orchestrator and SQLite DB.")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init", help="Initialize the SQLite database schema.")

    reg = sub.add_parser("register", help="Register/update node and start session.")
    reg.add_argument("ip", help="Node IP address")
    reg.add_argument("json_path", help="Path to hardware profile JSON file")

    disc = sub.add_parser("disconnect", help="End node session and mark offline.")
    disc.add_argument("node_id", type=int)
    disc.add_argument("session_id", type=int)

    log_p = sub.add_parser("log", help="Log a message in message_logs.")
    log_p.add_argument("node_id", type=int)
    log_p.add_argument("direction", choices=["node_to_orch", "orch_to_node"])
    log_p.add_argument("msg_type_id", type=int)
    log_p.add_argument("msg_type_name")
    log_p.add_argument("payload_path")

    args = parser.parse_args()
    if args.command == "init":
        cmd_init()
    elif args.command == "register":
        cmd_register(args.ip, args.json_path)
    elif args.command == "disconnect":
        cmd_disconnect(args.node_id, args.session_id)
    elif args.command == "log":
        cmd_log(
            args.node_id,
            args.direction,
            args.msg_type_id,
            args.msg_type_name,
            args.payload_path,
        )


if __name__ == "__main__":
    main()
