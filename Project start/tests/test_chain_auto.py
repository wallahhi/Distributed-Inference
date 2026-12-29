"""`chain auto` on a real local cluster whose nodes and links are made unequal.

    python tests/test_chain_auto.py    # after compiling, see README.md

    small  fast, but only enough RAM for 5 layers
    slow   40 ms extra per layer
    far    6 ms extra per layer, 30 ms link to `small`
    near   3 ms extra per layer, fast link to `small`

Checks the measurements, the chosen chains, that the predicted speed is close
to the real one, that recovery takes the best spare, that a layer
is cut when whole layers don't fit, and that a second
controller is refused. Same ports as test_end_to_end.py.
"""

import statistics
import time

import test_end_to_end as e2e
from test_end_to_end import Proc, driver

import measure  # orchestrator/measure.py
from controller import OrchestratorClient

e2e.LAYERS = 12
TOKENS = 12


def run(sd_steps=None) -> dict:
    return driver.run_distributed_inference(e2e.PROMPT, max_new_tokens=TOKENS, on_step=sd_steps)


def main() -> None:
    sd = e2e.random_state_dict()
    driver.load_current_model = lambda: e2e.model_of(sd)
    e2e.TOKENS = TOKENS
    reference = e2e.single_process_tokens(sd)
    saved = measure.MEASUREMENTS_PATH.read_bytes() if measure.MEASUREMENTS_PATH.exists() else None

    procs: list[Proc] = []
    try:
        orch = Proc(["./orchestrator"])
        procs.append(orch)
        orch.wait_for("Orchestrator listening")

        def start(name: str, port: int, delay_ms: int, ram_mb: int, links: str = "") -> int:
            procs.append(Proc(["./node", "--name", f"auto-{name}", "--port", str(port), "--ram", str(ram_mb)],
                              DINF_DEBUG_LAYER_DELAY_MS=str(delay_ms), DINF_DEBUG_LINK_DELAY=links))
            return int(orch.wait_for(r"node_id=(\d+)").group(1))

        small = start("small", 8181, 0, 690, "8183=30")
        slow = start("slow", 8182, 40, 4000)
        far = start("far", 8183, 6, 4000, "8181=30")
        near = start("near", 8184, 3, 4000)
        near_proc = procs[-1]
        time.sleep(1.5)

        orch.type("chain auto")
        orch.wait_for("Predicted", timeout=120)
        with OrchestratorClient() as client:
            status = client.cluster_status()
            nodes, links, plan = measure.load({n["id"]: n for n in status["nodes"]}, "gpt2")
            assert measure.model_request(e2e.GPT2, 1024).whole_layers(nodes[small]) == 5, nodes[small]
            assert nodes[slow].decode_ms > 40 and nodes[near].decode_ms > 3 > nodes[small].decode_ms, nodes
            assert 29 < links[small, far].latency_ms < 40 and links[small, near].latency_ms < 5, links
            assert len(links) == 20
            split = dict(zip(status["chain"], status["chain_layers"]))
            assert split == {small: 5, near: 7}, split
            try:
                with OrchestratorClient() as second:
                    second.cluster_status()
                raise AssertionError("a second controller was accepted")
            except RuntimeError as exc:
                assert "busy" in str(exc), exc
        print("PASS: measured the cluster and picked the fast pair; second controller refused")

        result = run()
        assert result["tokens"] == reference
        real, predicted = statistics.median(result["token_ms"]), plan["token_ms"]
        print(f"PASS: tokens match; predicted {predicted:.1f} ms per token, real {real:.1f} ms")
        assert abs(real - predicted) / real < 0.4, "prediction is far off"

        orch.type(f"chain {small}:5 {far}:7")
        orch.wait_for("Chain: ")
        other = statistics.median(run()["token_ms"])
        assert other > real + 35, (other, real)   # 30 ms link + 7 slower layers
        print(f"PASS: the same split over the slow link really is slower ({other:.1f} ms)")

        orch.type("chain auto 3")
        orch.wait_for("Predicted", timeout=120)
        with OrchestratorClient() as client:
            chain = client.cluster_status()["chain"]
        assert chain in ([small, near, far], [far, near, small]), chain
        print("PASS: with three nodes, the order avoids the slow link")

        orch.type(f"chain {small}:5 {near}:7")
        orch.wait_for("Chain: ")
        steps = 0

        def kill_near(_hidden) -> None:
            nonlocal steps
            steps += 1
            if steps == 3:
                near_proc.p.kill()

        result = run(kill_near)
        assert result["chain"] == [small, far], result["chain"]   # not `slow`, although its ID is lower
        assert result["tokens"] == reference
        print("PASS: recovery took the faster spare, tokens match")

        e2e.stop_all(procs)
        procs.clear()
        orch = Proc(["./orchestrator"])
        procs.append(orch)
        orch.wait_for("Orchestrator listening")
        half = start("small", 8181, 0, 512 + 184)    # room for 5 layers + an attention
        rest = start("near", 8184, 0, 512 + 220)     # room for 6 layers + an FFN
        time.sleep(1.5)
        orch.type("chain auto")
        orch.wait_for("a layer is cut", timeout=120)
        with OrchestratorClient() as client:
            status = client.cluster_status()
        assert dict(zip(status["chain"], status["chain_layers"])) == {half: 5.5, rest: 6.5}, status  # either order fits
        assert run()["tokens"] == reference
        print("PASS: whole layers don't fit, so one layer was cut; tokens match")
    finally:
        e2e.stop_all(procs)
        if saved is None:
            measure.MEASUREMENTS_PATH.unlink(missing_ok=True)
        else:
            measure.MEASUREMENTS_PATH.write_bytes(saved)
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
