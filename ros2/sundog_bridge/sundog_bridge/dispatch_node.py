"""
interactive console for dispatch drivers
Usage:
    ros2 run sundog_bridge dispatch_node                 # interactive console
    ros2 run sundog_bridge dispatch_node --panel 47      # one-shot dispatch & watch
"""
from __future__ import annotations

import argparse
import random
import threading
import time

import rclpy
from rclpy.node import Node
from std_srvs.srv import Trigger
from sundog_interfaces.msg import MissionStatus, PanelTarget


class DispatchNode(Node):
    """Publishes PanelTarget commands and prints clean MissionStatus updates."""

    def __init__(self) -> None:
        super().__init__("dispatch_node")
        self.target_pub = self.create_publisher(PanelTarget, "/sundog/target_panel", 10)
        self.reset_client = self.create_client(Trigger, "/sundog/sim/reset")
        self.create_subscription(MissionStatus, "/sundog/mission_status", self._on_status, 10)

        self._last_key: tuple[int, str, str] | None = None
        self._last_print_mono = 0.0
        self.last_state = "IDLE"
        self.done_event = threading.Event()

    def _on_status(self, msg: MissionStatus) -> None:
        key = (int(msg.panel_id), msg.state, msg.reason)
        now = time.monotonic()
        changed = key != self._last_key
        periodic = (now - self._last_print_mono) >= 2.0 and msg.state in ("OUTBOUND", "RETURN_HOME")

        if changed or periodic:
            self._last_key = key
            self._last_print_mono = now
            self.last_state = msg.state
            print(
                f"\r[PI5 STATUS] Panel #{msg.panel_id:03d} | state={msg.state:<11} | "
                f"dist={msg.dist_to_goal:5.2f}m | infer={msg.infer_ms:5.2f}ms | reason={msg.reason}",
                flush=True,
            )
            if msg.state in ("REACHED", "FAILED"):
                self.done_event.set()

    def send_panel(self, panel_id: int, severity: float = 0.95, source: str = "operator_cli") -> None:
        self.done_event.clear()
        msg = PanelTarget()
        msg.panel_id = int(panel_id)
        msg.severity = float(severity)
        msg.source = source
        self.target_pub.publish(msg)
        if panel_id == 0:
            print("[DISPATCH] Sent ABORT (panel_id=0).", flush=True)
        else:
            print(f"[DISPATCH] Sent target Panel #{panel_id:03d} (source={source}).", flush=True)

    def reset_sim(self) -> None:
        if not self.reset_client.wait_for_service(timeout_sec=1.5):
            print("[RESET] /sundog/sim/reset service not available.", flush=True)
            return
        future = self.reset_client.call_async(Trigger.Request())
        deadline = time.monotonic() + 2.0
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.05)
        if future.done() and future.result() is not None:
            print(f"[RESET] {future.result().message}", flush=True)
        else:
            print("[RESET] Timed out waiting for sim reset response.", flush=True)


def main(args=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=int, default=None, help="One-shot panel ID (1..100)")
    parsed, ros_args = parser.parse_known_args()

    rclpy.init(args=ros_args)
    node = DispatchNode()

    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    try:
        if parsed.panel is not None:
            # Brief pause so DDS discovers the Pi 5 subscriber before publishing once
            time.sleep(0.6)
            node.send_panel(parsed.panel, source="cli_oneshot")
            while rclpy.ok() and not node.done_event.is_set():
                time.sleep(0.1)
            return

        print(
            "\n=== Project SunDog Mission Console ===\n"
            "Commands:\n"
            "  <1..100>   Dispatch rover to solar panel ID\n"
            "  rand       Dispatch rover to a random panel in 1..100\n"
            "  reset      Snap MuJoCo rover back to black hub pad (0, 0)\n"
            "  abort      Stop rover immediately (panel_id=0)\n"
            "  quit       Exit console\n",
            flush=True,
        )

        while rclpy.ok():
            try:
                cmd = input("SunDog> ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                break
            if not cmd:
                continue
            if cmd in ("q", "quit", "exit"):
                break
            if cmd == "rand":
                node.send_panel(random.randint(1, 100), source="random_demo")
            elif cmd == "reset":
                node.reset_sim()
            elif cmd == "abort":
                node.send_panel(0, severity=0.0, source="abort_cli")
            elif cmd.isdigit() and 1 <= int(cmd) <= 100:
                node.send_panel(int(cmd), source="operator_cli")
            else:
                print("Enter a panel number (1..100), 'rand', 'reset', 'abort', or 'quit'.", flush=True)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()