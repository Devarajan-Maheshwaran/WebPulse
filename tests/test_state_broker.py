import json
import socket
import threading
import time
import unittest

from state_broker import StateStore


class _SlowOrFailingSocket:
    def __init__(self, *, delay=0.0, exc=None):
        self.delay = delay
        self.exc = exc
        self.timeout = None
        self.sent = []

    def settimeout(self, timeout):
        self.timeout = timeout

    def sendall(self, data):
        if self.delay:
            time.sleep(self.delay)
        if self.exc is not None:
            raise self.exc
        self.sent.append(data)


class TestStateBrokerConcurrency(unittest.TestCase):
    def test_concurrent_publishers_preserve_valid_json_lines_and_latest_state(self):
        store = StateStore()
        client_sock, server_sock = socket.socketpair()
        client_sock.settimeout(2.0)
        store.subscribe(server_sock)

        total_per_thread = 40
        num_threads = 4
        barrier = threading.Barrier(num_threads)

        def worker(tid):
            barrier.wait()
            for idx in range(total_per_thread):
                store.publish({
                    "heart_rate": 60.0 + tid,
                    "stress_state": "NORMAL",
                    "seq": f"{tid}-{idx}",
                })

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(num_threads)]
        for t in threads:
            t.start()

        received_lines = []
        expected_total = num_threads * total_per_thread
        buf = b""
        while len(received_lines) < expected_total:
            chunk = client_sock.recv(65536)
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                if line:
                    received_lines.append(line.decode("utf-8"))

        for t in threads:
            t.join(timeout=5.0)
        store.unsubscribe(server_sock)
        client_sock.close()
        server_sock.close()

        self.assertEqual(len(received_lines), expected_total)
        parsed = [json.loads(line) for line in received_lines]
        self.assertEqual(parsed[-1], store.latest)

    def test_slow_or_timed_out_subscriber_does_not_block_publish_or_healthy_subscriber(self):
        store = StateStore(send_timeout=0.05)
        slow_sock = _SlowOrFailingSocket(delay=0.15, exc=TimeoutError("send timed out"))
        healthy_client, healthy_server = socket.socketpair()
        healthy_client.settimeout(2.0)
        store.subscribe(slow_sock)
        store.subscribe(healthy_server)

        t0 = time.monotonic()
        store.publish({"heart_rate": 72.0, "stress_state": "CALM", "seq": 1})
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 0.05)

        line = healthy_client.recv(4096).decode("utf-8").strip()
        self.assertEqual(json.loads(line)["heart_rate"], 72.0)

        # Wait for slow_sock's writer to hit TimeoutError and unsubscribe cleanly
        deadline = time.monotonic() + 1.0
        while slow_sock in store.subscribers and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertNotIn(slow_sock, store.subscribers)
        self.assertIn(healthy_server, store.subscribers)

        store.unsubscribe(healthy_server)
        healthy_client.close()
        healthy_server.close()

    def test_disconnected_subscriber_is_removed_without_deadlock(self):
        store = StateStore()
        dead_sock = _SlowOrFailingSocket(exc=BrokenPipeError("peer closed"))
        store.subscribe(dead_sock)
        store.publish({"heart_rate": 68.0, "stress_state": "NORMAL"})
        deadline = time.monotonic() + 1.0
        while dead_sock in store.subscribers and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertNotIn(dead_sock, store.subscribers)
        # Re-calling unsubscribe must remain idempotent and deadlock-free
        store.unsubscribe(dead_sock)


if __name__ == "__main__":
    unittest.main()
