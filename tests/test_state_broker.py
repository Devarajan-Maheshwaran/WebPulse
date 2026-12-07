import json
import socket
import threading
import time
import unittest

from state_broker import BrokerHandler, StateStore, ThreadedBroker
import state_broker as state_broker_mod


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

    def test_quiet_connected_subscriber_survives_beyond_send_timeout(self):
        store = StateStore(send_timeout=0.05)
        orig_store = state_broker_mod.STORE
        state_broker_mod.STORE = store
        try:
            with ThreadedBroker(("127.0.0.1", 0), BrokerHandler) as server:
                port = server.server_address[1]
                t = threading.Thread(target=server.serve_forever, daemon=True)
                t.start()
                client = socket.create_connection(("127.0.0.1", port), timeout=2.0)
                client.sendall(b'{"type":"subscribe"}\n')
                deadline = time.monotonic() + 1.0
                while len(store.subscribers) < 1 and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertEqual(len(store.subscribers), 1)

                # Trigger a first write so the writer touches slot.client, then send a
                # harmless newline so BrokerHandler re-enters recv() with the mutated timeout
                store.publish({"heart_rate": 70.0, "stress_state": "NORMAL", "seq": 1})
                first = client.recv(4096).decode("utf-8").strip()
                self.assertEqual(json.loads(first)["seq"], 1)
                client.sendall(b"\n")

                # Stay completely quiet longer than send_timeout (0.05s)
                time.sleep(0.20)
                self.assertEqual(len(store.subscribers), 1)

                store.publish({"heart_rate": 75.0, "stress_state": "CALM", "seq": 99})
                line = client.recv(4096).decode("utf-8").strip()
                self.assertEqual(json.loads(line)["seq"], 99)
                client.close()
                server.shutdown()
        finally:
            state_broker_mod.STORE = orig_store

    def test_concurrent_publish_order_matches_latest_and_overflow_drops_oldest(self):
        store = StateStore(max_queue=4)
        # Verify queue overflow retains newest states (drops oldest)
        slow_sock = _SlowOrFailingSocket(delay=0.05)
        store.subscribe(slow_sock)
        for i in range(10):
            store.publish({"seq": i, "stress_state": "NORMAL"})
        time.sleep(0.6)
        seqs = [json.loads(b.decode("utf-8"))["seq"] for b in slow_sock.sent]
        self.assertEqual(seqs, sorted(seqs))
        self.assertEqual(seqs[-1], 9)
        store.unsubscribe(slow_sock)

        # Verify concurrent publish/subscribe interleavings never deliver older state after newer
        store2 = StateStore(max_queue=512)
        c1, s1 = socket.socketpair()
        c1.settimeout(2.0)
        store2.subscribe(s1)

        def pub_worker(start):
            for k in range(50):
                store2.publish({"seq": start + k, "stress_state": "NORMAL"})

        t1 = threading.Thread(target=pub_worker, args=(0,))
        t2 = threading.Thread(target=pub_worker, args=(1000,))
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)

        received = []
        buf = b""
        while len(received) < 100:
            chunk = c1.recv(65536)
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                if line:
                    received.append(json.loads(line.decode("utf-8")))
        self.assertEqual(received[-1], store2.latest)
        store2.unsubscribe(s1)
        c1.close()
        s1.close()

    def test_subscribe_and_publish_interleaving_cannot_deliver_initial_state_after_newer(self):
        store = StateStore()
        store.publish({"seq": 1, "stress_state": "CALM"})

        c1, s1 = socket.socketpair()
        c1.settimeout(2.0)

        # Hook json.dumps during subscribe so that if subscribe() builds the
        # initial payload outside self.lock, publish(2) will overtake it.
        orig_dumps = state_broker_mod.json.dumps
        entered_sub_dumps = threading.Event()
        release_sub_dumps = threading.Event()

        def hooked_dumps(obj, *args, **kwargs):
            if obj.get("seq") == 1 and not entered_sub_dumps.is_set():
                entered_sub_dumps.set()
                release_sub_dumps.wait(timeout=0.3)
            return orig_dumps(obj, *args, **kwargs)

        state_broker_mod.json.dumps = hooked_dumps
        try:
            sub_thread = threading.Thread(target=store.subscribe, args=(s1,))
            sub_thread.start()
            self.assertTrue(entered_sub_dumps.wait(timeout=1.0))

            pub_thread = threading.Thread(
                target=store.publish, args=({"seq": 2, "stress_state": "NORMAL"},)
            )
            pub_thread.start()
            # Give publish(2) a chance to run if subscribe() released self.lock
            time.sleep(0.05)
            release_sub_dumps.set()
            sub_thread.join(timeout=2.0)
            pub_thread.join(timeout=2.0)
        finally:
            state_broker_mod.json.dumps = orig_dumps

        received = []
        buf = b""
        while len(received) < 2:
            chunk = c1.recv(4096)
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                if line:
                    received.append(json.loads(line.decode("utf-8"))["seq"])

        self.assertEqual(received, [1, 2])
        self.assertEqual(store.latest["seq"], 2)
        store.unsubscribe(s1)
        c1.close()
        s1.close()

    def test_real_stalled_tcp_socket_times_out_within_send_timeout_budget(self):
        store = StateStore(send_timeout=0.1)
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        port = listener.getsockname()[1]

        peer = socket.create_connection(("127.0.0.1", port), timeout=2.0)
        # Shrink peer receive buffer so TCP window fills quickly and peer never reads
        peer.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        server_sock, _ = listener.accept()
        server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)

        store.subscribe(server_sock)
        # Publish multiple 1 MB payloads until kernel loopback buffers fill and stall
        big_blob = "x" * (1024 * 1024)
        t0 = time.monotonic()
        for i in range(16):
            store.publish({"seq": i, "blob": big_blob})
            if server_sock not in store.subscribers:
                break

        deadline = time.monotonic() + 2.0
        while server_sock in store.subscribers and time.monotonic() < deadline:
            time.sleep(0.02)
        elapsed = time.monotonic() - t0
        self.assertNotIn(server_sock, store.subscribers)
        self.assertLess(elapsed, 2.0)

        peer.close()
        server_sock.close()
        listener.close()

    def test_end_to_end_writer_timeout_closes_real_broker_connection_and_reconnect_gets_latest(self):
        store = StateStore(send_timeout=0.1)
        orig_store = state_broker_mod.STORE
        state_broker_mod.STORE = store
        try:
            with ThreadedBroker(("127.0.0.1", 0), BrokerHandler) as server:
                port = server.server_address[1]
                srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
                srv_thread.start()

                # Connect a real subscriber that stops reading so its outbound writer stalls
                stalled_client = socket.create_connection(("127.0.0.1", port), timeout=2.0)
                stalled_client.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
                stalled_client.sendall(b'{"type":"subscribe"}\n')
                deadline = time.monotonic() + 1.0
                while len(store.subscribers) < 1 and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertEqual(len(store.subscribers), 1)

                big_blob = "x" * (1024 * 1024)
                for i in range(16):
                    store.publish({"seq": i, "blob": big_blob, "stress_state": "NORMAL"})
                    if len(store.subscribers) == 0:
                        break

                deadline = time.monotonic() + 2.0
                while len(store.subscribers) > 0 and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertEqual(len(store.subscribers), 0)

                # Publish a small post-timeout state; the stalled client must see EOF/error
                # (not remain silently connected without updates)
                store.publish({"seq": 999, "stress_state": "CALM"})
                stalled_client.settimeout(1.0)
                saw_close_or_reset = False
                try:
                    # Drain any buffered bytes that arrived before timeout, then expect EOF/reset
                    for _ in range(512):
                        chunk = stalled_client.recv(65536)
                        if not chunk:
                            saw_close_or_reset = True
                            break
                except TimeoutError:
                    self.fail("Timed-out subscriber socket remained open (recv timed out instead of EOF/reset)")
                except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, OSError):
                    saw_close_or_reset = True
                self.assertTrue(
                    saw_close_or_reset,
                    "Timed-out subscriber socket remained open instead of closing!",
                )
                stalled_client.close()

                # A reconnecting subscriber must receive the latest state (seq=999)
                reconn = socket.create_connection(("127.0.0.1", port), timeout=2.0)
                reconn.sendall(b'{"type":"subscribe"}\n')
                line = reconn.recv(4096).decode("utf-8").strip()
                self.assertEqual(json.loads(line)["seq"], 999)
                reconn.close()
                server.shutdown()
        finally:
            state_broker_mod.STORE = orig_store


if __name__ == "__main__":
    unittest.main()
