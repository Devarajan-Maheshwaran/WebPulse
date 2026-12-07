"""Process 3: in-memory local IPC broker for WebPulse physiological state.

The broker never writes metrics to disk. Vision publishes the latest WESAD/rPPG
state, while Gemini Live subscribes to immediate JSON-line updates.
"""

from collections import deque
import json
import select
import socket
import socketserver
import threading
import time


class _SubscriberSlot:
    def __init__(self, client, maxlen=256):
        self.client = client
        self.queue = deque(maxlen=maxlen)
        self.cond = threading.Condition()
        self.closed = False


class StateStore:
    def __init__(self, *, send_timeout=2.0, max_queue=256):
        self.latest = {}
        self.subscribers = set()
        self._slots = {}
        self.lock = threading.Lock()
        self.send_timeout = send_timeout
        self.max_queue = max_queue

    def _send_with_timeout(self, client, message):
        # Use non-blocking send() + select() with a total wall-clock deadline so
        # partial writes on large messages cannot block past send_timeout, while
        # BrokerHandler.handle() uses select() for recv() and never times out.
        use_select = False
        if hasattr(client, "fileno"):
            try:
                use_select = client.fileno() >= 0
            except (OSError, ValueError):
                use_select = False
        if not use_select:
            client.sendall(message)
            return

        if hasattr(client, "setblocking"):
            client.setblocking(False)
        deadline = time.monotonic() + self.send_timeout
        view = memoryview(message)
        sent = 0
        while sent < len(view):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("subscriber send timed out")
            _, writable, _ = select.select([], [client], [], remaining)
            if not writable:
                raise TimeoutError("subscriber send timed out")
            try:
                chunk_sent = client.send(view[sent:])
            except BlockingIOError:
                continue
            if chunk_sent <= 0:
                raise ConnectionResetError("subscriber socket closed during send")
            sent += chunk_sent

    def _writer_loop(self, slot):
        while True:
            with slot.cond:
                while not slot.queue and not slot.closed:
                    slot.cond.wait()
                if slot.closed:
                    return
                message = slot.queue.popleft()
            try:
                self._send_with_timeout(slot.client, message)
            except (OSError, TimeoutError):
                self.unsubscribe(slot.client, close_client=True)
                return

    def publish(self, state):
        message = (json.dumps(state, separators=(",", ":")) + "\n").encode("utf-8")
        with self.lock:
            self.latest = dict(state)
            slots = list(self._slots.values())
            sub_count = len(slots)
            for slot in slots:
                with slot.cond:
                    if not slot.closed:
                        slot.queue.append(message)
                        slot.cond.notify()
        hr = state.get("heart_rate")
        hr_str = f"{hr:.1f} BPM" if hr is not None else "Calibrating"
        stress = state.get("stress_state", "NORMAL")
        source = state.get("evidence_source", "camera_live")
        fixture = state.get("evidence_fixture_id")
        print(
            f"[State Broker] Broadcast state -> HR: {hr_str} | Stress: {stress} "
            f"| Source: {source} | Fixture: {fixture or '-'} "
            f"| Subscribers: {sub_count}"
        )

    def subscribe(self, client):
        slot = _SubscriberSlot(client, maxlen=self.max_queue)
        if hasattr(client, "setblocking"):
            try:
                client.setblocking(False)
            except OSError:
                pass
        with self.lock:
            latest = dict(self.latest)
            if latest:
                initial = (json.dumps(latest, separators=(",", ":")) + "\n").encode("utf-8")
                slot.queue.append(initial)
            self.subscribers.add(client)
            self._slots[client] = slot
            sub_count = len(self._slots)
        print(f"[State Broker] Client subscribed (Total active subscribers: {sub_count})")
        thread = threading.Thread(
            target=self._writer_loop,
            args=(slot,),
            name="broker_subscriber_writer",
            daemon=True,
        )
        thread.start()

    def unsubscribe(self, client, *, close_client=False):
        with self.lock:
            self.subscribers.discard(client)
            slot = self._slots.pop(client, None)
            sub_count = len(self._slots)
        if slot is not None:
            with slot.cond:
                slot.closed = True
                slot.cond.notify_all()
        if close_client:
            if hasattr(client, "shutdown"):
                try:
                    client.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            if hasattr(client, "close"):
                try:
                    client.close()
                except OSError:
                    pass
        print(f"[State Broker] Client unsubscribed (Remaining subscribers: {sub_count})")


STORE = StateStore()


class BrokerHandler(socketserver.BaseRequestHandler):
    def handle(self):
        buffer = ""
        subscribed = False
        try:
            while True:
                try:
                    select.select([self.request], [], [])
                    data = self.request.recv(4096)
                except BlockingIOError:
                    continue
                except (OSError, ValueError):
                    break
                if not data:
                    break
                buffer += data.decode("utf-8")
                while "\n" in buffer:
                    line, buffer = buffer.split("\n", 1)
                    if not line.strip():
                        continue
                    message = json.loads(line)
                    if message.get("type") == "publish":
                        STORE.publish(message.get("state", {}))
                    elif message.get("type") == "subscribe":
                        STORE.subscribe(self.request)
                        subscribed = True
        finally:
            if subscribed:
                STORE.unsubscribe(self.request)


class ThreadedBroker(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def main():
    with ThreadedBroker(("127.0.0.1", 5003), BrokerHandler) as server:
        print("[State Broker] Process 3 listening on 127.0.0.1:5003")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\n[State Broker] Stopped.")


if __name__ == "__main__":
    main()
