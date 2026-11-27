import socket
import threading
import unittest

from rl_bridge.transport import FramedJSONConnection


class FramedJSONConnectionTests(unittest.TestCase):
    def test_round_trip_handles_fragmented_socket_reads(self) -> None:
        left, right = socket.socketpair()
        sender = FramedJSONConnection(left)
        receiver = FramedJSONConnection(right)
        expected = {"type": "step", "id": 7, "action": [0.0, 1.0]}
        thread = threading.Thread(target=sender.send, args=(expected,))
        thread.start()
        self.assertEqual(receiver.receive(), expected)
        thread.join()
        sender.close()
        receiver.close()


if __name__ == "__main__":
    unittest.main()
