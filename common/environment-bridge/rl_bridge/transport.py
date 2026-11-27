from __future__ import annotations

import json
import socket
import struct
from typing import Any

from .errors import ProtocolError


class FramedJSONConnection:
    """Four-byte little-endian length-prefixed UTF-8 JSON transport."""

    def __init__(self, sock: socket.socket, timeout: float = 30.0) -> None:
        self._socket = sock
        self._socket.settimeout(timeout)

    def send(self, message: dict[str, Any]) -> None:
        payload = json.dumps(message, separators=(",", ":")).encode("utf-8")
        self._socket.sendall(struct.pack("<I", len(payload)) + payload)

    def receive(self) -> dict[str, Any]:
        size = struct.unpack("<I", self._receive_exactly(4))[0]
        if size > 64 * 1024 * 1024:
            raise ProtocolError(f"Refusing oversized protocol frame ({size} bytes).")
        try:
            message = json.loads(self._receive_exactly(size).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ProtocolError("Peer sent invalid JSON.") from error
        if not isinstance(message, dict):
            raise ProtocolError("Protocol messages must be JSON objects.")
        return message

    def close(self) -> None:
        try:
            self._socket.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self._socket.close()

    def _receive_exactly(self, size: int) -> bytes:
        chunks: list[bytes] = []
        remaining = size
        while remaining:
            chunk = self._socket.recv(remaining)
            if not chunk:
                raise ProtocolError("Godot closed the connection unexpectedly.")
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)
