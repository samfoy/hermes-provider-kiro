"""AWS event-stream (``application/vnd.amazon.eventstream``) frame decoder.

Kiro's ``generateAssistantResponse`` returns a binary framed stream, not SSE and
not JSON lines. Each frame is:

    ┌──────────────┬──────────────┬───────────┬─────────┬─────────┬─────────┐
    │ total_len u32│ header_len u32│ prelude   │ headers │ payload │ msg CRC │
    │              │               │ CRC u32   │         │         │  u32    │
    └──────────────┴──────────────┴───────────┴─────────┴─────────┴─────────┘

All integers are big-endian. ``total_len`` covers the whole frame including both
CRCs, which is what makes incremental decoding possible: read 12 bytes, learn the
frame length, wait for that many bytes.

This is implemented by hand rather than with ``botocore.eventstream`` because the
decoder must be **incremental** — a streaming turn has to forward each token as
it lands, so the proxy cannot wait for a complete response body. It is ~80 lines
and depends only on the standard library.

Header value types come from the AWS spec; in practice Kiro only sends type 7
(UTF-8 string) for ``:event-type`` / ``:content-type`` / ``:message-type``, but
every type is skipped correctly so an unexpected header cannot desynchronize the
frame boundary.
"""

from __future__ import annotations

import json
import struct
from typing import Iterator

_PRELUDE = 12  # total_len(4) + header_len(4) + prelude_crc(4)
_TRAILER = 4  # message_crc(4)

# value-type -> fixed byte width, or None for length-prefixed
_FIXED_WIDTH = {
    0: 0,  # bool true
    1: 0,  # bool false
    2: 1,  # byte
    3: 2,  # short
    4: 4,  # integer
    5: 8,  # long
    8: 8,  # timestamp
    9: 16,  # uuid
}
_LEN_PREFIXED_U16 = (6, 7)  # byte array, string


def _parse_headers(buf: bytes, start: int, end: int) -> dict[str, object]:
    headers: dict[str, object] = {}
    pos = start
    while pos < end:
        name_len = buf[pos]
        pos += 1
        name = buf[pos : pos + name_len].decode("utf-8", "replace")
        pos += name_len
        vtype = buf[pos]
        pos += 1

        if vtype in _FIXED_WIDTH:
            width = _FIXED_WIDTH[vtype]
            raw = buf[pos : pos + width]
            pos += width
            if vtype == 0:
                headers[name] = True
            elif vtype == 1:
                headers[name] = False
            elif width:
                headers[name] = int.from_bytes(raw, "big", signed=vtype in (2, 3, 4, 5))
        elif vtype in _LEN_PREFIXED_U16:
            (vlen,) = struct.unpack_from(">H", buf, pos)
            pos += 2
            raw = buf[pos : pos + vlen]
            pos += vlen
            headers[name] = (
                raw.decode("utf-8", "replace") if vtype == 7 else raw
            )
        else:
            # Unknown type: cannot know its width, so stop rather than risk
            # misreading the rest of the header block.
            break
    return headers


class EventStreamDecoder:
    """Incremental decoder. Feed bytes, get whole frames out.

    Usage::

        dec = EventStreamDecoder()
        for chunk in response:
            for headers, payload in dec.feed(chunk):
                ...
    """

    def __init__(self) -> None:
        self._buf = bytearray()

    def feed(self, data: bytes) -> Iterator[tuple[dict[str, object], bytes]]:
        """Append ``data`` and yield every frame that is now complete."""
        self._buf.extend(data)
        while True:
            if len(self._buf) < _PRELUDE:
                return
            total_len, header_len = struct.unpack_from(">II", self._buf, 0)
            # Guard against a corrupt prelude claiming an absurd length.
            if total_len < _PRELUDE + _TRAILER or total_len > 64 * 1024 * 1024:
                self._buf.clear()
                return
            if len(self._buf) < total_len:
                return

            frame = bytes(self._buf[:total_len])
            del self._buf[:total_len]

            headers = _parse_headers(frame, _PRELUDE, _PRELUDE + header_len)
            payload = frame[_PRELUDE + header_len : total_len - _TRAILER]
            yield headers, payload

    @property
    def buffered(self) -> int:
        return len(self._buf)


def parse_payload(payload: bytes) -> dict:
    """Decode a frame payload as JSON, returning ``{}`` when it is not JSON."""
    if not payload:
        return {}
    try:
        value = json.loads(payload)
    except (ValueError, UnicodeDecodeError):
        return {}
    return value if isinstance(value, dict) else {}
