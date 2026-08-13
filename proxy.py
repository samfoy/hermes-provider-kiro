"""Loopback proxy: OpenAI Chat Completions in, Kiro event-stream out.

Why a proxy is required
-----------------------
Hermes talks to providers over OpenAI-compatible HTTP. Kiro is not
OpenAI-compatible in any layer:

* **Auth** — an OIDC bearer token that expires hourly and must be refreshed from
  a store shared with ``kiro-cli``. Hermes attaches one static ``Authorization``
  header for the life of the process.
* **Request** — a nested ``conversationState`` with ``history`` /
  ``currentMessage``, no ``system`` role, and tool traffic embedded in messages.
* **Response** — ``application/vnd.amazon.eventstream``, a binary framed
  protocol, not SSE.

No config entry can bridge that, so this module terminates the OpenAI protocol
locally, translates both directions, and refreshes credentials per request.

Security
--------
Binds ``127.0.0.1`` only, with no bind-address option. The listener is an
unauthenticated path to the user's Kiro entitlement, so it must never be
reachable off-host. Any inbound ``Authorization`` header is discarded rather than
forwarded.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from credentials import (
    _SSL_CONTEXT,
    KiroAuthError,
    get_credentials,
    get_profile_arn,
    runtime_endpoint,
)
from eventstream import EventStreamDecoder, parse_payload
from models import build_effort, get_model_info, list_models, resolve_model_id
from translate import build_kiro_request

logger = logging.getLogger(__name__)

DEFAULT_PORT = 8795
_RUNTIME_PATH = "/generateAssistantResponse"

# Kiro's own client identifies as the Q CLI. The service gates some behavior on
# this UA, so it is sent verbatim rather than as a Hermes-branded string.
_UA_TEMPLATE = (
    "aws-sdk-rust/1.0.0 ua/2.1 os/other lang/rust "
    "api/codewhispererstreaming#1.28.3 m/E app/AmazonQ-For-CLI "
    "md/appVersion-1.28.3-{mid}"
)


def _sse(obj: dict) -> bytes:
    return f"data: {json.dumps(obj, separators=(',', ':'))}\n\n".encode()


def _chunk(cid: str, model: str, delta: dict, finish: str | None = None) -> dict:
    return {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "hermes-kiro/1.0"

    # ── plumbing ────────────────────────────────────────────────────────────
    def log_message(self, fmt: str, *args) -> None:  # silence stderr spam
        logger.debug("kiro-proxy: " + fmt, *args)

    def _json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status: int, message: str, etype: str = "kiro_error") -> None:
        logger.warning("kiro-proxy: %s %s", status, message)
        self._json(status, {"error": {"message": message, "type": etype, "code": status}})

    # ── routes ──────────────────────────────────────────────────────────────
    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0].rstrip("/")
        # Match the models route exactly rather than by suffix.
        #
        # Hermes treats any loopback base_url as a "local server" and probes
        # ``/api/v1/models`` to sniff for LM Studio. A suffix match answered that
        # probe, so Hermes concluded this proxy WAS LM Studio and then parsed the
        # response with LM Studio's schema (``models[]`` with
        # ``loaded_instances[].config``). Ours is the OpenAI schema
        # (``data[]``), so every field came back empty and each model silently
        # fell back to a generic context window — a 1M model capped with no error
        # anywhere. Returning 404 on the LM Studio path makes detection fall
        # through to the correct OpenAI-compatible branch.
        if path in ("/v1/models", "/models"):
            now = int(time.time())
            # Publish the real per-model limits here. Hermes reads the context
            # window straight out of this payload (``_CONTEXT_LENGTH_KEYS`` /
            # ``_MAX_COMPLETION_KEYS`` in agent/model_metadata.py), so omitting
            # them silently caps a 1M-context model at a generic default with no
            # error anywhere. Both key spellings are included so either lookup
            # path finds them.
            data = []
            for name in list_models():
                info = get_model_info(name)
                data.append(
                    {
                        "id": name,
                        "object": "model",
                        "created": now,
                        "owned_by": "kiro",
                        "context_length": info.context_window,
                        "context_window": info.context_window,
                        "max_input_tokens": info.context_window,
                        "max_output_tokens": info.max_output,
                        "max_completion_tokens": info.max_output,
                    }
                )
            self._json(200, {"object": "list", "data": data})
        elif path in ("/v1/health", "/health"):
            self._json(200, {"status": "ok"})
        else:
            self._error(404, f"Unknown path: {self.path}", "not_found")

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0].rstrip("/")
        if not path.endswith("/chat/completions"):
            self._error(404, f"Unknown path: {self.path}", "not_found")
            return

        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        raw = self.rfile.read(length) if length else b""
        try:
            payload = json.loads(raw or b"{}")
        except ValueError as exc:
            self._error(400, f"Invalid JSON body: {exc}", "invalid_request_error")
            return

        model_id = resolve_model_id(payload.get("model") or "auto")
        stream = bool(payload.get("stream"))
        cid = f"chatcmpl-{uuid.uuid4().hex[:24]}"

        # Reuse the caller's conversation id when present so Kiro sees one
        # continuous conversation instead of a new one per turn.
        conversation_id = str(
            payload.get("user") or payload.get("conversation_id") or uuid.uuid4()
        )

        effort = build_effort(model_id, payload.get("reasoning_effort"))
        try:
            body = build_kiro_request(payload, model_id, conversation_id, effort)
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("kiro-proxy: request translation failed")
            self._error(500, f"Kiro request translation failed: {exc}")
            return

        try:
            upstream, creds = self._open_upstream(body)
        except KiroAuthError as exc:
            self._error(401, str(exc), "authentication_error")
            return
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:2000]
            # Relay the upstream status and body verbatim: Kiro's message names
            # the real problem (quota, capacity, context overflow), and masking
            # it as a generic 502 would destroy that.
            self._error(exc.code, detail or exc.reason or "Kiro API error")
            return
        except urllib.error.URLError as exc:
            self._error(502, f"Cannot reach Kiro runtime: {exc.reason}")
            return

        del creds
        with upstream:
            if stream:
                self._relay_stream(upstream, cid, model_id)
            else:
                self._relay_blocking(upstream, cid, model_id)

    # ── upstream ────────────────────────────────────────────────────────────
    def _open_upstream(self, body: dict):
        """POST to Kiro, retrying once with fresh credentials on a 403.

        A 403 here is almost always a token that rotated between our read and the
        request (kiro-cli refreshing concurrently), so one forced refresh clears
        it. Retrying more would just spam a genuinely unauthorized caller.
        """
        last: urllib.error.HTTPError | None = None
        for attempt in (0, 1):
            creds = get_credentials(force_refresh=attempt == 1)
            body["profileArn"] = get_profile_arn(force=attempt == 1)
            mid = uuid.uuid4().hex
            ua = _UA_TEMPLATE.format(mid=mid)
            req = urllib.request.Request(
                runtime_endpoint(creds.api_region) + _RUNTIME_PATH,
                data=json.dumps(body).encode(),
                method="POST",
                headers={
                    "Content-Type": "application/json",
                    "Accept": "application/vnd.amazon.eventstream",
                    "Authorization": f"Bearer {creds.access_token}",
                    "x-amzn-codewhisperer-optout": "true",
                    "amz-sdk-invocation-id": str(uuid.uuid4()),
                    "amz-sdk-request": "attempt=1; max=1",
                    "x-amzn-kiro-agent-mode": "vibe",
                    "x-amz-user-agent": ua,
                    "user-agent": ua,
                },
            )
            try:
                # Shared TLS context: some interpreters have no linked CA store,
                # so the default context trusts nothing (see credentials.py).
                return (
                    urllib.request.urlopen(req, timeout=300, context=_SSL_CONTEXT),
                    creds,
                )
            except urllib.error.HTTPError as exc:
                if exc.code == 403 and attempt == 0:
                    logger.info("kiro-proxy: 403 — refreshing credentials and retrying")
                    last = exc
                    continue
                raise
        assert last is not None
        raise last

    # ── response translation ────────────────────────────────────────────────
    def _iter_events(self, upstream):
        """Yield parsed Kiro events as they arrive."""
        decoder = EventStreamDecoder()
        while True:
            chunk = upstream.read(8192)
            if not chunk:
                break
            for headers, payload in decoder.feed(chunk):
                event_type = headers.get(":event-type")
                yield str(event_type or ""), parse_payload(payload)

    def _relay_stream(self, upstream, cid: str, model_id: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        def write(obj: dict) -> None:
            self.wfile.write(_sse(obj))
            self.wfile.flush()  # per-token flush; buffering would stall output

        write(_chunk(cid, model_id, {"role": "assistant", "content": ""}))

        state = _ToolState()
        finish = "stop"
        prev_text = ""
        try:
            for event_type, data in self._iter_events(upstream):
                if event_type == "assistantResponseEvent":
                    text = data.get("content")
                    if isinstance(text, str) and text and text != prev_text:
                        prev_text = text
                        write(_chunk(cid, model_id, {"content": text}))
                elif event_type == "toolUseEvent":
                    for delta in state.consume(data):
                        write(_chunk(cid, model_id, {"tool_calls": [delta]}))
                elif event_type == "metadataEvent":
                    if data.get("stopReason") == "TOOL_USE":
                        finish = "tool_calls"
                elif event_type == "error" or "error" in data:
                    msg = data.get("message") or data.get("error") or "Kiro stream error"
                    write(_chunk(cid, model_id, {"content": f"\n[kiro error] {msg}"}))
                    finish = "stop"
                    break
            for delta in state.flush():
                write(_chunk(cid, model_id, {"tool_calls": [delta]}))
            if state.count:
                finish = "tool_calls"
            write(_chunk(cid, model_id, {}, finish))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            logger.debug("kiro-proxy: client disconnected mid-stream")

    def _relay_blocking(self, upstream, cid: str, model_id: str) -> None:
        state = _ToolState()
        text_parts: list[str] = []
        prev_text = ""
        finish = "stop"
        for event_type, data in self._iter_events(upstream):
            if event_type == "assistantResponseEvent":
                text = data.get("content")
                if isinstance(text, str) and text and text != prev_text:
                    prev_text = text
                    text_parts.append(text)
            elif event_type == "toolUseEvent":
                list(state.consume(data))
            elif event_type == "metadataEvent":
                if data.get("stopReason") == "TOOL_USE":
                    finish = "tool_calls"
        list(state.flush())

        message: dict = {"role": "assistant", "content": "".join(text_parts) or None}
        if state.calls:
            message["tool_calls"] = state.calls
            finish = "tool_calls"
        info = get_model_info(model_id)
        self._json(
            200,
            {
                "id": cid,
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model_id,
                "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                "usage": {
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                },
                "x_kiro_context_window": info.context_window,
            },
        )


class _ToolState:
    """Reassemble Kiro ``toolUseEvent`` frames into OpenAI tool-call deltas.

    Kiro streams a tool call as: one frame naming the tool, then frames carrying
    fragments of the argument JSON, then a frame with ``stop: true``. OpenAI wants
    an indexed delta whose first chunk holds id/name and whose later chunks append
    to ``arguments``. Empty arguments become ``{}`` — a zero-argument call is
    legitimate, not a truncated one.
    """

    def __init__(self) -> None:
        self.index = -1
        self.current_id: str | None = None
        self.buffer = ""
        self.name = ""
        self.count = 0
        self.calls: list[dict] = []

    def consume(self, data: dict):
        tool_id = data.get("toolUseId")
        name = data.get("name")
        fragment = data.get("input")

        if tool_id and tool_id != self.current_id:
            yield from self.flush()
            self.index += 1
            self.current_id = tool_id
            self.name = str(name or "")
            self.buffer = ""
            yield {
                "index": self.index,
                "id": tool_id,
                "type": "function",
                "function": {"name": self.name, "arguments": ""},
            }

        if isinstance(fragment, str) and fragment:
            self.buffer += fragment
            yield {"index": self.index, "function": {"arguments": fragment}}
        elif isinstance(fragment, dict) and fragment:
            text = json.dumps(fragment)
            self.buffer += text
            yield {"index": self.index, "function": {"arguments": text}}

        if data.get("stop"):
            yield from self.flush()

    def flush(self):
        if self.current_id is None:
            return
        args = self.buffer.strip() or "{}"
        self.calls.append(
            {
                "index": self.index,
                "id": self.current_id,
                "type": "function",
                "function": {"name": self.name, "arguments": args},
            }
        )
        self.count += 1
        self.current_id = None
        self.buffer = ""
        self.name = ""
        return
        yield  # pragma: no cover - generator marker


class KiroProxy:
    """Lazily-started singleton loopback proxy."""

    def __init__(self, pinned_port: int = DEFAULT_PORT) -> None:
        self._port = pinned_port
        self._server: ThreadingHTTPServer | None = None
        self._lock = threading.Lock()

    def start(self) -> int:
        """Start the listener if needed and return its port. Idempotent."""
        with self._lock:
            if self._server is not None:
                return self._server.server_address[1]

            last_exc: OSError | None = None
            for port in (self._port, 0):  # pinned first, ephemeral fallback
                try:
                    server = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
                except OSError as exc:
                    last_exc = exc
                    continue
                server.daemon_threads = True  # a stuck turn must not block others
                thread = threading.Thread(
                    target=server.serve_forever,
                    name="hermes-kiro-proxy",
                    daemon=True,
                )
                thread.start()
                self._server = server
                bound = server.server_address[1]
                logger.info("kiro-proxy: listening on 127.0.0.1:%s", bound)
                return bound

            raise RuntimeError(f"kiro proxy could not bind a port: {last_exc}")

    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.start()}/v1"


if __name__ == "__main__":  # manual run
    logging.basicConfig(level=logging.INFO)
    proxy = KiroProxy()
    print(proxy.base_url())
    threading.Event().wait()
