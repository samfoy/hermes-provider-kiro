"""Hermetic tests for the Kiro provider. No credentials, no network.

Run:
    ~/.hermes/hermes-agent/venv/bin/python -m pytest test_kiro.py -q

Everything here is pure translation logic plus a stub upstream, so it guards the
parts most likely to break silently: frame decoding, request shape, tool-call
reassembly, and the loopback binding.
"""

from __future__ import annotations

import json
import ssl
import struct
import sys
import threading
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eventstream import EventStreamDecoder, parse_payload  # noqa: E402
from models import build_effort, resolve_model_id  # noqa: E402
from proxy import _ToolState, KiroProxy  # noqa: E402
from translate import (  # noqa: E402
    EMPTY_CONTENT_PLACEHOLDER,
    add_placeholder_tools,
    build_kiro_request,
    convert_tools,
)


# ── event-stream framing ────────────────────────────────────────────────────
def _frame(event_type: str, payload: dict) -> bytes:
    """Build a real AWS event-stream frame (CRCs zeroed; the decoder ignores them)."""
    body = json.dumps(payload).encode()
    headers = b""
    for name, value in ((":event-type", event_type), (":content-type", "application/json")):
        headers += bytes([len(name)]) + name.encode() + b"\x07"
        headers += struct.pack(">H", len(value)) + value.encode()
    total = 12 + len(headers) + len(body) + 4
    return (
        struct.pack(">II", total, len(headers))
        + b"\x00\x00\x00\x00"
        + headers
        + body
        + b"\x00\x00\x00\x00"
    )


def test_decoder_reassembles_across_arbitrary_chunk_boundaries():
    """A frame split mid-header must not desynchronize the stream."""
    stream = _frame("assistantResponseEvent", {"content": "Hello "}) + _frame(
        "assistantResponseEvent", {"content": "world"}
    )
    for size in (1, 3, 7, 16, 64, 4096):
        dec = EventStreamDecoder()
        events = []
        for i in range(0, len(stream), size):
            for headers, payload in dec.feed(stream[i : i + size]):
                events.append((headers[":event-type"], parse_payload(payload)))
        assert [e[1]["content"] for e in events] == ["Hello ", "world"], size
        assert dec.buffered == 0


def test_decoder_holds_incomplete_frame_without_emitting():
    dec = EventStreamDecoder()
    frame = _frame("metadataEvent", {"stopReason": "END_TURN"})
    assert list(dec.feed(frame[:-5])) == []
    out = list(dec.feed(frame[-5:]))
    assert len(out) == 1
    assert parse_payload(out[0][1]) == {"stopReason": "END_TURN"}


def test_decoder_discards_corrupt_prelude_instead_of_hanging():
    dec = EventStreamDecoder()
    assert list(dec.feed(struct.pack(">II", 2, 0) + b"junk")) == []


# ── request translation ─────────────────────────────────────────────────────
def test_system_prompt_is_prepended_because_kiro_has_no_system_role():
    req = build_kiro_request(
        {
            "messages": [
                {"role": "system", "content": "You are terse."},
                {"role": "user", "content": "Hi"},
            ]
        },
        "claude-sonnet-4.5",
        "conv-1",
    )
    content = req["conversationState"]["currentMessage"]["userInputMessage"]["content"]
    assert content == "You are terse.\n\nHi"
    assert "system" not in json.dumps(req)


def test_empty_content_gets_placeholder_since_kiro_400s_on_empty():
    req = build_kiro_request(
        {"messages": [{"role": "user", "content": ""}]}, "claude-sonnet-4.5", "c"
    )
    msg = req["conversationState"]["currentMessage"]["userInputMessage"]
    assert msg["content"] == EMPTY_CONTENT_PLACEHOLDER


def test_history_alternates_by_merging_consecutive_same_role_messages():
    req = build_kiro_request(
        {
            "messages": [
                {"role": "user", "content": "one"},
                {"role": "user", "content": "two"},
                {"role": "assistant", "content": "reply"},
                {"role": "user", "content": "three"},
            ]
        },
        "claude-sonnet-4.5",
        "c",
    )
    history = req["conversationState"]["history"]
    roles = [
        "user" if "userInputMessage" in e else "assistant" for e in history
    ]
    assert roles == ["user", "assistant"]
    assert history[0]["userInputMessage"]["content"] == "one\n\ntwo"


def test_tool_call_and_result_map_into_kiro_shape():
    req = build_kiro_request(
        {
            "messages": [
                {"role": "user", "content": "weather?"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "t1",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": '{"city":"Seattle"}',
                            },
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "t1", "content": "58F"},
            ]
        },
        "claude-sonnet-4.5",
        "c",
    )
    history = req["conversationState"]["history"]
    arm = history[1]["assistantResponseMessage"]
    assert arm["toolUses"][0] == {
        "name": "get_weather",
        "toolUseId": "t1",
        "input": {"city": "Seattle"},
    }
    # The result must ride on the CURRENT user message, not a tool role.
    ctx = req["conversationState"]["currentMessage"]["userInputMessage"][
        "userInputMessageContext"
    ]
    assert ctx["toolResults"][0]["toolUseId"] == "t1"
    assert ctx["toolResults"][0]["status"] == "success"


def test_malformed_tool_arguments_do_not_raise():
    req = build_kiro_request(
        {
            "messages": [
                {"role": "user", "content": "x"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "t1",
                            "type": "function",
                            "function": {"name": "f", "arguments": "{not json"},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "t1", "content": "ok"},
            ]
        },
        "claude-sonnet-4.5",
        "c",
    )
    assert req["conversationState"]["history"][1]["assistantResponseMessage"][
        "toolUses"
    ][0]["input"] == {}


def test_error_tool_result_keeps_error_status():
    req = build_kiro_request(
        {
            "messages": [
                {"role": "user", "content": "x"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "t1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
                    ],
                },
                {"role": "tool", "tool_call_id": "t1", "content": "boom", "is_error": True},
            ]
        },
        "claude-sonnet-4.5",
        "c",
    )
    ctx = req["conversationState"]["currentMessage"]["userInputMessage"][
        "userInputMessageContext"
    ]
    assert ctx["toolResults"][0]["status"] == "error"


def test_image_content_converts_to_kiro_image_block():
    req = build_kiro_request(
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "look"},
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:image/jpeg;base64,QUJD"},
                        },
                    ],
                }
            ]
        },
        "claude-sonnet-4.5",
        "c",
    )
    images = req["conversationState"]["currentMessage"]["userInputMessage"]["images"]
    assert images == [{"format": "jpeg", "source": {"bytes": "QUJD"}}]


def test_placeholder_tools_synthesized_for_history_only_tools():
    """Kiro 400s when history references a tool with no spec — e.g. a
    title-generation call that declares no tools."""
    history = [
        {"assistantResponseMessage": {"content": "", "toolUses": [{"name": "ghost"}]}}
    ]
    out = add_placeholder_tools([], history)
    assert [t["toolSpecification"]["name"] for t in out] == ["ghost"]


def test_convert_tools_shape():
    out = convert_tools(
        [
            {
                "type": "function",
                "function": {
                    "name": "f",
                    "description": "d",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]
    )
    assert out[0]["toolSpecification"]["name"] == "f"
    assert out[0]["toolSpecification"]["inputSchema"]["json"]["type"] == "object"


# ── tool-call stream reassembly ─────────────────────────────────────────────
def test_tool_state_reassembles_fragmented_arguments():
    state = _ToolState()
    deltas = []
    frames = [
        {"name": "get_weather", "toolUseId": "t1"},
        {"input": '{"', "toolUseId": "t1", "name": "get_weather"},
        {"input": "city", "toolUseId": "t1", "name": "get_weather"},
        {"input": '": "Seattle"}', "toolUseId": "t1", "name": "get_weather"},
        {"stop": True, "toolUseId": "t1", "name": "get_weather"},
    ]
    for f in frames:
        deltas.extend(state.consume(f))
    assert state.calls[0]["function"]["name"] == "get_weather"
    assert json.loads(state.calls[0]["function"]["arguments"]) == {"city": "Seattle"}
    assert deltas[0]["id"] == "t1"  # first delta carries id + name
    assert state.count == 1


def test_zero_argument_tool_call_becomes_empty_object():
    state = _ToolState()
    list(state.consume({"name": "noop", "toolUseId": "t9"}))
    list(state.flush())
    assert state.calls[0]["function"]["arguments"] == "{}"


def test_two_sequential_tool_calls_get_distinct_indices():
    state = _ToolState()
    for f in (
        {"name": "a", "toolUseId": "t1"},
        {"input": "{}", "toolUseId": "t1", "name": "a"},
        {"name": "b", "toolUseId": "t2"},
        {"input": "{}", "toolUseId": "t2", "name": "b"},
    ):
        list(state.consume(f))
    list(state.flush())
    assert [c["index"] for c in state.calls] == [0, 1]
    assert [c["function"]["name"] for c in state.calls] == ["a", "b"]


# ── model id + effort ───────────────────────────────────────────────────────
@pytest.mark.parametrize(
    "given,expected",
    [
        ("claude-opus-4-8", "claude-opus-4.8"),  # pi's dashed spelling
        ("kiro/claude-opus-5", "claude-opus-5"),
        ("CLAUDE-SONNET-5", "claude-sonnet-5"),
        ("", "auto"),
    ],
)
def test_resolve_model_id_aliases(given, expected):
    assert resolve_model_id(given) == expected


def test_unknown_model_passes_through_for_authoritative_server_error():
    assert resolve_model_id("not-a-model") == "not-a-model"


def test_unnamed_models_rank_by_capability_not_last():
    """A model absent from _RANK must interleave by capability.

    Internal previews and account-specific entitlements are not in the curated
    name list, and ranking them last put a 1M-context Claude below 200K models.
    """
    import models as models_mod

    catalog = {
        "claude-opus-5": models_mod.ModelInfo("claude-opus-5", 1_000_000, 128_000),
        "claude-sonnet-4.5": models_mod.ModelInfo("claude-sonnet-4.5", 200_000, 64_000),
        "auto": models_mod.ModelInfo("auto", 1_000_000, 64_000),
        # Not in _RANK: same tier as opus-5.
        "claude-preview-x": models_mod.ModelInfo("claude-preview-x", 1_000_000, 128_000),
        # Not in _RANK: weak, must not jump the strong models.
        "tiny-preview": models_mod.ModelInfo("tiny-preview", 32_000, 4_096),
    }
    saved, saved_t = models_mod._cache, models_mod._cache_time
    models_mod._cache, models_mod._cache_time = catalog, 9e18
    try:
        order = models_mod.list_models()
    finally:
        models_mod._cache, models_mod._cache_time = saved, saved_t

    # The 1M/128K unnamed Claude outranks the 200K named one.
    assert order.index("claude-preview-x") < order.index("claude-sonnet-4.5")
    # ...and the weak unnamed model does not.
    assert order.index("tiny-preview") > order.index("claude-sonnet-4.5")


def test_unnamed_claude_still_gets_effort_offline():
    """Offline effort must key on family/capability, not a name list, or an
    entitled preview silently loses reasoning control."""
    import models as models_mod

    field, values = models_mod._fallback_effort("claude-preview-5")
    assert field == "output_config"
    assert "max" in values


def test_effort_uses_the_field_each_family_declares():
    assert build_effort("gpt-5.6-sol", "xhigh") == {"reasoning": {"effort": "xhigh"}}
    claude = build_effort("claude-opus-5", "max")
    assert claude["output_config"] == {"effort": "max"}
    assert claude["thinking"]["type"] == "adaptive"


def test_effort_omitted_when_model_does_not_support_it():
    """The catalog schema sets additionalProperties:false, so an unsupported
    field is a 400 rather than an ignored hint."""
    assert build_effort("claude-sonnet-4.5", "high") is None
    assert build_effort("gpt-5.6-sol", None) is None


def test_unsupported_effort_level_degrades_downward():
    # claude-opus-4.6 has no "xhigh"; it must fall to "high", never upward.
    assert build_effort("claude-opus-4.6", "xhigh")["output_config"] == {"effort": "high"}


def test_ssl_context_has_trusted_cas_or_explains_why_not():
    """Some interpreters ship no linked CA store, so ssl trusts nothing.

    That made every HTTPS call fail with CERTIFICATE_VERIFY_FAILED, catalog
    discovery raise, and the picker silently show only the curated subset. The
    resolved context must carry CAs — and must never disable verification, since
    these requests carry a live bearer token.
    """
    import credentials as creds_mod

    assert creds_mod._SSL_CONTEXT.get_ca_certs(), "no trusted CAs resolved"
    assert creds_mod._SSL_CONTEXT.verify_mode == ssl.CERT_REQUIRED
    assert creds_mod._SSL_CONTEXT.check_hostname is True


def test_ssl_context_builder_recovers_from_an_empty_default_store(monkeypatch):
    """Simulate the broken interpreter: default context with zero CAs."""
    import credentials as creds_mod

    real = ssl.create_default_context
    calls = {"n": 0}

    def fake(*args, **kwargs):
        calls["n"] += 1
        # First call mimics a build with no linked CA store.
        if calls["n"] == 1 and not args and not kwargs:
            ctx = real()
            monkeypatch.setattr(ctx, "get_ca_certs", lambda *a, **k: [], raising=False)
            return ctx
        return real(*args, **kwargs)

    monkeypatch.setattr(ssl, "create_default_context", fake)
    ctx = creds_mod._build_ssl_context()
    assert ctx.get_ca_certs(), "builder must find a usable CA bundle"


# ── provider profile / picker plumbing ──────────────────────────────────────
def test_fallback_models_attribute_serves_the_live_catalog():
    """The WebUI picker reads the ``fallback_models`` ATTRIBUTE, not fetch_models().

    ``hermes_cli/web_server.py::_registered_provider_models`` never calls
    ``fetch_models()``, so a static tuple here showed only the curated subset in
    the picker while chat could reach every model. Regression guard: the
    attribute must expose the full live catalog and agree with fetch_models().
    """
    import importlib

    plugin = importlib.import_module("__init__")
    profile = plugin.profile

    attr = list(profile.fallback_models)
    fetched = list(profile.fetch_models())
    assert attr == fetched, "picker path and chat path must not disagree"
    # The seed is 13 curated ids; a live catalog is strictly larger.
    assert len(attr) >= len(plugin._FALLBACK_MODELS)
    assert "claude-opus-5" in attr


def test_fallback_models_never_returns_empty_even_when_discovery_fails(monkeypatch):
    """An attribute read on a UI path must degrade, never raise or empty out."""
    import importlib

    import models as models_mod

    plugin = importlib.import_module("__init__")
    monkeypatch.setattr(
        models_mod, "list_models", lambda: (_ for _ in ()).throw(RuntimeError("no auth"))
    )
    got = list(plugin.profile.fallback_models)
    assert got, "must fall back to the curated seed"
    assert "claude-opus-5" in got


# ── proxy binding ───────────────────────────────────────────────────────────
def test_proxy_binds_loopback_only_and_start_is_idempotent():
    proxy = KiroProxy(pinned_port=0)
    port = proxy.start()
    assert proxy.start() == port  # idempotent
    assert proxy._server.server_address[0] == "127.0.0.1"
    assert proxy.base_url() == f"http://127.0.0.1:{port}/v1"
    proxy._server.shutdown()


def test_proxy_404s_unknown_paths():
    proxy = KiroProxy(pinned_port=0)
    port = proxy.start()
    try:
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/nope", timeout=5)
        assert exc.value.code == 404
    finally:
        proxy._server.shutdown()


def test_models_endpoint_served_locally_without_upstream_call():
    proxy = KiroProxy(pinned_port=0)
    port = proxy.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=10) as r:
            data = json.load(r)
        assert data["object"] == "list"
        entry = next(m for m in data["data"] if m["id"] == "claude-opus-5")
        # Hermes reads the context window out of this payload; if these keys go
        # missing a 1M model silently degrades to a generic default.
        assert entry["context_length"] == 1_000_000
        assert entry["max_output_tokens"] == 128_000
    finally:
        proxy._server.shutdown()


def test_lm_studio_probe_path_404s_so_detection_does_not_misfire():
    """Hermes probes /api/v1/models on any loopback URL to sniff for LM Studio.

    Answering it made Hermes parse our OpenAI-schema payload with LM Studio's
    schema, so every context window silently fell back to a generic default.
    """
    proxy = KiroProxy(pinned_port=0)
    port = proxy.start()
    try:
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(
                f"http://127.0.0.1:{port}/api/v1/models", timeout=5
            )
        assert exc.value.code == 404
    finally:
        proxy._server.shutdown()


def test_hermes_reads_real_context_windows_from_the_proxy():
    """End-to-end guard on the window plumbing, using Hermes' own resolver."""
    from agent.model_metadata import _resolve_endpoint_context_length

    proxy = KiroProxy(pinned_port=0)
    url = proxy.base_url()
    try:
        assert _resolve_endpoint_context_length("claude-opus-5", url, "x") == 1_000_000
        assert _resolve_endpoint_context_length("gpt-5.6-sol", url, "x") == 272_000
    finally:
        proxy._server.shutdown()


# ── Credential store resolution and auth health ─────────────────────────────
# These guard the failure that stranded a live install: a token row present with
# a refresh token but NO device-registration row produced a credential with empty
# client_id/client_secret. It looked valid to every caller, could never refresh,
# and the model catalog silently shrank to the curated seed with no error shown.


def _make_store(path, rows: dict):
    """Write a minimal kiro-cli auth_kv store."""
    import sqlite3

    conn = sqlite3.connect(str(path))
    try:
        with conn:
            conn.execute("CREATE TABLE auth_kv (key TEXT PRIMARY KEY, value TEXT)")
            for key, value in rows.items():
                conn.execute(
                    "INSERT INTO auth_kv (key, value) VALUES (?, ?)",
                    (key, json.dumps(value)),
                )
    finally:
        conn.close()


def _token(expires_at="2099-01-01T00:00:00Z", refresh="r-tok"):
    return {
        "access_token": "a-tok",
        "refresh_token": refresh,
        "expires_at": expires_at,
        "region": "us-east-1",
    }


def _registration(secret_expires="2099-01-01T00:00:00Z"):
    return {
        "client_id": "cid",
        "client_secret": "csecret",
        "client_secret_expires_at": secret_expires,
    }


@pytest.fixture
def store(tmp_path, monkeypatch):
    """Point credentials.py at a throwaway store, isolated from the real one."""
    import credentials

    db = tmp_path / "data.sqlite3"
    monkeypatch.setattr(credentials, "_KIRO_CLI_DB", db)
    monkeypatch.setattr(credentials, "_WRITE_LOCK_PATH", tmp_path / ".lock")
    # Never let a real IDE token leak into these assertions.
    monkeypatch.setattr(credentials, "_IDE_TOKEN_PATH", tmp_path / "absent.json")
    monkeypatch.setattr(credentials, "_cached", None, raising=False)
    monkeypatch.setattr(credentials, "_auth_error", None, raising=False)
    return db


def test_credential_without_registration_is_not_refreshable(store):
    """The exact live failure: token present, registration row missing."""
    import credentials

    _make_store(store, {"kirocli:odic:token": _token()})
    creds = credentials._from_kiro_cli()

    assert creds is not None, "an unexpired token is still usable"
    assert not creds.refreshable, "no client registration means refresh is impossible"
    assert "cannot be refreshed" in (creds.auth_warning() or "")


def test_registration_present_is_refreshable(store):
    import credentials

    _make_store(
        store,
        {
            "kirocli:odic:token": _token(),
            "kirocli:odic:device-registration": _registration(),
        },
    )
    creds = credentials._from_kiro_cli()

    assert creds.refreshable
    assert creds.client_id == "cid"
    assert creds.auth_warning() is None


def test_falls_back_to_legacy_key_prefix(store):
    """An install carrying only the older prefix still resolves."""
    import credentials

    _make_store(
        store,
        {
            "codewhisperer:odic:token": _token(),
            "codewhisperer:odic:device-registration": _registration(),
        },
    )
    creds = credentials._from_kiro_cli()

    assert creds is not None
    assert creds.refreshable
    assert credentials._resolved_token_key() == "codewhisperer:odic:token"


def test_refreshable_prefix_wins_over_unrefreshable_one(store):
    """Both prefixes present: pick the pair that can actually refresh.

    Pairing a token with another prefix's registration yields invalid_grant, so
    the token and registration must come from the SAME prefix.
    """
    import credentials

    _make_store(
        store,
        {
            "kirocli:odic:token": _token(refresh="new-tok"),
            "codewhisperer:odic:token": _token(refresh="old-tok"),
            "codewhisperer:odic:device-registration": _registration(),
        },
    )
    creds = credentials._from_kiro_cli()

    assert creds.refreshable
    assert creds.refresh_token == "old-tok", "must keep the pair that has a registration"
    assert credentials._resolved_token_key() == "codewhisperer:odic:token"


def test_write_back_targets_the_resolved_prefix(store):
    """A refreshed token must land in the row the next read resolves."""
    import sqlite3

    import credentials

    _make_store(
        store,
        {
            "codewhisperer:odic:token": _token(),
            "codewhisperer:odic:device-registration": _registration(),
        },
    )
    creds = credentials._from_kiro_cli()
    creds.access_token = "rotated"
    credentials._write_back_kiro_cli(creds)

    conn = sqlite3.connect(str(store))
    try:
        raw = conn.execute(
            "SELECT value FROM auth_kv WHERE key = 'codewhisperer:odic:token'"
        ).fetchone()[0]
    finally:
        conn.close()
    assert json.loads(raw)["access_token"] == "rotated"


def test_write_back_preserves_identity_fields(store):
    """Only token fields are touched: start_url/scopes belong to the user."""
    import sqlite3

    import credentials

    row = _token()
    row["start_url"] = "https://example.awsapps.com/start"
    row["scopes"] = ["codewhisperer:completions"]
    _make_store(
        store,
        {
            "kirocli:odic:token": row,
            "kirocli:odic:device-registration": _registration(),
        },
    )
    creds = credentials._from_kiro_cli()
    creds.access_token = "rotated"
    credentials._write_back_kiro_cli(creds)

    conn = sqlite3.connect(str(store))
    try:
        raw = conn.execute(
            "SELECT value FROM auth_kv WHERE key = 'kirocli:odic:token'"
        ).fetchone()[0]
    finally:
        conn.close()
    saved = json.loads(raw)
    assert saved["start_url"] == "https://example.awsapps.com/start"
    assert saved["scopes"] == ["codewhisperer:completions"]


def test_expiring_registration_warns_before_it_breaks(store):
    """Warn while refresh still works, so login happens before the outage."""
    import time as _time

    import credentials

    soon = datetime.fromtimestamp(_time.time() + 3 * 86400, timezone.utc)
    _make_store(
        store,
        {
            "kirocli:odic:token": _token(),
            "kirocli:odic:device-registration": _registration(
                secret_expires=soon.isoformat().replace("+00:00", "Z")
            ),
        },
    )
    creds = credentials._from_kiro_cli()

    assert creds.refreshable, "still refreshable — this is a warning, not a failure"
    warning = creds.auth_warning() or ""
    assert "registration expires in" in warning.lower()


def test_unrefreshable_credential_reports_auth_error(store):
    """get_credentials records a warning callers can surface without raising."""
    import credentials

    _make_store(store, {"kirocli:odic:token": _token()})
    creds = credentials.get_credentials()

    assert creds.access_token == "a-tok"
    assert "cannot be refreshed" in (credentials.auth_error() or "")


def test_auth_status_reports_missing_credentials(store):
    """No store at all is an auth error, not an empty success."""
    import credentials

    status = credentials.auth_status()

    assert status["ok"] is False
    assert "kiro-cli login" in status["error"]


def test_catalog_fallback_is_logged_loudly(store, monkeypatch, caplog):
    """A silent fallback is the bug: it reads as a working provider."""
    import logging

    import models

    monkeypatch.setattr(models, "_cache", None, raising=False)
    monkeypatch.setattr(models, "_cache_time", 0.0, raising=False)
    monkeypatch.setattr(
        models, "list_catalog_models", lambda: (_ for _ in ()).throw(RuntimeError("no auth"))
    )

    with caplog.at_level(logging.WARNING):
        catalog = models.get_catalog(force=True)

    assert set(catalog) == set(models._fallback_catalog()), "still degrades, but visibly"
    assert any(
        "live model catalog unavailable" in r.getMessage()
        for r in caplog.records
        if r.levelno >= logging.WARNING
    ), "fallback must warn, not debug"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
