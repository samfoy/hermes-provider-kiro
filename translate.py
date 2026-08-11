"""Translate between OpenAI Chat Completions and Kiro's ``conversationState``.

Kiro does not accept a flat message list. It wants a conversation split into
``history`` plus a single ``currentMessage``, where a "message" is either a
``userInputMessage`` or an ``assistantResponseMessage``, and tool traffic is
carried *inside* those messages rather than as separate roles:

* an assistant tool call  -> ``assistantResponseMessage.toolUses[]``
* a tool result           -> ``userInputMessage.userInputMessageContext.toolResults[]``

Two service-enforced constraints drive most of the code here, both confirmed by
live 400 responses:

1. ``userInputMessage.content`` must be non-empty, even when the real payload is
   a tool result or an image. An empty string returns
   ``Improperly formed request`` / ``REQUEST_BODY_INVALID``.
2. History must alternate user -> assistant. Consecutive same-role entries are
   merged rather than padded with synthetic turns, so no fake text is ever
   attributed to the user or the model.

There is no ``system`` role. The system prompt is prepended to the first user
message, which is what kiro-cli itself does.
"""

from __future__ import annotations

import json
from typing import Any

# Kiro rejects an empty ``content``; used when a turn carries only tool results
# or images.
EMPTY_CONTENT_PLACEHOLDER = "Please proceed with the task."
TOOL_RESULT_PLACEHOLDER = "Tool results provided."

# Tool results are truncated so one enormous result cannot blow the request past
# the model's input ceiling. Matches pi-provider-kiro's limit.
TOOL_RESULT_LIMIT = 250_000

_IMAGE_PREFIX = "data:"


def _truncate(text: str, limit: int = TOOL_RESULT_LIMIT) -> str:
    """Middle-out truncation: keeps the head and tail, which carry the signal."""
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n... [TRUNCATED] ...\n{text[-half:]}"


def _sanitize_surrogates(text: str) -> str:
    """Drop unpaired surrogates, which json.dumps cannot encode.

    Paired surrogates (real emoji) survive: encode with ``surrogatepass`` then
    decode with ``replace`` so only the broken halves are lost.
    """
    try:
        text.encode("utf-8")
        return text
    except UnicodeEncodeError:
        return text.encode("utf-8", "replace").decode("utf-8", "replace")


def _content_to_text(content: Any) -> tuple[str, list[dict]]:
    """Flatten OpenAI message content into ``(text, images)``.

    Accepts both the plain-string form and the multipart list form.
    """
    if content is None:
        return "", []
    if isinstance(content, str):
        return content, []

    parts: list[str] = []
    images: list[dict] = []
    if isinstance(content, list):
        for part in content:
            if not isinstance(part, dict):
                continue
            ptype = part.get("type")
            if ptype == "text":
                parts.append(part.get("text") or "")
            elif ptype == "image_url":
                url = (part.get("image_url") or {}).get("url", "")
                if url.startswith(_IMAGE_PREFIX) and "base64," in url:
                    meta, _, b64 = url.partition("base64,")
                    fmt = "png"
                    if meta.startswith("data:image/"):
                        fmt = meta[len("data:image/") :].split(";")[0] or "png"
                    # Kiro names it "jpeg", never "jpg".
                    if fmt == "jpg":
                        fmt = "jpeg"
                    images.append({"format": fmt, "source": {"bytes": b64}})
    return "".join(parts), images


def convert_tools(tools: list[dict] | None) -> list[dict]:
    """OpenAI ``tools[]`` -> Kiro ``toolSpecification[]``."""
    if not tools:
        return []
    out = []
    for tool in tools:
        fn = tool.get("function") or {}
        name = fn.get("name")
        if not name:
            continue
        schema = fn.get("parameters") or {"type": "object", "properties": {}}
        out.append(
            {
                "toolSpecification": {
                    "name": name,
                    "description": fn.get("description") or name,
                    "inputSchema": {"json": schema},
                }
            }
        )
    return out


def add_placeholder_tools(tools: list[dict], history: list[dict]) -> list[dict]:
    """Synthesize specs for tools referenced in history but absent from ``tools``.

    Kiro rejects the whole request (400 ``Improperly formed request``) when
    history contains a ``toolUse`` whose name has no matching specification. That
    happens on any request that inherits a tool-using conversation but declares
    no tools of its own — for example a title-generation or summarization call
    made mid-session. Declaring a stub keeps the history legal.
    """
    known = {
        spec["toolSpecification"]["name"]
        for spec in tools
        if "toolSpecification" in spec
    }
    referenced: list[str] = []
    for entry in history:
        arm = entry.get("assistantResponseMessage")
        if not arm:
            continue
        for use in arm.get("toolUses") or []:
            name = use.get("name")
            if name and name not in known and name not in referenced:
                referenced.append(name)

    result = list(tools)
    for name in referenced:
        result.append(
            {
                "toolSpecification": {
                    "name": name,
                    "description": f"{name} (referenced in conversation history)",
                    "inputSchema": {"json": {"type": "object", "properties": {}}},
                }
            }
        )
    return result


def _new_user_entry(content: str, model_id: str, images: list[dict]) -> dict:
    msg: dict[str, Any] = {
        "content": _sanitize_surrogates(content),
        "modelId": model_id,
        "origin": "KIRO_CLI",
    }
    if images:
        msg["images"] = images
    return {"userInputMessage": msg}


def _append_user(history: list[dict], content: str, model_id: str, images: list[dict]) -> None:
    """Append a user entry, merging into the previous one to keep alternation."""
    prev = history[-1].get("userInputMessage") if history else None
    if prev is not None:
        prev["content"] = _sanitize_surrogates(
            f"{prev['content']}\n\n{content}" if prev["content"] else content
        )
        if images:
            prev["images"] = (prev.get("images") or []) + images
        return
    history.append(_new_user_entry(content, model_id, images))


def _append_assistant(history: list[dict], content: str, tool_uses: list[dict]) -> None:
    """Append an assistant entry, merging into the previous one if adjacent."""
    if not content and not tool_uses:
        return
    prev = history[-1].get("assistantResponseMessage") if history else None
    if prev is not None:
        if content:
            prev["content"] = f"{prev['content']}\n\n{content}" if prev["content"] else content
        if tool_uses:
            prev["toolUses"] = (prev.get("toolUses") or []) + tool_uses
        return
    entry: dict[str, Any] = {"content": _sanitize_surrogates(content)}
    if tool_uses:
        entry["toolUses"] = tool_uses
    history.append({"assistantResponseMessage": entry})


def _attach_tool_results(
    history: list[dict], results: list[dict], model_id: str, images: list[dict]
) -> None:
    """Attach tool results to a user entry, as Kiro requires.

    Tool results ride inside ``userInputMessage.userInputMessageContext``. When
    the previous history entry is already a user message, merge into it so
    alternation holds.
    """
    prev = history[-1].get("userInputMessage") if history else None
    if prev is not None:
        ctx = prev.setdefault("userInputMessageContext", {})
        ctx["toolResults"] = (ctx.get("toolResults") or []) + results
        if images:
            prev["images"] = (prev.get("images") or []) + images
        return
    entry = _new_user_entry(TOOL_RESULT_PLACEHOLDER, model_id, images)
    entry["userInputMessage"]["userInputMessageContext"] = {"toolResults": results}
    history.append(entry)


def _tool_result_block(msg: dict) -> tuple[dict, list[dict]]:
    text, images = _content_to_text(msg.get("content"))
    block = {
        "content": [{"text": _truncate(text) or "(no output)"}],
        "status": "error" if msg.get("is_error") else "success",
        "toolUseId": msg.get("tool_call_id") or "",
    }
    return block, images


def build_kiro_request(
    payload: dict,
    model_id: str,
    conversation_id: str,
    effort: dict | None = None,
) -> dict:
    """Build a full Kiro ``generateAssistantResponse`` body from an OpenAI request.

    ``payload`` is a Chat Completions body. ``model_id`` is the Kiro-side model id
    (e.g. ``claude-opus-5``), which differs from the id Hermes sends when the
    provider prefixes it.
    """
    messages: list[dict] = list(payload.get("messages") or [])

    # System messages become a prefix on the first user message: Kiro has no
    # system role.
    system_chunks: list[str] = []
    convo: list[dict] = []
    for msg in messages:
        if msg.get("role") == "system":
            text, _ = _content_to_text(msg.get("content"))
            if text:
                system_chunks.append(text)
        else:
            convo.append(msg)
    system_prompt = "\n\n".join(system_chunks)

    # ── Split off the current turn ──────────────────────────────────────────
    # The current message is the trailing user/tool run. Walk back over trailing
    # tool results, and include the assistant tool-call message they answer so
    # the pairing stays inside one request.
    idx = len(convo)
    while idx > 0 and convo[idx - 1].get("role") == "tool":
        idx -= 1
    if idx > 0 and convo[idx - 1].get("role") == "assistant" and convo[idx - 1].get("tool_calls"):
        idx -= 1
    elif idx == len(convo) and idx > 0 and convo[idx - 1].get("role") == "user":
        idx -= 1

    history_msgs = convo[:idx]
    current_msgs = convo[idx:]

    # ── History ─────────────────────────────────────────────────────────────
    history: list[dict] = []
    system_used = False
    for msg in history_msgs:
        role = msg.get("role")
        if role == "user":
            text, images = _content_to_text(msg.get("content"))
            if system_prompt and not system_used:
                text = f"{system_prompt}\n\n{text}" if text else system_prompt
                system_used = True
            _append_user(history, text or EMPTY_CONTENT_PLACEHOLDER, model_id, images)
        elif role == "assistant":
            text, _ = _content_to_text(msg.get("content"))
            tool_uses = []
            for call in msg.get("tool_calls") or []:
                fn = call.get("function") or {}
                raw = fn.get("arguments")
                if isinstance(raw, str):
                    try:
                        args = json.loads(raw) if raw.strip() else {}
                    except ValueError:
                        args = {}
                else:
                    args = raw or {}
                tool_uses.append(
                    {
                        "name": fn.get("name") or "",
                        "toolUseId": call.get("id") or "",
                        "input": args,
                    }
                )
            _append_assistant(history, text, tool_uses)
        elif role == "tool":
            block, images = _tool_result_block(msg)
            _attach_tool_results(history, [block], model_id, images)

    # ── Current turn ────────────────────────────────────────────────────────
    current_text = ""
    current_images: list[dict] = []
    current_results: list[dict] = []

    for msg in current_msgs:
        role = msg.get("role")
        if role == "user":
            text, images = _content_to_text(msg.get("content"))
            current_text = f"{current_text}\n\n{text}" if current_text else text
            current_images += images
        elif role == "assistant":
            # A trailing assistant tool-call message belongs in history: the
            # current message is the user-side reply carrying its results.
            text, _ = _content_to_text(msg.get("content"))
            tool_uses = []
            for call in msg.get("tool_calls") or []:
                fn = call.get("function") or {}
                raw = fn.get("arguments")
                if isinstance(raw, str):
                    try:
                        args = json.loads(raw) if raw.strip() else {}
                    except ValueError:
                        args = {}
                else:
                    args = raw or {}
                tool_uses.append(
                    {
                        "name": fn.get("name") or "",
                        "toolUseId": call.get("id") or "",
                        "input": args,
                    }
                )
            _append_assistant(history, text, tool_uses)
        elif role == "tool":
            block, images = _tool_result_block(msg)
            current_results.append(block)
            current_images += images

    if not current_text:
        current_text = (
            TOOL_RESULT_PLACEHOLDER if current_results else EMPTY_CONTENT_PLACEHOLDER
        )
    if system_prompt and not system_used:
        current_text = f"{system_prompt}\n\n{current_text}"

    # ── Tools ───────────────────────────────────────────────────────────────
    tools = convert_tools(payload.get("tools"))
    if history:
        tools = add_placeholder_tools(tools, history)

    user_msg: dict[str, Any] = {
        "content": _sanitize_surrogates(current_text),
        "modelId": model_id,
        "origin": "KIRO_CLI",
    }
    if current_images:
        user_msg["images"] = current_images
    ctx: dict[str, Any] = {}
    if current_results:
        ctx["toolResults"] = current_results
    if tools:
        ctx["tools"] = tools
    if ctx:
        user_msg["userInputMessageContext"] = ctx

    state: dict[str, Any] = {
        "chatTriggerType": "MANUAL",
        "agentTaskType": "vibe",
        "conversationId": conversation_id,
        "currentMessage": {"userInputMessage": user_msg},
    }
    if history:
        state["history"] = history

    request: dict[str, Any] = {"conversationState": state, "agentMode": "vibe"}
    if effort:
        request["additionalModelRequestFields"] = effort
    return request
