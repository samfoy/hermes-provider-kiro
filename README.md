# Kiro provider for Hermes

Kiro (AWS CodeWhisperer / Q) as a first-class Hermes provider: **21 models on one
entitlement**, including `claude-opus-5`, `claude-sonnet-5` and the `gpt-5.6`
family, with 1M context on the Claude 5 / 4.6+ tier.

There is no upstream Hermes Kiro provider — `mikeyobrien/pi-provider-kiro` is a
**pi** extension, and his Hermes repos (`hermes-agent`, `hermes-webui`,
`hermes-android`) contain no Kiro code. This plugin is the Hermes equivalent,
built from that extension's verified protocol knowledge.

## Requirements

* [Hermes Agent](https://hermes-agent.nousresearch.com/docs)
* A Kiro entitlement, plus either [`kiro-cli`](https://kiro.dev) or the Kiro IDE
  logged in at least once (AWS Builder ID, IAM Identity Center, Google or GitHub)
* Python 3.10+ — standard library only, no dependencies

## Install

```sh
git clone https://github.com/samfoy/hermes-provider-kiro.git \
  ~/.hermes/plugins/model-providers/kiro

# --provider needs a providers: entry as well as the registered profile
hermes config set providers.kiro.name      "Kiro"
hermes config set providers.kiro.base_url  "http://127.0.0.1:8795/v1"
hermes config set providers.kiro.transport "chat_completions"
hermes config set providers.kiro.api_key   "kiro-proxy-local"
```

The `api_key` is a placeholder: the real credential never leaves the local proxy.
Verify with `hermes -z "Reply with exactly: OK" --provider kiro -m claude-sonnet-4.5`.

## Usage

```sh
hermes --provider kiro -m claude-opus-5
hermes --provider kiro -m gpt-5.6-sol
hermes -z "hello" --provider kiro -m claude-sonnet-4.5
```

Model ids keep Kiro's dotted spelling (`claude-opus-4.8`). The dashed form used
by pi-provider-kiro (`claude-opus-4-8`) and a `kiro/` prefix are accepted as
aliases.

## Auth — nothing to configure

The token is read from whichever store is already fresh, then refreshed via AWS
OIDC when expired:

1. `~/.local/share/kiro-cli/data.sqlite3` → `auth_kv` / `kirocli:odic:token`
2. `~/.aws/sso/cache/kiro-auth-token.json` (Kiro IDE)

A refreshed token is written **back** to the kiro-cli store, so Hermes and
`kiro-cli` stay on one token instead of invalidating each other. If both stores
are unusable, run `kiro-cli login`.

## Architecture

Kiro is not OpenAI-compatible in any layer, so a config entry cannot reach it:

| Layer | Kiro | Handled by |
|---|---|---|
| Auth | OIDC bearer, expires hourly, shared with kiro-cli | `credentials.py` |
| Request | nested `conversationState`, no `system` role, tools inside messages | `translate.py` |
| Response | binary `application/vnd.amazon.eventstream` | `eventstream.py` |
| Catalog | authenticated management endpoint | `models.py` |

`proxy.py` terminates OpenAI Chat Completions on `127.0.0.1:8795` and translates
both directions. It binds loopback only, with no bind-address option: the
listener is an unauthenticated path to your Kiro entitlement.

```
Hermes ──OpenAI/SSE──> 127.0.0.1:8795 ──Kiro JSON + eventstream──> runtime.us-east-1.kiro.dev
```

| File | Role |
|---|---|
| `__init__.py` | registers the `kiro` ProviderProfile |
| `credentials.py` | token discovery, OIDC refresh, write-back, profile ARN |
| `eventstream.py` | incremental AWS event-stream frame decoder |
| `translate.py` | OpenAI messages ↔ Kiro `conversationState` |
| `models.py` | live catalog, id aliases, reasoning effort |
| `proxy.py` | loopback HTTP server and stream translation |
| `test_kiro.py` | 28 hermetic tests (no credentials, no network) |

## Verified live (2026-08-11, us-east-1)

* Refresh of an already-expired token, written back to the kiro-cli store.
* Catalog: 21 models with real token limits and effort schemas.
* Streaming, non-streaming, streamed tool calls, full tool-result round trip.
* Real Hermes turns on `claude-sonnet-4.5`, `claude-opus-5`, `gpt-5.6-sol`,
  including tool calling inside the agent loop.
* `reasoning_effort` on both schema shapes.
* Default provider unaffected.

## Model list and ordering

The catalog comes from the authenticated management endpoint, so the picker shows
exactly what **your** account is entitled to — including preview and
account-specific models that are not named anywhere in this source tree.

Ordering is capability-derived, not a hardcoded whitelist. Models this repo names
explicitly use a curated rank; anything else is placed by family, context window
and max output, so an entitled 1M-context Claude preview sorts next to the other
1M Claude models instead of at the bottom of the list. The same applies to
reasoning effort: it is read from each model's live schema, with a
family-and-capability fallback when discovery is unavailable.

Practical effect: when Kiro adds a model, or your account gains one, it appears
in the right place with the right window and the right effort control, with no
change to this plugin.

## Context windows

Windows come from the live catalog and are published in the proxy's
`/v1/models`, because Hermes reads the window from that payload.

**GPT-5.6 on Kiro is 272K, not 1M.** Measured four ways:

* the catalog's own description: `"GPT 5.6 Sol with 272k context window"`
* `contextUsagePercentage` on 47,057 measured tokens → 17.9% (≈263K);
  on 141,169 tokens → 52.5% (≈269K)
* a 376,465-token prompt reports 100%, i.e. it clamped
* `kiro-cli` 2.17.0 itself, same context across models: sonnet-4.5 (200K
  baseline) 29.3%, gpt-5.6-sol 21.6% → ≈271K, opus-5 5.9% → ≈1M

If you need GPT-5.6 with a ~1M window, it is served that way by other
providers — not by Kiro. Kiro's strength here is the Claude 5 tier
(`claude-opus-5` / `claude-sonnet-5` at 1M).

An oversized prompt still returns HTTP 200 — Kiro truncates silently rather than
rejecting, so a 200 is not evidence the whole prompt was read.

## Gotchas found the hard way

* **`List-Available-Models` is a GET with query params.** As a POST it returns
  HTTP 200 with an *empty* catalog — a silent failure.
* **Do not answer `/api/v1/models`.** Hermes probes that path on any loopback
  base_url to sniff for LM Studio. Answering it made Hermes parse our
  OpenAI-schema payload with LM Studio's schema, so every context window
  silently fell back to a generic default. The route matches exactly and 404s
  that path on purpose.
* **`userInputMessage.content` must be non-empty**, even for a tool-result or
  image-only turn, or Kiro 400s `REQUEST_BODY_INVALID`.
* **Tools referenced in history need a spec in the request**, or the whole
  request 400s. Stubs are synthesized for tools the caller no longer declares —
  this is what breaks mid-session title generation otherwise.
* **Effort fields differ by family and are strict:** `reasoning.effort` for GPT,
  `output_config.effort` + `thinking` for Claude, and the schema sets
  `additionalProperties: false`, so an unsupported field is a 400. Models with a
  `null` schema get no effort field at all.

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `HERMES_KIRO_PROXY_PORT` | `8795` | proxy port (ephemeral fallback if taken) |

## Tests

```sh
~/.hermes/hermes-agent/venv/bin/python -m pytest \
  ~/.hermes/plugins/model-providers/kiro/test_kiro.py -q
```

## Credits

Protocol knowledge (auth stores, `conversationState` shape, event vocabulary,
effort schemas) was derived from
[`mikeyobrien/pi-provider-kiro`](https://github.com/mikeyobrien/pi-provider-kiro),
the pi extension this port follows. The Python implementation, the OpenAI
translation layer and the tests are original.

Not affiliated with Amazon or AWS. Kiro is an AWS product; using it through this
plugin is subject to your own Kiro terms and entitlement.

## License

MIT — see [LICENSE](LICENSE).

## Not implemented

Kiro advertises prompt caching (4 checkpoints/request) and `agentTaskType`
variants. Neither is wired: caching needs explicit cache-point blocks in the
request body, which this proxy does not emit yet.
