"""Kiro provider for Hermes — Claude, GPT and open models via AWS Builder ID.

Registers a ``kiro`` provider that reaches the Kiro API (AWS CodeWhisperer / Q)
through the translating loopback proxy in ``proxy.py``.

What this gives you
-------------------
21 models on one provider, at no marginal cost beyond an existing Kiro
entitlement, including ``claude-opus-5``, ``claude-sonnet-5`` and the
``gpt-5.6`` family. Windows go to 1M for the Claude 5 / 4.6+ tier.

Why a proxy, not a config entry
-------------------------------
Kiro is non-OpenAI in all three layers that matter: hourly-expiring OIDC bearer
auth refreshed from a store shared with ``kiro-cli``, a nested
``conversationState`` request body with no ``system`` role, and a binary
``application/vnd.amazon.eventstream`` response. ``proxy.py`` terminates the
OpenAI protocol locally and translates both directions; see its docstring.

Verified live 2026-08-11 (us-east-1)
------------------------------------
* Token refresh from an already-expired token via AWS OIDC, written back to the
  kiro-cli store so both clients stay on one token.
* ``List-Available-Models`` -> 21 models with real token limits and effort
  schemas. Note it is a **GET** with query params; as a POST it returns 200 with
  an empty catalog, which fails silently.
* Streaming, non-streaming, streamed tool calls, and a full tool-result round
  trip through the ``openai`` client.
* ``reasoning_effort`` on both schema shapes: ``reasoning.effort`` (GPT) and
  ``output_config.effort`` + ``thinking`` (Claude).

Model ids keep Kiro's dotted spelling (``claude-opus-4.8``). The dashed form used
by pi-provider-kiro is accepted as an alias.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

from providers import register_provider
from providers.base import ProviderProfile

logger = logging.getLogger(__name__)

# This plugin directory is not an importable package under a stable name, so put
# it on sys.path and import the sibling modules directly.
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

try:
    PROXY_PORT = int(os.environ.get("HERMES_KIRO_PROXY_PORT") or 8795)
except ValueError:
    PROXY_PORT = 8795

# Curated picker list. The proxy's /v1/models returns the live catalog, so this
# only matters when discovery fails.
_FALLBACK_MODELS = (
    "claude-opus-5",
    "claude-sonnet-5",
    "claude-opus-4.8",
    "claude-opus-4.7",
    "claude-sonnet-4.6",
    "gpt-5.6-sol",
    "gpt-5.6-luna",
    "gpt-5.6-terra",
    "claude-sonnet-4.5",
    "claude-haiku-4.5",
    "qwen3-coder-next",
    "glm-5",
    "auto",
)

_PROXY = None
try:
    from proxy import KiroProxy  # type: ignore[import-not-found]

    _PROXY = KiroProxy(pinned_port=PROXY_PORT)
except Exception:  # pragma: no cover - defensive
    logger.warning("kiro: proxy module failed to load", exc_info=True)


class KiroProfile(ProviderProfile):
    """Kiro API via the local translating proxy.

    ``fallback_models`` is a live property rather than a static tuple. Hermes has
    two catalog paths and they do not agree:

    * chat / CLI model resolution calls ``fetch_models()`` (live, 21 models)
    * the WebUI model picker reads the ``fallback_models`` **attribute** directly
      (``hermes_cli/web_server.py`` ``_registered_provider_models``), and never
      calls ``fetch_models()``

    So a static tuple made the picker show only the curated subset while chat
    could reach every model — a model you are entitled to was usable by
    ``-m <id>`` but absent from the UI. Serving the live catalog through the
    attribute fixes the picker without patching the upstream checkout (which is a
    git clone: any edit there is lost on the next pull).

    The curated tuple is retained as the seed and is still what callers get when
    discovery fails, so an expired login degrades to a sane list instead of an
    empty picker.
    """

    @property
    def fallback_models(self) -> tuple:
        """Live catalog, falling back to the curated seed.

        Must never raise: this is an attribute read on UI and startup paths.
        """
        try:
            from models import list_models  # type: ignore[import-not-found]

            found = tuple(list_models())
            if found:
                return found
        except Exception:
            logger.debug("kiro: live catalog unavailable for picker", exc_info=True)
        return tuple(getattr(self, "_seed_models", ()) or _FALLBACK_MODELS)

    @fallback_models.setter
    def fallback_models(self, value) -> None:
        # The dataclass __init__ assigns the seed here.
        self._seed_models = tuple(value or ())

    def auth_status(self) -> dict:
        """Live auth health, read from the kiro-cli token store.

        Hermes' generic key check only proves a credential exists, and Kiro's
        lives in kiro-cli's own SQLite store. An expired login therefore looked
        fully configured while the model catalog silently shrank to the curated
        seed. The WebUI reads the ``error`` field here and shows it on the
        provider row.

        Must never raise: this runs while the Settings payload is built.
        """
        try:
            from credentials import auth_status as _status  # type: ignore[import-not-found]

            return _status()
        except Exception:
            logger.debug("kiro: auth status unavailable", exc_info=True)
            return {}

    def fetch_models(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 8.0,
    ) -> list[str] | None:
        """Live catalog from the authenticated management endpoint.

        Never raises and never returns an empty list: provider discovery runs on
        startup paths (including the web server), so a transient auth failure
        must degrade to the curated list rather than showing an empty picker.
        """
        return list(self.fallback_models)


def _resolve_base_url() -> str:
    """Start the proxy and return its base URL.

    A failure must not raise: provider discovery runs in the web server process
    too, so an exception here would break startup. The placeholder URL fails
    later with a clear connection error instead.
    """
    if _PROXY is not None:
        try:
            return _PROXY.base_url()
        except Exception:
            logger.warning("kiro: could not start the translating proxy", exc_info=True)
    return f"http://127.0.0.1:{PROXY_PORT}/v1"


profile = KiroProfile(
    name="kiro",
    display_name="Kiro",
    description="Kiro API (AWS CodeWhisperer/Q) — Claude 5, GPT-5.6, 21 models",
    signup_url="https://kiro.dev",
    api_mode="chat_completions",
    # The proxy holds the real OIDC credential and refreshes it per request, so
    # no key reaches Hermes. auth_type stays api_key because the transport still
    # attaches a (placeholder) bearer; env_vars is empty so setup never prompts.
    auth_type="api_key",
    env_vars=(),
    base_url=_resolve_base_url(),
    hostname="runtime.us-east-1.kiro.dev",
    supports_health_check=True,  # the proxy answers GET /v1/models itself
    supports_vision=True,  # Kiro accepts images on userInputMessage
    supports_prompt_cache_key=False,  # not a field Kiro's schema accepts
    fallback_models=_FALLBACK_MODELS,
    default_aux_model="claude-haiku-4.5",  # cheap tier for titles/compression
)

register_provider(profile)
logger.debug("kiro: registered provider at %s", profile.base_url)
