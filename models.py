"""Kiro model catalog: live discovery with a curated fallback.

The authenticated management endpoint ``List-Available-Models`` returns the real
per-profile catalog including token limits and the effort schema, so it is the
source of truth. Verified live 2026-08-11 (us-east-1, 21 models).

A curated fallback exists because the picker must still work when the management
call fails (expired login, network, or a 403 mid-rotation). The fallback carries
only ids and windows — never invented capabilities.

Model ids are exposed to Hermes **unchanged** from the Kiro catalog
(``claude-opus-5``, ``gpt-5.6-sol``). No prefix is added: Hermes matches models
by substring in places like vision detection, and a prefixed id would defeat the
Anthropic/GPT family heuristics for no benefit.

One naming trap: Kiro ids use dots (``claude-opus-4.8``, ``gpt-5.6-sol``) while
pi's provider exposes dashes (``claude-opus-4-8``). We keep Kiro's dotted form,
so ``-m claude-opus-4.8`` is what the user types, and accept the dashed spelling
as an alias in ``resolve_model_id`` so muscle memory from pi still works.
"""

from __future__ import annotations

import logging
import re
import time

from credentials import list_catalog_models

logger = logging.getLogger(__name__)

# ── Curated fallback ────────────────────────────────────────────────────────
# (id, context_window, max_output). Verified against the live catalog.
#
# GPT-5.6 on Kiro is 272K, even though the same model family is served with a
# ~1M window elsewhere. Measured 2026-08-11, three independent ways:
#   * the catalog's own description string — "GPT 5.6 Sol with 272k context window"
#   * contextUsagePercentage on a measured 47,057-token prompt -> 17.864%
#     (implies ~263K) and on 141,169 tokens -> 52.464% (implies ~269K)
#   * a 376,465-token prompt reports 100% rather than ~38%, i.e. it clamped
# A large prompt still returns HTTP 200, so oversized input is silently
# truncated rather than rejected — do not read a 200 as proof of the window.
# ``gpt-5.6-sol-1m`` / ``gpt-5.6`` return 400 INVALID_MODEL_ID, so no 1M variant
# is served here. This list is only the offline fallback: the live catalog drives
# real values, so a future Kiro increase is picked up with no code change.
_FALLBACK: tuple[tuple[str, int, int], ...] = (
    ("claude-opus-5", 1_000_000, 128_000),
    ("claude-sonnet-5", 1_000_000, 64_000),
    ("claude-opus-4.8", 1_000_000, 128_000),
    ("claude-opus-4.7", 1_000_000, 128_000),
    ("claude-sonnet-4.6", 1_000_000, 64_000),
    ("gpt-5.6-sol", 272_000, 128_000),
    ("gpt-5.6-luna", 272_000, 128_000),
    ("gpt-5.6-terra", 272_000, 128_000),
    ("claude-sonnet-4.5", 200_000, 64_000),
    ("claude-haiku-4.5", 200_000, 64_000),
    ("qwen3-coder-next", 256_000, 64_000),
    ("glm-5", 200_000, 64_000),
    ("minimax-m2.5", 196_000, 64_000),
    ("deepseek-3.2", 164_000, 64_000),
    ("auto", 1_000_000, 64_000),
)

# Picker order: most capable first. Claude 5 > Claude 4.x > GPT > the rest.
#
# Only publicly-announced models are listed by name. Anything the catalog serves
# that is absent here — internal previews, new releases, account-specific
# entitlements — is ranked by ``_derived_rank`` from its live capability instead
# of being dumped at the end. That keeps unannounced model names out of this
# source file while still sorting them correctly for whoever is entitled to them.
_RANK = {
    "claude-opus-5": 0,
    "claude-sonnet-5": 1,
    "claude-opus-4.8": 2,
    "claude-opus-4.7": 3,
    "claude-sonnet-4.6": 5,
    "claude-opus-4.6": 6,
    "gpt-5.6-sol": 7,
    "gpt-5.6-luna": 8,
    "gpt-5.6-terra": 9,
    "claude-sonnet-4.5": 10,
    "claude-opus-4.5": 11,
    "claude-haiku-4.5": 12,
    "qwen3-coder-next": 13,
    "glm-5": 14,
    "minimax-m2.5": 15,
    "minimax-m2.1": 16,
    "deepseek-3.2": 17,
    "claude-sonnet-4": 18,
    "auto": 19,
}

_CACHE_TTL = 3600.0
_cache: dict[str, "ModelInfo"] | None = None
_cache_time = 0.0


class ModelInfo:
    __slots__ = ("model_id", "context_window", "max_output", "effort_field", "effort_values")

    def __init__(
        self,
        model_id: str,
        context_window: int,
        max_output: int,
        effort_field: str = "",
        effort_values: tuple[str, ...] = (),
    ) -> None:
        self.model_id = model_id
        self.context_window = context_window
        self.max_output = max_output
        # "reasoning" for GPT, "output_config" for Claude, "" when unsupported.
        self.effort_field = effort_field
        self.effort_values = effort_values

    def __repr__(self) -> str:  # pragma: no cover
        return f"ModelInfo({self.model_id}, ctx={self.context_window})"


def _derive_effort(schema: object) -> tuple[str, tuple[str, ...]]:
    """Read the effort field and its enum out of the catalog's JSON schema.

    Live shapes (2026-08-11): Claude exposes ``output_config.effort``
    (low..max), GPT exposes ``reasoning.effort`` (none..max). Older models
    return ``null`` and support neither.
    """
    if not isinstance(schema, dict):
        return "", ()
    props = schema.get("properties")
    if not isinstance(props, dict):
        return "", ()
    for field in ("reasoning", "output_config"):
        spec = props.get(field)
        if not isinstance(spec, dict):
            continue
        inner = spec.get("properties")
        if not isinstance(inner, dict):
            continue
        effort = inner.get("effort")
        if not isinstance(effort, dict):
            continue
        values = effort.get("enum")
        if isinstance(values, list) and values:
            clean = tuple(str(v) for v in values if isinstance(v, str) and v)
            if clean:
                return field, clean
    return "", ()


def _fallback_catalog() -> dict[str, ModelInfo]:
    return {
        mid: ModelInfo(mid, ctx, out, *_fallback_effort(mid))
        for mid, ctx, out in _FALLBACK
    }


def _fallback_effort(model_id: str) -> tuple[str, tuple[str, ...]]:
    """Effort support for the offline path, keyed on family and capability.

    Only used when live discovery fails; the catalog's own schema wins whenever
    it is reachable. Keyed on family and context tier rather than an exhaustive
    name list, so a model missing from ``_FALLBACK`` (internal preview, new
    release, account-specific entitlement) still gets a usable effort field
    instead of silently losing reasoning control.
    """
    if model_id.startswith("gpt-"):
        return "reasoning", ("none", "low", "medium", "high", "xhigh", "max")

    lowered = model_id.lower()
    if "claude" not in lowered:
        return "", ()

    context = 0
    for mid, ctx, _out in _FALLBACK:
        if mid == model_id:
            context = ctx
            break

    # The 1M-context Claude tier exposes structured effort; the 200K tier
    # predates it. 4.6 tops out at "max" without "xhigh".
    if context >= 1_000_000 or "-5" in lowered or "4.8" in lowered or "4.7" in lowered:
        return "output_config", ("low", "medium", "high", "xhigh", "max")
    if "4.6" in lowered:
        return "output_config", ("low", "medium", "high", "max")
    return "", ()


def get_catalog(force: bool = False) -> dict[str, ModelInfo]:
    """Return ``{model_id: ModelInfo}``, cached for an hour.

    Never raises: on any failure it returns the curated fallback, because this
    runs on provider-discovery paths (including the web server's startup) where
    an exception would break more than a stale catalog would.
    """
    global _cache, _cache_time
    if _cache and not force and (time.time() - _cache_time) < _CACHE_TTL:
        return _cache

    catalog: dict[str, ModelInfo] = {}
    try:
        for entry in list_catalog_models():
            mid = entry.get("modelId")
            if not isinstance(mid, str) or not mid:
                continue
            limits = entry.get("tokenLimits") or {}
            field, values = _derive_effort(entry.get("additionalModelRequestFieldsSchema"))
            catalog[mid] = ModelInfo(
                mid,
                int(limits.get("maxInputTokens") or 200_000),
                int(limits.get("maxOutputTokens") or 64_000),
                field,
                values,
            )
    except Exception:  # pragma: no cover - defensive
        logger.debug("kiro: catalog discovery failed", exc_info=True)

    if not catalog:
        # Loud, not debug. A silent fall back to the curated list looks like a
        # working provider that quietly lost its best models, which is how an
        # expired login got misread as a model-ranking bug.
        try:
            from credentials import auth_error  # type: ignore[import-not-found]

            reason = auth_error()
        except Exception:  # pragma: no cover - defensive
            reason = None
        logger.warning(
            "kiro: live model catalog unavailable, serving %d curated models%s",
            len(_FALLBACK),
            f" ({reason})" if reason else "",
        )
        catalog = _fallback_catalog()

    _cache = catalog
    _cache_time = time.time()
    return catalog


def _capability_tier(model_id: str, catalog: dict[str, "ModelInfo"]) -> tuple[int, int, int]:
    """Sortable capability tuple: (family, -context, -max_output).

    Lower sorts better. Family order is Opus, then other Claude, then GPT, then
    everything else, matching the hand-written ``_RANK`` ordering.
    """
    entry = catalog.get(model_id)
    low = model_id.lower()
    if "opus" in low:
        family = 0
    elif "sonnet" in low or "claude" in low:
        family = 1
    elif "gpt" in low:
        family = 2
    else:
        family = 3
    return (
        family,
        -(entry.context_window if entry else 0),
        -(entry.max_output if entry else 0),
    )


def _derived_rank(model_id: str) -> tuple[float, str]:
    """Rank a model the ``_RANK`` table does not name, using live capability.

    Reached by internal previews, brand-new releases, and account-specific
    entitlements. Without this they sorted after every named model regardless of
    capability — a 1M-context Claude preview landed dead last in the picker
    purely because its name was not in a hardcoded list.

    The rank is interleaved with the named ones on the same scale: the model is
    placed immediately BEFORE the best-ranked named model it out-classes, so an
    entitled 1M/128K Claude preview lands with the other 1M Claude models rather
    than below the 200K tier.
    """
    catalog = get_catalog()
    mine = _capability_tier(model_id, catalog)

    best_rank: float | None = None
    for name, rank in _RANK.items():
        if name not in catalog or name == "auto":
            continue
        # Strictly better than this named peer -> must sort above it.
        if mine < _capability_tier(name, catalog):
            best_rank = float(rank) if best_rank is None else min(best_rank, float(rank))

    if best_rank is not None:
        return (best_rank - 0.5, model_id)
    # Out-classes nothing named: sort after the named block but before `auto`.
    return (float(_RANK.get("auto", 19)) - 0.1, model_id)


def _sort_key(model_id: str) -> tuple[float, str]:
    ranked = _RANK.get(model_id)
    if ranked is not None:
        return (float(ranked), model_id)
    return _derived_rank(model_id)


def list_models() -> list[str]:
    """Model ids in picker order (most capable first)."""
    return sorted(get_catalog().keys(), key=_sort_key)


def resolve_model_id(requested: str) -> str:
    """Map a user-supplied name onto a real Kiro catalog id.

    Accepts the dotted catalog form (``claude-opus-4.8``), the dashed spelling
    used by pi-provider-kiro (``claude-opus-4-8``), and a ``kiro/`` or ``kiro.``
    prefix, so ids copied from either tool work here.
    """
    if not requested:
        return "auto"
    name = requested.strip()
    for prefix in ("kiro/", "kiro."):
        if name.lower().startswith(prefix):
            name = name[len(prefix) :]
            break

    catalog = get_catalog()
    if name in catalog:
        return name

    # Dashed -> dotted: claude-opus-4-8 -> claude-opus-4.8
    dotted = re.sub(r"(\d)-(\d)", r"\1.\2", name)
    if dotted in catalog:
        return dotted

    lower = name.lower()
    for mid in catalog:
        if mid.lower() == lower or mid.lower() == dotted.lower():
            return mid

    # Unknown id: pass through so the service produces the authoritative error
    # rather than this layer inventing a substitute model.
    return name


def get_model_info(model_id: str) -> ModelInfo:
    resolved = resolve_model_id(model_id)
    catalog = get_catalog()
    return catalog.get(resolved) or ModelInfo(resolved, 200_000, 64_000)


def build_effort(model_id: str, requested: str | None) -> dict | None:
    """Build ``additionalModelRequestFields`` for a reasoning effort level.

    Returns ``None`` when the model has no effort control, so the field is
    omitted entirely — the catalog schema sets ``additionalProperties: false``,
    meaning an unsupported field is a 400 rather than a warning.
    """
    if not requested:
        return None
    info = get_model_info(model_id)
    if not info.effort_field or not info.effort_values:
        return None

    level = requested.strip().lower()
    aliases = {
        "minimal": "low",
        "none": "none",
        "low": "low",
        "medium": "medium",
        "mid": "medium",
        "high": "high",
        "xhigh": "xhigh",
        "very_high": "xhigh",
        "max": "max",
        "maximum": "max",
    }
    level = aliases.get(level, level)

    if level not in info.effort_values:
        # Degrade to the strongest supported level at or below the request.
        order = ["none", "low", "medium", "high", "xhigh", "max"]
        if level in order:
            for candidate in reversed(order[: order.index(level) + 1]):
                if candidate in info.effort_values:
                    level = candidate
                    break
            else:
                return None
        else:
            return None

    if info.effort_field == "reasoning":
        return {"reasoning": {"effort": level}}
    # Claude's output_config path also needs the thinking block; "adaptive"
    # with summarized display is what kiro-cli sends.
    return {
        "output_config": {"effort": level},
        "thinking": {"type": "adaptive", "display": "summarized"},
    }


if __name__ == "__main__":  # manual probe
    logging.basicConfig(level=logging.INFO)
    for mid in list_models():
        info = get_catalog()[mid]
        print(
            f"{mid:24s} ctx={info.context_window:>9,} out={info.max_output:>7,} "
            f"effort={info.effort_field or '-'}"
        )
