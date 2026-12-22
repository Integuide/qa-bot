import asyncio
import base64
import json
import logging
import random
import re
import uuid
from datetime import datetime
from typing import AsyncGenerator, Optional
from urllib.parse import urlparse
from anthropic import (
    AsyncAnthropic,
    AuthenticationError,
    BadRequestError,
    PermissionDeniedError,
    RateLimitError,
    APIError,
    APIConnectionError,
    APITimeoutError,
)
from pydantic import ValidationError

from qa_bot.browser.controller import DUPLICATE_REF_PREFIX
from qa_bot.config import (
    DEFAULT_CLAUDE_MODEL,
    MODEL_FABLE,
    MODEL_HAIKU,
    MODEL_OPUS,
    MODEL_SONNET,
)
from .base import AIProvider, AgentAction, FatalProviderError
from .prompts import (
    get_worker_system_prompt_parts,
    get_worker_action_prompt,
    SUPERVISOR_SYSTEM_PROMPT,
    format_supervisor_context,
    SYNTHESIS_SYSTEM_PROMPT,
    format_synthesis_context
)

# The action-history formatter caps a note at this many characters (the
# truncation site is the `Note:` line in the history block below). The
# worker's crafted notes (find_text, typed-text) are built to fit it, and its
# test guards against this constant — so the literal lives here, once.
NOTE_MAX_CHARS = 240

logger = logging.getLogger(__name__)

# Retry configuration
MAX_RETRIES = 5
INITIAL_BACKOFF = 2.0  # seconds
MAX_BACKOFF = 60.0  # seconds
BACKOFF_MULTIPLIER = 5.0
JITTER_FACTOR = 0.5  # Add up to 50% randomness to backoff

# Corrective retries when a worker response contains no parseable JSON
# action — or no text at all (a thinking-only response, an intermittent
# model failure mode). One bad reply must not kill the whole flow, so we
# ask the model to reformat (or simply re-sample, when there is no text
# to correct) before giving up.
MAX_PARSE_RETRIES = 2
PARSE_CORRECTION_PROMPT = (
    "Your last reply did not contain a valid JSON action object. "
    "Respond again with ONLY a single JSON object describing your chosen "
    'action (including the "action_type" field) - no prose, no markdown, '
    "no explanation outside the JSON."
)

# Prompt caching configuration
# Ephemeral cache has a 5-minute TTL - sufficient for multi-turn conversations
CACHE_CONTROL_EPHEMERAL = {"type": "ephemeral"}

# History windowing for long worker flows.
#
# Every turn re-sends the text conversation (with HISTORY_COMPACTION off each
# stored user turn carries the complete action prompt: ref list, recap,
# boilerplate — ~1.2K tokens; with it on, a ~30-token stub — see
# HISTORY_TURN_STUB in orchestrator/worker.py), so an uncapped flow grows
# quadratically in cost and, deep into a flow, the request gets large enough
# to feed the intermittent "thinking-only / no text" response failure mode
# (2026-07-17 prod QA run, before compaction: the image-fallback flow died to
# it twice, ~46 turns deep, with the run's token counter moving ~100K per
# turn). Windowing bounds both. Continuity survives trimming because every
# turn's prompt independently carries the flow goal (system prompt) and a
# recent-actions recap (action_history), and an omission note tells the model
# the tail was cut.
#
# The boundary is stepped, not a pure sliding tail: dropping `len - KEEP`
# messages each call would shift the kept prefix every turn and defeat prompt
# caching. Instead the drop count rounds up to a multiple of
# HISTORY_TRIM_STEP, so the boundary only jumps every STEP/2 turns (a turn
# appends 2 messages) — one cache re-write per jump instead of one per turn.
# The kept window oscillates between (WINDOW - STEP) and WINDOW messages.
HISTORY_WINDOW_MESSAGES = 60  # ~30 exchanges; only histories beyond this are trimmed
HISTORY_TRIM_STEP = 20  # drop count rounds up to a multiple of this
HISTORY_OMITTED_NOTE = (
    "[Context note: the earliest {count} messages of this session were "
    "omitted to keep the conversation compact. Rely on the Recent Actions "
    "list in the current prompt and your flow goal for continuity.]"
)


# The per-model rules below list the PAST: the older models known to accept
# something. A model on no list (one released after it was written) gets the
# request every current model accepts, so a new id can't fail a call here
# before anyone has added it anywhere. Lists of new models failed that way
# three times (budget_tokens twice, then replayed thinking on Fable 5.2).

# Adaptive-thinking models that accept an explicit {"type": "disabled"}.
# Every other one (Sonnet and Opus from 5.5 on, Fable, Mythos) 400s on it, and
# effort is the lever there, so synthesis asks for low effort instead. Haiku
# 5.5 thinks by default but accepts "disabled" at effort low/medium/high, and
# synthesis sends no effort with it (its default is medium).
_THINKING_OFF_MODELS = frozenset({
    "claude-haiku-5-5", "claude-sonnet-5",
    "claude-opus-4-7", "claude-opus-4-8", "claude-opus-5",
})

# Model-id prefixes that still take the legacy enabled+budget_tokens form:
# Haiku 4.x (which rejects adaptive), Claude 3.x (3.x Haikus included),
# Sonnet 4.x and Opus 4.0-4.6.
# Everything else — Haiku 5.5, Sonnet 5, Opus 4.7+, Opus 5/5.5, Fable, Mythos,
# and any model released after this list was written — gets adaptive
# thinking. The list is of the PAST on purpose: an allowlist of adaptive
# models failed the same way twice (every new model is adaptive-only and 400s
# on budget_tokens), while the legacy set only shrinks — and a bare family
# prefix is a trap of the same kind ("claude-haiku" sent budget_tokens to
# claude-haiku-5-5, a 400 on every worker turn). "claude-opus-4-2" is Opus
# 4.0's dated id (claude-opus-4-20250514). Matched as prefixes so dated
# snapshot ids route the same way.
_LEGACY_THINKING_MODEL_PREFIXES = (
    "claude-haiku-4", "claude-3", "claude-sonnet-4",
    "claude-opus-4-0", "claude-opus-4-1", "claude-opus-4-2",
    "claude-opus-4-5", "claude-opus-4-6",
)


# Effort for worker turns and supervisor decisions, stated for every offered
# Claude model because the API's default moves between versions: a request
# that names none runs at high on Sonnet 5.5 and at medium on Sonnet 5.6.
# Sonnet 5.6 at medium found as many planted bugs as at high, for a third
# less a run (docs/architecture.md "Cost-Based Limits" has the numbers); the
# others are at the level their tier's previous model ran at by default.
# A model not listed sends no effort and runs at its own default, as older
# ones always have (Haiku 4.5 400s on the parameter).
_EFFORT_BY_MODEL = {
    MODEL_HAIKU: "medium",
    MODEL_SONNET: "medium",
    MODEL_OPUS: "medium",
    MODEL_FABLE: "high",
}


def _base_model_id(model: str) -> str:
    """The id without a dated snapshot suffix, for the per-model lists.
    They match whole ids: "claude-sonnet-5" is a prefix of
    "claude-sonnet-5-6", which follows different rules."""
    return re.sub(r"-\d{8}$", "", model)


def _effort_kwargs(model: str) -> dict:
    """Request kwargs stating the effort a worker or supervisor call runs at."""
    effort = _EFFORT_BY_MODEL.get(_base_model_id(model))
    return {"output_config": {"effort": effort}} if effort else {}


def _requires_adaptive_thinking(model: str) -> bool:
    """True for models that reject the legacy enabled+budget_tokens thinking form
    and require {"type": "adaptive"}. Single source of truth for the model-family
    split so the worker/supervisor call sites and the synthesis path can't drift.
    """
    return not model.startswith(_LEGACY_THINKING_MODEL_PREFIXES)


def _thinking_config(model: str, budget_tokens: int, *, stream_to_ui: bool = False) -> dict:
    """Return the thinking parameter appropriate for the model.

    The two forms are mutually exclusive and each 400s on the wrong model:
    - Adaptive-only models (Haiku 5.5, Sonnet 5, Opus 4.7+, Fable, anything
      newer) require {"type": "adaptive"}.
    - Legacy models (Haiku 4.5, Sonnet 4.x, Opus 4.0-4.6) take the fixed-budget form
      {"type": "enabled", "budget_tokens": N}.

    ``stream_to_ui`` adds display="summarized" so adaptive thinking actually streams
    readable text — without it, those models stream thinking blocks with empty
    text (display defaults to "omitted"), leaving the live "AI Thinking" pane blank.
    """
    if _requires_adaptive_thinking(model):
        config = {"type": "adaptive"}
        if stream_to_ui:
            config["display"] = "summarized"
        return config
    return {"type": "enabled", "budget_tokens": budget_tokens}


# Synthesis output ceiling. Models that can't turn thinking off spend it out of
# max_tokens before any visible text, and the qa-verdict fence is the report's LAST
# section — truncating it nulls the curated count — so they get headroom.
SYNTHESIS_MAX_TOKENS = 16000
SYNTHESIS_MAX_TOKENS_ALWAYS_ON = 32000
# Synthesis is non-streaming, and without an explicit timeout the SDK refuses
# any max_tokens it estimates could run past 10 minutes (~21K) before a
# request is sent: "Streaming is required ..." (seen live 2026-09-29, the
# 32K always-on budget on Sonnet 5.5). An explicit per-request timeout skips
# that estimate.
SYNTHESIS_TIMEOUT_S = 900.0


def _synthesis_request_kwargs(model: str) -> dict:
    """max_tokens, plus what keeps synthesis thinking to the minimum the
    model allows.

    Nothing on legacy models, which default to no thinking; disabled where
    the model accepts that; else low effort, which caps thinking without
    removing it, with a larger max_tokens so it can't truncate the report.
    """
    if not _requires_adaptive_thinking(model):
        return {"max_tokens": SYNTHESIS_MAX_TOKENS}
    if _base_model_id(model) in _THINKING_OFF_MODELS:
        return {"max_tokens": SYNTHESIS_MAX_TOKENS, "thinking": {"type": "disabled"}}
    return {
        "max_tokens": SYNTHESIS_MAX_TOKENS_ALWAYS_ON,
        "output_config": {"effort": "low"},
    }


def _refusal_category(message) -> str | None:
    """Which safety classifier declined a message (its stop_details.category),
    when the API says: cyber, cryptanalysis, bio, frontier_llm,
    reasoning_extraction or general_harms on the current models."""
    details = getattr(message, "stop_details", None)
    return getattr(details, "category", None) if details else None


# Preserved thinking: each thinking block's signature is bound to the
# conversation that came before it (system prompt + every earlier message),
# and the worker rewrites that conversation after every turn — the prompt it
# sent becomes a stub (HISTORY_COMPACTION) or at least loses its screenshot,
# a long history is windowed, a parse retry's correction exchange is not
# stored, and a fork replays the parent's turns under its own system prompt.
# So a thinking block replayed from history NEVER matches. What the API does
# with it depends on the model and the account:
# - Fable 5.2, Sonnet 5.6 and Opus 5.6 check every account: a worker's second
#   turn was a 400 "The block is bound to a different conversation" (measured
#   on Fable 5.2 2026-11-10 and Sonnet 5.6 2026-12-22). Anthropic documents
#   the same for Opus 5.6 and Mythos 5.1 and 5.2.
# - Fable 5.1, Opus 5.5, Sonnet 5.5 and Haiku 5.5 are documented to check
#   only Anthropic accounts created on or after 2026-08-31 (same 400,
#   mono#759). On an older account the block still reaches the model and is
#   billed as input (measured on Sonnet 5.5, 2026-11-10: the API reports it
#   as thinking_mismatch_allowed). Models before those don't check.
# The worker therefore sends earlier turns WITHOUT their thinking blocks,
# except on the models listed here, which accept them on at least some
# accounts, and there only until the API first rejects one
# (ClaudeProvider._drop_history_thinking). Sending none of them is always
# valid. It costs the model its earlier reasoning — the Recent Actions recap
# in every prompt is what carries continuity — which is why models that
# still accept the blocks keep getting them.
# Not the `drop_block` beta setting: it drops exactly the same blocks here
# (every one), but needs a dated beta header to do it. Not an append-only
# history either: that means re-sending every past screenshot and full
# prompt on every turn, which compaction exists to avoid.
_THINKING_REPLAY_MODELS = frozenset({
    "claude-haiku-5-5", "claude-sonnet-5", "claude-sonnet-5-5",
    "claude-opus-4-7", "claude-opus-4-8", "claude-opus-5", "claude-opus-5-5",
    "claude-fable-5", "claude-fable-5-1",
})
_STALE_THINKING_ERROR_MARKER = "bound to a different conversation"


def _replays_history_thinking(model: str) -> bool:
    """True for models that may still be sent earlier turns' thinking blocks
    (legacy-thinking models included: none of them checks)."""
    return (
        _base_model_id(model) in _THINKING_REPLAY_MODELS
        or not _requires_adaptive_thinking(model)
    )


def _drop_thinking_blocks(messages: list[dict]) -> int:
    """Remove every thinking block from a built request's assistant turns.

    Returns how many were removed. Mutates ``messages`` (the per-request copy
    from ``_build_messages_from_history``), never the stored history.
    """
    dropped = 0
    for msg in messages:
        content = msg.get("content")
        if msg.get("role") != "assistant" or not isinstance(content, list):
            continue
        kept = [
            block for block in content
            if not (isinstance(block, dict)
                    and block.get("type") in ("thinking", "redacted_thinking"))
        ]
        dropped += len(content) - len(kept)
        msg["content"] = kept
    return dropped


def _is_stale_thinking_error(exc: Exception) -> bool:
    """True for the 400 that rejects a replayed thinking block because the
    conversation before it changed (see _THINKING_REPLAY_MODELS).

    Matched on the phrase Anthropic's docs quote for this error, or on any
    400 that names both a thinking block and its signature, so a reworded
    message still recovers. Leaving the blocks out is the right answer to
    every complaint about a replayed block's signature, and the caller only
    retries when there was a block to leave out.
    """
    if not isinstance(exc, BadRequestError):
        return False
    message = api_error_message(exc).lower()
    return _STALE_THINKING_ERROR_MARKER in message or (
        "thinking" in message and "signature" in message
    )


def _calculate_wait_time(backoff: float) -> float:
    """Calculate wait time with jitter to prevent thundering herd."""
    # Add randomness: wait_time = backoff * (1 + random(0, JITTER_FACTOR))
    jitter = random.random() * JITTER_FACTOR
    return min(backoff * (1 + jitter), MAX_BACKOFF)


def api_error_message(exc: Exception) -> str:
    """The human-readable message inside an Anthropic API error.

    ``str(exc)`` on a status error is ``"Error code: 401 - {...raw body...}"``;
    the body's ``error.message`` ("invalid x-api-key", "Your credit balance
    is too low ...") is what a user can act on.
    """
    body = getattr(exc, "body", None)
    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, dict) and error.get("message"):
        return str(error["message"])
    return getattr(exc, "message", None) or str(exc)


def fatal_api_error_reason(exc: Exception) -> str | None:
    """Return an actionable reason when an API error cannot be fixed by retrying.

    A rejected key (401), a key without permission for this API (403) or an
    account with no credit (400 "credit balance is too low") fails every
    call the run will ever make — retrying the flow, or letting the next
    flow try, only burns browser launches before ending as an untested
    "Complete". Returns None for everything else (rate limits, transient
    5xx, malformed requests), which stays on the normal retry path.
    """
    if isinstance(exc, FatalProviderError):  # e.g. OpenRouter 401/402/403
        return str(exc)
    if isinstance(exc, AuthenticationError):
        return "Anthropic rejected this API key — check it at console.anthropic.com"
    if isinstance(exc, PermissionDeniedError):
        return f"Anthropic refused this API key (permission denied): {api_error_message(exc)}"
    if isinstance(exc, BadRequestError) and "credit balance" in api_error_message(exc).lower():
        return f"Anthropic account has no credit: {api_error_message(exc)}"
    return None


def _extract_token_usage(usage) -> dict:
    """Extract all token types from an Anthropic usage object.

    Returns dict with: input_tokens, output_tokens, cache_read_tokens, cache_creation_tokens
    """
    if not usage:
        return {
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_read_tokens": 0,
            "cache_creation_tokens": 0,
        }
    return {
        "input_tokens": getattr(usage, "input_tokens", 0) or 0,
        "output_tokens": getattr(usage, "output_tokens", 0) or 0,
        "cache_read_tokens": getattr(usage, "cache_read_input_tokens", 0) or 0,
        "cache_creation_tokens": getattr(usage, "cache_creation_input_tokens", 0) or 0,
    }


def _interrupted_stream_usage(stream) -> dict:
    """Usage of a stream that failed after ``message_start``.

    The input (and cache) tokens are billed once the message starts, but a
    stream that raised mid-body never reached ``get_final_message()``, the
    only place usage was read. Its retry then billed the turn again while
    the cost cap counted it once (state-machines.md COST-1). The SDK's
    running snapshot carries message_start's input counts and whatever
    output count it had; it is None (an AssertionError) before the message
    started, when nothing was billed.
    """
    if stream is None:
        return _extract_token_usage(None)
    try:
        snapshot = stream.current_message_snapshot
    except Exception:
        return _extract_token_usage(None)
    return _extract_token_usage(getattr(snapshot, "usage", None))


def _as_blocks(content) -> list[dict]:
    """Message content as a list of blocks (a bare string becomes one text block)."""
    if isinstance(content, list):
        return content
    return [{"type": "text", "text": content}]


def simplify_url(url: str) -> str:
    """Simplify URL to just domain + path (strip query params and fragments)."""
    try:
        parsed = urlparse(url)
        simplified = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
        if simplified.endswith('/') and parsed.path == '/':
            simplified = simplified[:-1]
        return simplified
    except Exception:
        return url


class ClaudeProvider(AIProvider):
    """Anthropic Claude implementation with vision capabilities."""

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_CLAUDE_MODEL,
        max_concurrent_calls: int = 2
    ):
        # Disable SDK-level retries — we handle retries ourselves with
        # _retry_with_backoff / the streaming retry loop. The SDK's default
        # max_retries=2 would add a hidden retry layer that compounds backoff
        # and generates extra 429 pressure during rate limit windows.
        self.client = AsyncAnthropic(api_key=api_key, max_retries=0)
        self.model = model
        # Semaphore to limit concurrent API calls and avoid rate limiting
        self._api_semaphore = asyncio.Semaphore(max_concurrent_calls)
        self._max_concurrent_calls = max_concurrent_calls
        # Per-run nonce + date workers use to build test data (signup emails
        # etc.) that can't collide with data registered by previous QA runs.
        # Both are stamped once and reused for the whole run: prompt caching
        # depends on a stable system prompt, and recomputing the date per
        # worker call would shift "today" mid-run (and break the cache) when
        # a long run crosses midnight.
        self.run_nonce = uuid.uuid4().hex[:6]
        self.run_date = datetime.now().strftime("%Y-%m-%d (%A)")
        # Whether worker requests leave earlier turns' thinking blocks out
        # (see _THINKING_REPLAY_MODELS). Known up front for every model not
        # listed there; learned from the first rejection on one that is, and
        # then kept for every worker in the run.
        self._drop_history_thinking = not _replays_history_thinking(model)

    @staticmethod
    def _build_messages_from_history(
        conversation_history: list[dict],
        current_message: dict | None = None,
    ) -> list[dict]:
        """Build messages list from conversation history, stripping screenshots
        and windowing long histories.

        History is stored in API order, one exchange per turn:
        [user_1, assistant_1, ..., user_N, assistant_N] — each turn's prompt
        (page state) followed by the action it produced — so the model reads
        page -> action in order and only ``current_message`` follows the
        cache breakpoint on assistant_N.

        Replaces **all** image blocks with a lightweight text placeholder.
        Only the *current turn* (``current_message``, appended last and never
        stripped) carries a real screenshot.  This keeps the text prefix
        stable across turns so that Anthropic prompt-caching can reuse it,
        and avoids resending large base64 payloads that the model has
        already seen.

        Histories longer than HISTORY_WINDOW_MESSAGES are trimmed to a recent
        window (stepped boundary — see the constant's comment for the caching
        rationale) with a leading user note stating how many messages were
        omitted.  Windowing happens here, at message-build time, so the
        stored history stays complete for checkpoints and flow forking.

        Consecutive same-role messages are merged into one (the API would
        merge them anyway; doing it here keeps the request strictly
        alternating for any provider reusing this). That covers the omission
        note meeting a window that starts on a user message, and the worker's
        one-off user notes (approval result on resume, data already
        available) that sit between an assistant turn and the next prompt —
        they join the current turn's user message after the breakpoint.

        The original ``conversation_history`` and ``current_message`` are
        NOT mutated.
        """
        messages: list[dict] = []

        def add(msg: dict) -> None:
            if messages and messages[-1]["role"] == msg["role"]:
                messages[-1] = {
                    "role": msg["role"],
                    "content": _as_blocks(messages[-1]["content"]) + _as_blocks(msg["content"]),
                }
            else:
                messages.append(msg)

        window = conversation_history or []
        if len(window) > HISTORY_WINDOW_MESSAGES:
            over = len(window) - HISTORY_WINDOW_MESSAGES
            # Round the drop count up to a step multiple so the boundary is
            # stable across several turns (prompt-cache friendly).
            drop = ((over + HISTORY_TRIM_STEP - 1) // HISTORY_TRIM_STEP) * HISTORY_TRIM_STEP
            window = window[drop:]
            add({
                "role": "user",
                "content": [{
                    "type": "text",
                    "text": HISTORY_OMITTED_NOTE.format(count=drop),
                }],
            })

        for msg in window:
            content = msg.get("content")
            if isinstance(content, list):
                new_blocks = []
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "image":
                        new_blocks.append({"type": "text", "text": "[Screenshot of page]"})
                    else:
                        new_blocks.append(block.copy())
                add({"role": msg["role"], "content": new_blocks})
            else:
                add({"role": msg["role"], "content": content})

        if current_message is not None:
            add(current_message)

        return messages

    @staticmethod
    def _apply_cache_breakpoint(messages: list[dict]) -> None:
        """Mark the last assistant message as the prompt-cache breakpoint.

        History is stored as [user_N, assistant_N, ...], so in a built
        request the last assistant message is the previous turn's action and
        only the current turn's user message follows it.  Walk backwards to
        find it and add cache_control to its final content block.

        Mutates ``messages`` in place.
        """
        for i in range(len(messages) - 1, -1, -1):
            if messages[i]["role"] == "assistant":
                content = messages[i]["content"]
                if isinstance(content, list) and content:
                    content[-1]["cache_control"] = CACHE_CONTROL_EPHEMERAL
                break

    async def _retry_with_backoff(self, operation_name: str, operation):
        """
        Execute an async operation with exponential backoff retry for transient errors.

        Uses a semaphore to limit concurrent API calls across all workers.
        The semaphore is released during retry sleep to avoid blocking other workers.

        Retries on:
        - RateLimitError (429)
        - APIConnectionError (network issues)
        - APITimeoutError
        - Overloaded errors (529)
        """
        last_exception = None
        backoff = INITIAL_BACKOFF

        for attempt in range(MAX_RETRIES):
            # Acquire semaphore only for the API call, not during sleep
            async with self._api_semaphore:
                try:
                    return await operation()
                except RateLimitError as e:
                    last_exception = e
                    wait_time = _calculate_wait_time(backoff)
                    # Try to extract retry-after from headers if available (use exact value, no jitter)
                    if hasattr(e, 'response') and e.response:
                        retry_after = e.response.headers.get('retry-after')
                        if retry_after:
                            try:
                                wait_time = min(float(retry_after), MAX_BACKOFF)
                            except ValueError:
                                pass
                    logger.warning(
                        f"{operation_name}: Rate limited (attempt {attempt + 1}/{MAX_RETRIES}), "
                        f"retrying in {wait_time:.1f}s..."
                    )
                except (APIConnectionError, APITimeoutError) as e:
                    last_exception = e
                    wait_time = _calculate_wait_time(backoff)
                    logger.warning(
                        f"{operation_name}: Connection/timeout error (attempt {attempt + 1}/{MAX_RETRIES}), "
                        f"retrying in {wait_time:.1f}s: {e}"
                    )
                except APIError as e:
                    # Check for overloaded (529) or server errors (5xx)
                    if hasattr(e, 'status_code') and e.status_code in (529, 500, 502, 503, 504):
                        last_exception = e
                        wait_time = _calculate_wait_time(backoff)
                        logger.warning(
                            f"{operation_name}: Server error {e.status_code} (attempt {attempt + 1}/{MAX_RETRIES}), "
                            f"retrying in {wait_time:.1f}s..."
                        )
                    else:
                        # Non-retryable API error
                        raise

            # Sleep outside the semaphore context to allow other workers to proceed
            await asyncio.sleep(wait_time)
            backoff *= BACKOFF_MULTIPLIER

        # All retries exhausted
        logger.error(f"{operation_name}: All {MAX_RETRIES} retries exhausted")
        if last_exception is None:
            raise RuntimeError(f"{operation_name}: All retries exhausted but no exception captured")
        raise last_exception

    async def analyze_for_worker_stream(
        self,
        screenshot_bytes: bytes,
        ref_list: str,
        current_url: str,
        flow_name: str,
        flow_goal: str,
        action_history: list[dict],
        conversation_history: list[dict] = None,
        prior_context: str = "",
        additional_context: str = "",
        is_first_worker: bool = False,
        worker_number: int = 0,
        flow_description: str = "",
        parent_flow_name: str = "",
        target_domain: str = "",
        viewport_width: int = 1280,
        viewport_height: int = 720,
        credentials: dict[str, str] | None = None,
        user_data: dict[str, dict[str, str]] | None = None,
        known_issues: str = "",
        recheck_context: str = "",
    ) -> AsyncGenerator[dict, None]:
        """
        Stream AI analysis for worker-based exploration.

        The AI receives a screenshot (for visual analysis) and a text list
        of interactive elements with ref numbers, and outputs a structured
        JSON action to execute.

        Yields events:
            {"type": "thinking_start"}
            {"type": "thinking_delta", "text": "..."}
            {"type": "thinking_complete", "text": "full thinking"}
            {"type": "complete", "action": AgentAction, "thinking": str,
             "assistant_content": list[dict]}
        """
        # Encode screenshot as base64
        image_data = base64.standard_b64encode(screenshot_bytes).decode("utf-8")

        # Format action history
        history_text = self._format_history(action_history)

        # Build the worker system prompt (no credentials - those go in user
        # message). Two parts: the base is identical for every worker in a
        # run, the context is per-worker. They go in separate system blocks
        # with their own cache breakpoints so all workers share one cache
        # entry for the base (~15.7K tokens on Sonnet 5, measured 2026-09)
        # instead of each writing their own.
        system_base, system_worker_context = get_worker_system_prompt_parts(
            is_first_worker=is_first_worker,
            worker_number=worker_number,
            flow_name=flow_name,
            flow_description=flow_description,
            parent_flow_name=parent_flow_name,
            target_domain=target_domain,
            run_nonce=self.run_nonce,
            current_date=self.run_date,
            known_issues=known_issues,
            recheck_context=recheck_context,
        )
        system_prompt = system_base + system_worker_context  # for logging

        # Build user prompt with ref list and credentials
        # Credentials/user_data are in user message (not system prompt) to prevent
        # prompt injection where malicious input could be treated as instructions
        user_prompt = get_worker_action_prompt(
            url=current_url,
            flow_name=flow_name,
            goal=flow_goal,
            history=history_text if history_text else "No actions taken yet.",
            ref_list=ref_list,
            viewport_width=viewport_width,
            viewport_height=viewport_height,
            prior_context=prior_context,
            additional_context=additional_context,
            credentials=credentials,
            user_data=user_data,
        )

        # Build current user message with screenshot
        current_message = {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": image_data
                    }
                },
                {
                    "type": "text",
                    "text": user_prompt
                }
            ]
        }

        # Build complete messages: history (screenshots stripped) + current turn
        messages = self._build_messages_from_history(
            conversation_history or [], current_message
        )
        if self._drop_history_thinking:
            _drop_thinking_blocks(messages)

        self._apply_cache_breakpoint(messages)

        # Track content as we stream
        full_thinking = ""
        full_response = ""
        thinking_signature = ""
        in_thinking_block = False

        # Outer corrective-retry loop: when a completed response contains no
        # parseable JSON action, re-ask the model to reformat — and when it
        # contains no text at all (thinking-only), re-sample the same request —
        # up to MAX_PARSE_RETRIES times, instead of failing the whole flow.
        action = None
        cumulative_usage = _extract_token_usage(None)

        for parse_attempt in range(MAX_PARSE_RETRIES + 1):
            # Retry logic for stream creation and processing
            # Use semaphore to limit concurrent API calls across all workers
            # Semaphore is released during retry sleep to avoid blocking other workers
            last_exception = None
            backoff = INITIAL_BACKOFF
            stream_completed = False
            token_usage = _extract_token_usage(None)
            # Billed by attempts whose stream failed mid-body (COST-1)
            interrupted_usage = _extract_token_usage(None)

            for attempt in range(MAX_RETRIES):
                # Reset state for each attempt
                full_thinking = ""
                full_response = ""
                thinking_signature = ""
                in_thinking_block = False
                stop_reason = None
                refusal_category = None
                wait_time = None
                stream_ref = None

                # Acquire semaphore only for the API call, not during sleep
                async with self._api_semaphore:
                    try:
                        async with self.client.messages.stream(
                            model=self.model,
                            max_tokens=16000,
                            system=[
                                {
                                    # Shared base — one cache entry serves
                                    # every worker in the run
                                    "type": "text",
                                    "text": system_base,
                                    "cache_control": CACHE_CONTROL_EPHEMERAL
                                },
                                {
                                    # Per-worker assignment — cached per
                                    # worker across its own turns
                                    "type": "text",
                                    "text": system_worker_context,
                                    "cache_control": CACHE_CONTROL_EPHEMERAL
                                },
                            ],
                            messages=messages,
                            thinking=_thinking_config(
                                self.model, 10000, stream_to_ui=True
                            ),
                            **_effort_kwargs(self.model),
                        ) as stream:
                            stream_ref = stream
                            async for event in stream:
                                if event.type == "content_block_start":
                                    if hasattr(event.content_block, 'type'):
                                        if event.content_block.type == "thinking":
                                            in_thinking_block = True
                                            yield {"type": "thinking_start"}
                                        elif event.content_block.type == "text":
                                            in_thinking_block = False

                                elif event.type == "content_block_delta":
                                    if hasattr(event.delta, 'type'):
                                        if event.delta.type == "thinking_delta":
                                            # Sonnet and Opus 5.6 send the
                                            # summary only once the reasoning
                                            # ends, and an empty delta about
                                            # once a second until then: a
                                            # keep-alive, with nothing to show
                                            thinking_text = event.delta.thinking
                                            if thinking_text:
                                                full_thinking += thinking_text
                                                yield {"type": "thinking_delta", "text": thinking_text}
                                        elif event.delta.type == "text_delta":
                                            full_response += event.delta.text
                                        elif event.delta.type == "signature_delta":
                                            thinking_signature = event.delta.signature

                                elif event.type == "content_block_stop":
                                    if in_thinking_block:
                                        yield {"type": "thinking_complete", "text": full_thinking}
                                        in_thinking_block = False

                            # Get final message for token usage and the
                            # stop reason (``refusal`` needs its own path —
                            # see the refusal branch below).
                            final_message = await stream.get_final_message()
                            token_usage = _extract_token_usage(final_message.usage)
                            stop_reason = getattr(final_message, "stop_reason", None)
                            refusal_category = _refusal_category(final_message)

                        # Stream completed successfully
                        stream_completed = True
                        break

                    except RateLimitError as e:
                        last_exception = e
                        wait_time = _calculate_wait_time(backoff)
                        # Use retry-after header if provided (exact value, no jitter)
                        if hasattr(e, 'response') and e.response:
                            retry_after = e.response.headers.get('retry-after')
                            if retry_after:
                                try:
                                    wait_time = min(float(retry_after), MAX_BACKOFF)
                                except ValueError:
                                    pass
                        logger.warning(
                            f"Worker stream: Rate limited (attempt {attempt + 1}/{MAX_RETRIES}), "
                            f"retrying in {wait_time:.1f}s..."
                        )

                    except (APIConnectionError, APITimeoutError) as e:
                        last_exception = e
                        wait_time = _calculate_wait_time(backoff)
                        logger.warning(
                            f"Worker stream: Connection error (attempt {attempt + 1}/{MAX_RETRIES}), "
                            f"retrying in {wait_time:.1f}s: {e}"
                        )

                    except APIError as e:
                        if hasattr(e, 'status_code') and e.status_code in (529, 500, 502, 503, 504):
                            last_exception = e
                            wait_time = _calculate_wait_time(backoff)
                            logger.warning(
                                f"Worker stream: Server error {e.status_code} (attempt {attempt + 1}/{MAX_RETRIES}), "
                                f"retrying in {wait_time:.1f}s..."
                            )
                        elif _is_stale_thinking_error(e) and _drop_thinking_blocks(messages):
                            # This model/account checks replayed thinking
                            # against the (rewritten) history. Nothing was
                            # generated or billed; resend at once without
                            # the blocks, and leave them out from now on.
                            # A request that had none left to drop falls
                            # through to the raise below, so this can't loop.
                            if not self._drop_history_thinking:
                                logger.warning(
                                    f"Worker stream: {self.model} rejected a replayed "
                                    "thinking block (the worker compacts earlier turns); "
                                    "sending earlier turns without thinking blocks for "
                                    "the rest of the run"
                                )
                            self._drop_history_thinking = True
                        else:
                            # Non-retryable API error (e.g., 400, 401, 403)
                            raise

                # Only a failed attempt gets here (success breaks above):
                # keep what its stream billed before it failed
                for usage_key, usage_value in _interrupted_stream_usage(stream_ref).items():
                    interrupted_usage[usage_key] += usage_value

                # Sleep outside the semaphore context to allow other workers to proceed
                if wait_time is not None:
                    await asyncio.sleep(wait_time)
                    backoff *= BACKOFF_MULTIPLIER

            for usage_key, usage_value in interrupted_usage.items():
                token_usage[usage_key] = token_usage.get(usage_key, 0) + usage_value

            # Accumulate usage across parse attempts. The totals ride on the
            # terminal event either way — "complete" or "error" — and the
            # worker bills both, so cost tracking sees every API call made
            # for this turn even when parse retries are exhausted.
            for usage_key, usage_value in token_usage.items():
                cumulative_usage[usage_key] = cumulative_usage.get(usage_key, 0) + usage_value

            if not stream_completed:
                # All retries exhausted
                logger.error(f"Worker stream: All {MAX_RETRIES} retries exhausted")
                yield {
                    "type": "error",
                    "error": f"API error after {MAX_RETRIES} retries: {last_exception}",
                    "thinking": "",
                    "raw_response": "",
                    **cumulative_usage,
                }
                return

            # A safety classifier declined the turn. This is NOT the
            # intermittent "thinking but no text" failure below, and it must
            # not be treated as one: that path re-sends the *identical*
            # request, which for a classifier decision is deterministic waste
            # (up to 3 billed vision calls that all refuse the same way) and
            # then reports the misleading "No text response from AI".
            #
            # Fail the turn immediately with an honest reason instead. Flow-
            # level retry still applies (``MAX_FLOW_ATTEMPTS``), and for a
            # root/add_flow flow that is a recovery path that can actually
            # work: it restarts with empty history, so the model re-derives
            # its test content from the goal and may pick something the
            # classifier accepts. A *checkpoint continuation* retry does not
            # get that — fail_flow keeps the checkpoint and the worker
            # restores ``checkpoint.conversation_history``, so a refusal on a
            # forked flow replays the refused content and burns its second
            # attempt too. Prompt-side, the "Test Data" section tells workers
            # to keep free text they type into a site mundane precisely so
            # this branch stays rare.
            #
            # Seen live in the onlinestoryservices PR #1067 deploy run: the
            # "Permanent 4xx Errors Surface Immediately" flow burned both of
            # its attempts on a content-filter rejection and reached none of
            # its goal.
            if stop_reason == "refusal":
                # The category says which classifier declined. Without it a
                # reasoning_extraction decline (the request read as asking
                # for the model's own reasoning: the prompt's fault) looks
                # the same as one about the test content (the site's).
                category = refusal_category or "not given"
                logger.warning(
                    "Worker stream: response declined by a safety classifier "
                    "(stop_reason=refusal, category=%s); not retrying the "
                    "identical request", category,
                )
                if refusal_category == "reasoning_extraction":
                    cause = (
                        "a safety classifier read the request as asking for "
                        "the model's internal reasoning. The test content is "
                        "not the cause."
                    )
                else:
                    cause = (
                        "the test content most likely tripped a safety "
                        "classifier. Retry with mundane, inoffensive free "
                        "text."
                    )
                yield {
                    "type": "error",
                    "error": (
                        "Claude declined to generate this turn (stop_reason="
                        f"refusal, category={category}) — {cause}"
                    ),
                    "thinking": full_thinking,
                    "raw_response": full_response,
                    **cumulative_usage,
                }
                return

            # Parse the final response - extract action JSON
            if not full_response:
                # A completed stream can carry thinking but no text block —
                # an intermittent model failure mode (seen live 2026-07-12:
                # "No text response from AI" killed the same flow twice, once
                # 23 actions deep). One text-less response must not be
                # flow-fatal, so retry within the same corrective budget as a
                # parse failure. There is no assistant text to echo back (the
                # API rejects empty text blocks), so the retry re-sends the
                # identical request — a fresh sample almost always carries
                # text.
                if parse_attempt < MAX_PARSE_RETRIES:
                    logger.warning(
                        f"Worker stream: response contained no text "
                        f"(attempt {parse_attempt + 1}/{MAX_PARSE_RETRIES + 1}), "
                        f"retrying"
                    )
                    continue
                yield {
                    "type": "error",
                    "error": "No text response from AI",
                    "thinking": full_thinking,
                    "raw_response": "",
                    **cumulative_usage,
                }
                return

            try:
                action = self._extract_action_from_response(full_response)
                break
            except ValueError as e:
                if parse_attempt < MAX_PARSE_RETRIES:
                    logger.warning(
                        f"Worker stream: response was not a valid JSON action "
                        f"(attempt {parse_attempt + 1}/{MAX_PARSE_RETRIES + 1}), "
                        f"asking model to reformat"
                    )
                    # Echo the malformed reply and ask for JSON only. These
                    # corrective messages stay local to this turn — the worker
                    # only stores the final successful exchange in history.
                    messages.append({
                        "role": "assistant",
                        "content": [{"type": "text", "text": full_response}]
                    })
                    # Include the specific failure (e.g. a pydantic validation
                    # message like "left_click needs a ref ... or a
                    # coordinate") — the generic prompt alone only mentions
                    # JSON formatting, which isn't always the actual problem.
                    correction = (
                        f"{PARSE_CORRECTION_PROMPT}\n\n"
                        f"Specifically: {str(e)[:500]}"
                    )
                    messages.append({
                        "role": "user",
                        "content": [{"type": "text", "text": correction}]
                    })
                    continue
                # Yield error event with raw response for debugging
                yield {
                    "type": "error",
                    "error": str(e),
                    "thinking": full_thinking,
                    "raw_response": full_response,
                    **cumulative_usage,
                }
                return

        # Build the full assistant content for storage
        assistant_content = []
        # Preserve the thinking block whenever the turn produced one, even if its
        # text is empty (current models return summarized thinking, and a
        # signature with empty text is still a real block, to be echoed back
        # unchanged on a model that is sent its earlier ones).
        if full_thinking or thinking_signature:
            thinking_block = {"type": "thinking", "thinking": full_thinking}
            if thinking_signature:
                thinking_block["signature"] = thinking_signature
            assistant_content.append(thinking_block)
        assistant_content.append({"type": "text", "text": full_response})

        yield {
            "type": "complete",
            "action": action,
            "thinking": full_thinking,
            "assistant_content": assistant_content,
            "user_content": current_message["content"],
            **cumulative_usage,
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
        }

    def _format_history(self, action_history: list[dict]) -> str:
        """Format action history for prompts.

        Entries are numbered by their absolute position in the flow, the
        same N the stored history stubs carry ("[Turn N — url]",
        worker._history_turn_stub), so the model can match a recap entry to
        its turn once the flow is past 10 actions."""
        if not action_history:
            return ""

        recent = action_history[-10:]  # Last 10 actions
        first_number = len(action_history) - len(recent) + 1
        lines = []
        for i, action in enumerate(recent, first_number):
            action_type = action.get("action_type", "unknown")
            reasoning = action.get("reasoning", "")
            # The worker records where an action ran as page_url (and the
            # navigate target as target_url); "url" is kept as a fallback
            # for older/hand-built history dicts.
            url = action.get("page_url") or action.get("url", "")
            error = action.get("error", "")
            success = action.get("success", True)

            # Build action summary
            status = "✓" if success else "✗"
            line = f"{i}. {status} [{action_type}]"

            # Add relevant details based on action type
            if action_type in ("left_click", "right_click", "double_click", "triple_click", "hover"):
                ref = action.get("ref")
                coordinate = action.get("coordinate")
                if ref:
                    line += f" ref={ref}"
                elif coordinate:
                    line += f" coordinate={coordinate}"
                else:
                    line += " ref=?"
            elif action_type == "type":
                ref = action.get("ref", "?")
                text = action.get("text", "")[:30]
                line += f" ref={ref} text=\"{text}\""
            elif action_type == "navigate":
                nav_url = action.get("target_url") or action.get("url", "")
                if nav_url:
                    # "back"/"forward" have no scheme — simplify_url would
                    # render them as "://back"
                    shown = simplify_url(nav_url) if "://" in nav_url else nav_url
                    line += f" → {shown}"
            elif action_type in ("done", "block"):
                reason = action.get("reason", "")[:50]
                line += f" \"{reason}\""

            if reasoning:
                line += f"\n   {reasoning[:80]}"
            if url:
                line += f"\n   URL: {simplify_url(url)}"
            if error:
                # Crafted corrective messages (duplicate-ref disambiguation,
                # ref-timeout guidance, missing-target instructions) must
                # arrive intact; only raw exception text is truncated hard.
                is_corrective = (
                    action.get("error_corrective")
                    or error.startswith(DUPLICATE_REF_PREFIX)
                )
                max_err = 300 if is_corrective else 100
                line += f"\n   Error: {error[:max_err]}"
            note = action.get("note", "")
            if note:
                # e.g. "Triggered file download: report.pdf" — without this
                # the AI never learns why the screenshot didn't change. The
                # cap fits the longest crafted note (a typed field whose
                # first line is hidden, naming what covers it).
                line += f"\n   Note: {note[:NOTE_MAX_CHARS]}"

            lines.append(line)

        return "\n\n".join(lines)

    def _extract_action_from_response(self, text: str) -> AgentAction:
        """
        Extract JSON action from AI response.

        Args:
            text: Raw AI response text

        Returns:
            Parsed AgentAction

        Raises:
            ValueError: If no valid JSON action found
        """
        text = text.strip()

        # Remember the last ValidationError raised by a candidate that was
        # clearly meant to be the action (a dict carrying "action_type"): if
        # no later candidate parses cleanly, its message — worded as an
        # instruction by AgentAction's validators — is what the parse
        # correction retry should feed back to the model, not a generic
        # "no valid JSON" complaint.
        validation_error: ValidationError | None = None

        def _try_build(data) -> Optional[AgentAction]:
            nonlocal validation_error
            try:
                return AgentAction(**data)
            except TypeError:
                # data isn't a mapping — this candidate isn't the action
                return None
            except ValidationError as e:
                if isinstance(data, dict) and "action_type" in data:
                    validation_error = e
                return None

        # Try to parse as direct JSON. Schema mismatch or non-mapping data
        # means "this candidate isn't the (valid) action", so fall through
        # to the next extraction layer rather than aborting.
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            data = None
        if data is not None:
            action = _try_build(data)
            if action is not None:
                return action

        # Try to extract JSON from markdown code block
        match = re.search(r'```(?:json)?\s*(.*?)\s*```', text, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(1).strip())
            except json.JSONDecodeError:
                data = None
            if data is not None:
                action = _try_build(data)
                if action is not None:
                    return action

        # Fall back to scanning for a JSON object containing "action_type".
        # raw_decode is string-aware, so braces inside string values (e.g.
        # code/CSS snippets quoted in issue descriptions like "missing {
        # before color:red") cannot derail it the way regex matching or
        # naive brace counting could.
        decoder = json.JSONDecoder()
        for key_match in re.finditer(r'"action_type"', text):
            # Try each opening brace before this occurrence, nearest first
            search_end = key_match.start()
            while search_end > 0:
                start = text.rfind('{', 0, search_end)
                if start < 0:
                    break
                try:
                    data, _ = decoder.raw_decode(text, start)
                except json.JSONDecodeError:
                    data = None
                if isinstance(data, dict) and "action_type" in data:
                    # Schema-invalid candidates (e.g. a quoted example or
                    # truncated object) are recorded and scanning continues;
                    # a valid action may still appear later in the response.
                    action = _try_build(data)
                    if action is not None:
                        return action
                search_end = start

        if validation_error is not None:
            # The response DID contain an action object — it just failed
            # schema validation (e.g. a click with neither ref nor
            # coordinate). Surface the validator's own message so the
            # correction retry tells the model exactly what to fix.
            details = "; ".join(
                err.get("msg", "invalid value")
                for err in validation_error.errors()[:3]
            )
            raise ValueError(f"Action JSON failed validation: {details}")

        # Show context in error
        preview = text[:500] if len(text) > 500 else text
        raise ValueError(f"No valid JSON action found in AI response. Response preview:\n{preview}")

    async def analyze_for_supervisor(
        self,
        active_workers: list[dict],
        blocked_workers: list[dict],
        pending_flows: list[dict],
        completed_flows: list[dict],
        issues: list[dict],
        goal: str = "",
        interactive: bool = True,
    ) -> dict:
        """
        Call AI for supervisor decisions.

        Returns parsed action dict with:
        - action: "message" | "stop" | "ask_user" | "unblock" | "skip_flow" | "observe"
        - Plus action-specific fields (worker_id, message, reason, flow_id, etc.)
        """
        # Build context
        context = format_supervisor_context(
            active_workers=active_workers,
            blocked_workers=blocked_workers,
            pending_flows=pending_flows,
            completed_flows=completed_flows,
            issues=issues,
            goal=goal,
            interactive=interactive,
        )

        async def _make_supervisor_request():
            return await self.client.messages.create(
                model=self.model,
                # Headroom for adaptive thinking: its tokens count against
                # max_tokens with no fixed budget, and the newer tokenizer runs
                # ~30% heavier, so give the decision room.
                max_tokens=12000,
                system=[{
                    "type": "text",
                    "text": SUPERVISOR_SYSTEM_PROMPT,
                    "cache_control": CACHE_CONTROL_EPHEMERAL
                }],
                messages=[
                    {
                        "role": "user",
                        "content": context
                    }
                ],
                # Supervisor thinking is never displayed, so no summarized display.
                thinking=_thinking_config(self.model, 5000),
                **_effort_kwargs(self.model),
            )

        response = await self._retry_with_backoff("Supervisor", _make_supervisor_request)

        # Extract token usage
        token_usage = _extract_token_usage(response.usage)

        # Extract text response
        response_text = None
        for block in response.content:
            if block.type == "text":
                response_text = block.text
                break

        if not response_text:
            return {
                "action": "observe",
                "reasoning": "No response from AI",
                **token_usage,
            }

        result = self._parse_supervisor_response(response_text)
        result.update(token_usage)
        return result

    @staticmethod
    def _coerce_supervisor_action(parsed) -> dict | None:
        """Coerce a parsed JSON value into a single action dict.

        The prompt asks for one JSON object, but a more agentic model may emit a
        JSON array of actions (e.g. several skip_flow decisions). The caller does
        ``result.update(...)`` on this, so a bare list would raise AttributeError
        and kill the supervisor cycle. Take the first dict from a list; reject
        anything that isn't a usable action dict.
        """
        if isinstance(parsed, dict):
            return parsed
        if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
            if len(parsed) > 1:
                # The prompt asks for one action per response, so this is rare —
                # but make the drop visible rather than silently losing the tail.
                logger.warning(
                    f"Supervisor returned {len(parsed)} actions in one response; "
                    f"taking the first and dropping {len(parsed) - 1}"
                )
            return parsed[0]
        return None

    def _parse_supervisor_response(self, text: str) -> dict:
        """Parse supervisor response text into action dict."""
        if not text:
            return {"action": "observe", "reasoning": "Empty response"}

        # Try to parse as JSON
        try:
            action = self._coerce_supervisor_action(json.loads(text))
            if action is not None:
                return action
        except json.JSONDecodeError:
            pass

        # Try to extract JSON from markdown code block
        match = re.search(r'```(?:json)?\s*(.*?)\s*```', text, re.DOTALL)
        if match:
            try:
                action = self._coerce_supervisor_action(json.loads(match.group(1).strip()))
                if action is not None:
                    return action
            except json.JSONDecodeError:
                pass

        # Try to find JSON object with brace matching (try each { position)
        search_start = 0
        while search_start < len(text):
            start = text.find('{', search_start)
            if start < 0:
                break
            depth = 0
            for i in range(start, len(text)):
                if text[i] == '{':
                    depth += 1
                elif text[i] == '}':
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(text[start:i + 1])
                        except json.JSONDecodeError:
                            break
            search_start = start + 1

        return {"action": "observe", "reasoning": f"Could not parse response: {text[:200]}"}

    async def generate_synthesis_report(
        self,
        target_url: str,
        duration: str,
        flows_tested: int,
        issues: list[dict],
        completed_flows: list[dict],
        blocked_flows: list[dict] | None = None,
        incomplete_flows: list[dict] | None = None,
        goal: str = "",
        known_issues: str = "",
        previous_report: str = "",
    ) -> dict:
        """
        Generate final QA synthesis report.

        Returns dict with:
            - report: markdown-formatted report string
            - input_tokens: tokens used for input
            - output_tokens: tokens used for output
        """
        # Build context
        context = format_synthesis_context(
            target_url=target_url,
            duration=duration,
            flows_tested=flows_tested,
            issues=issues,
            completed_flows=completed_flows,
            blocked_flows=blocked_flows,
            incomplete_flows=incomplete_flows,
            goal=goal,
            known_issues=known_issues,
            previous_report=previous_report,
        )

        async def _make_synthesis_request():
            # 16000 matches the worker-stream budget: the synthesis report is
            # the product's primary deliverable and large multi-agent runs
            # routinely need more than the old 4000-token cap. max_tokens is a
            # ceiling, not pre-spent — typical reports cost the same as before.
            # Synthesis doesn't need thinking, and it protects the 10% synthesis
            # cost reserve. On adaptive-only models, omitting the param would
            # silently enable adaptive thinking (extra cost + a thinking block
            # ahead of the report), so disable it explicitly —
            # except on models that 400 on "disabled": those get low effort
            # (still some thinking, billed as output) and a larger max_tokens
            # so it can't truncate the report. Haiku 4.5 and legacy models
            # default to no thinking when the param is omitted (Haiku 5.5
            # thinks by default, so it gets "disabled" like Sonnet 5). Same
            # family check as _thinking_config so the two can't drift.
            return await self.client.messages.create(
                model=self.model,
                timeout=SYNTHESIS_TIMEOUT_S,
                system=[{
                    "type": "text",
                    "text": SYNTHESIS_SYSTEM_PROMPT,
                    "cache_control": CACHE_CONTROL_EPHEMERAL
                }],
                messages=[
                    {
                        "role": "user",
                        "content": context
                    }
                ],
                **_synthesis_request_kwargs(self.model),
            )

        response = await self._retry_with_backoff("Synthesis", _make_synthesis_request)

        # Extract token usage
        token_usage = _extract_token_usage(response.usage)

        # Scan for the text block rather than assuming content[0]: with adaptive
        # thinking the response can lead with a thinking block, and content[0]
        # would then be a ThinkingBlock (no .text) — losing the whole report.
        report = next((b.text for b in response.content if b.type == "text"), "")
        if getattr(response, "stop_reason", None) == "refusal":
            # A safety classifier declined the synthesis call itself. The
            # caller then falls back to the non-AI report, which carries no
            # ```qa-verdict``` block, so the deploy gate silently reverts to
            # the RAW worker critical count — a safe fallback, but an
            # invisible one. Name the cause so the null verdict is
            # diagnosable instead of looking like an unexplained fallback.
            #
            # Plausible on a target whose findings text is itself the
            # sensitive content synthesis has to read back. Unlike the worker
            # loop there is nothing useful to retry here (the input is the
            # run's own findings, not something the model can rephrase), so
            # this logs rather than changing control flow.
            logger.warning(
                "Synthesis was declined by a safety classifier "
                "(stop_reason=refusal, category=%s) — falling back to the "
                "non-AI report, so there will be no curated verdict and the "
                "gate will use the raw worker critical count",
                _refusal_category(response) or "not given",
            )
        if response.stop_reason == "max_tokens":
            # Surface truncation instead of silently delivering a report that
            # ends mid-sentence with its tail sections missing.
            logger.warning(
                "Synthesis report hit the max_tokens output limit and was truncated"
            )
            if report.count("```") % 2 == 1:
                # Truncation landed inside a code fence (the prompt asks for
                # fenced repro steps) — close it so the warning renders as a
                # blockquote instead of disappearing into the code block.
                report += "\n```"
            report += (
                "\n\n> **Warning:** This report was truncated at the model's "
                "output token limit — later sections (e.g. Test Coverage, "
                "Recommendations) may be missing."
            )

        return {
            "report": report,
            **token_usage,
        }
