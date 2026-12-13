"""Async cloud client supporting single-lane and parallel multi-provider sharded fan-out."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import AsyncIterator
from typing import Literal

import httpx

from config import settings
from engines.chrome_bridge import BridgeTimeoutError, chrome_bridge

logger = logging.getLogger(__name__)

CloudLane = Literal["CLOUD_FAST", "CLOUD_HEAVY"]

BLIND_CLOUD_SYSTEM_PROMPT = (
    "You are a stateless cloud reasoning engine. "
    "You are receiving an anonymized, minimal query with no personal data. "
    "Provide clear, structured, high-signal reasoning and recommendations."
)


class CloudWatchdogError(RuntimeError):
    """Raised when a cloud call times out or fails, triggering explicit timeout or fallback."""

    def __init__(self, message: str, diagnostic: str = "cloud_error") -> None:
        super().__init__(message)
        self.diagnostic = diagnostic


def split_prompt_into_shards(sanitized_payload: str, max_shards: int = 3) -> list[str]:
    """Split a multi-part scrubbed prompt into independent sub-prompts for privacy sharding.

    - If the prompt has numbered items (`1. ... 2. ... 3. ...`), each item becomes a shard
      carrying only the brief shared context header so NO single provider sees every question.
    - Otherwise, if there are multiple sentences, splits into balanced sub-queries.
    - For short atomic prompts, returns the prompt itself so multiple providers can be
      queried for consensus/ensemble synthesis.
    """
    text = sanitized_payload.strip()
    if max_shards <= 1 or not text:
        return [text]

    # Try numbered task splitting: "1. ... 2. ... 3. ..."
    numbered = re.split(r"(?:^|\n|\s)(?=\d+\.\s+)", text)
    numbered = [part.strip() for part in numbered if part.strip()]
    if len(numbered) >= 3:
        # First chunk before "1." is shared context (if it doesn't start with "1.")
        if not re.match(r"^\d+\.\s+", numbered[0]):
            header = numbered[0]
            items = numbered[1:]
        else:
            header = ""
            items = numbered

        if len(items) >= 2:
            shards: list[str] = []
            for item in items[:max_shards]:
                shard = f"{header}\n\nFocus ONLY on this sub-task:\n{item}".strip() if header else item
                shards.append(shard)
            return shards

    # Fallback: split by sentences into up to `max_shards` balanced parts if long enough
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    if len(sentences) >= 4:
        chunk_size = max(1, (len(sentences) + max_shards - 1) // max_shards)
        shards = [
            " ".join(sentences[i : i + chunk_size]).strip()
            for i in range(0, len(sentences), chunk_size)
        ][:max_shards]
        if len(shards) >= 2:
            return shards

    # Atomic prompt: send to multiple providers for consensus synthesis
    return [text]


class CloudInferenceClient:
    """Async client for CLOUD_FAST and CLOUD_HEAVY via API, Chrome Bridge, or Multi-Provider Fan-Out."""

    def _lane_config(self, lane: CloudLane) -> tuple[str, str, str]:
        if lane == "CLOUD_HEAVY":
            return (
                settings.CLOUD_HEAVY_URL.rstrip("/"),
                settings.CLOUD_HEAVY_MODEL,
                settings.CLOUD_HEAVY_API_KEY,
            )
        return (
            settings.CLOUD_FAST_URL.rstrip("/"),
            settings.CLOUD_FAST_MODEL,
            settings.CLOUD_FAST_API_KEY,
        )

    async def _call_openai_compat(
        self,
        base_url: str,
        model_name: str,
        api_key: str,
        sanitized_payload: str,
        temperature: float,
        max_tokens: int,
        label_prefix: str,
    ) -> tuple[str, str]:
        if not api_key or not base_url or not model_name:
            raise CloudWatchdogError(f"Missing URL/model/API key for {label_prefix}.")

        timeout = httpx.Timeout(settings.CLOUD_TIMEOUT_SECONDS)
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        body = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": BLIND_CLOUD_SYSTEM_PROMPT},
                {"role": "user", "content": sanitized_payload},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }

        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.post(
                    f"{base_url.rstrip('/')}/chat/completions",
                    headers=headers,
                    json=body,
                )
                resp.raise_for_status()
                data = resp.json()
        except httpx.TimeoutException as exc:
            logger.warning(
                "Cloud watchdog triggered: %s (%s) exceeded %.1fs timeout.",
                label_prefix,
                model_name,
                settings.CLOUD_TIMEOUT_SECONDS,
            )
            raise CloudWatchdogError(
                f"{label_prefix} timed out after {settings.CLOUD_TIMEOUT_SECONDS}s."
            ) from exc
        except httpx.HTTPError as exc:
            logger.warning("%s (%s) HTTP error: %s", label_prefix, model_name, exc)
            raise CloudWatchdogError(f"{label_prefix} HTTP error: {exc}") from exc
        except Exception as exc:
            logger.warning("%s (%s) unexpected error: %s", label_prefix, model_name, exc)
            raise CloudWatchdogError(f"{label_prefix} error: {exc}") from exc

        choices = data.get("choices", [])
        if not choices:
            raise CloudWatchdogError(f"{label_prefix} returned empty choices.")

        content = str(choices[0].get("message", {}).get("content", "")).strip()
        if not content:
            raise CloudWatchdogError(f"{label_prefix} returned empty response content.")

        return content, f"{label_prefix}:{model_name}"

    async def _complete_via_api(
        self,
        lane: CloudLane,
        sanitized_payload: str,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, str, str]:
        base_url, model_name, api_key = self._lane_config(lane)
        content, label = await self._call_openai_compat(
            base_url=base_url,
            model_name=model_name,
            api_key=api_key,
            sanitized_payload=sanitized_payload,
            temperature=temperature,
            max_tokens=max_tokens,
            label_prefix=lane.lower(),
        )
        return content, label, "api"

    async def complete_sanitized(
        self,
        lane: CloudLane,
        sanitized_payload: str,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> tuple[str, str, str]:
        """Send ONLY `sanitized_payload` via Chrome Bridge or Cloud API."""
        if settings.CLOUD_TRANSPORT == "bridge":
            try:
                content, label = await chrome_bridge.submit_and_wait(
                    sanitized_payload=sanitized_payload,
                    lane=lane,
                    target=settings.BRIDGE_TARGET,
                    timeout_seconds=settings.BRIDGE_TIMEOUT_SECONDS,
                )
                return content, label, f"bridge:{settings.BRIDGE_TARGET}"
            except BridgeTimeoutError as exc:
                logger.warning(
                    "Chrome Bridge failed (%s); attempting cloud API fallback if configured.",
                    exc,
                )
                _, _, api_key = self._lane_config(lane)
                if api_key:
                    content, label, _ = await self._complete_via_api(
                        lane=lane,
                        sanitized_payload=sanitized_payload,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )
                    return content, label, "api_fallback"
                raise CloudWatchdogError(str(exc), diagnostic=exc.diagnostic) from exc

        return await self._complete_via_api(
            lane=lane,
            sanitized_payload=sanitized_payload,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    async def stream_sanitized(
        self,
        lane: CloudLane,
        sanitized_payload: str,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> AsyncIterator[tuple[str, str, str]]:
        """Stream `(delta, engine_label, transport_used)` live from Chrome Bridge or API.

        When `CLOUD_TRANSPORT == "bridge"`, yields incremental text deltas as the
        Chrome Extension streams chunks via `POST /bridge/chunk`. Falls back to the
        cloud API if the bridge times out and an API key is configured.
        """
        if settings.CLOUD_TRANSPORT == "bridge":
            transport_tag = f"bridge:{settings.BRIDGE_TARGET}"
            streamed_any = False
            try:
                async for delta, label in chrome_bridge.submit_and_stream(
                    sanitized_payload=sanitized_payload,
                    lane=lane,
                    target=settings.BRIDGE_TARGET,
                    timeout_seconds=settings.BRIDGE_TIMEOUT_SECONDS,
                ):
                    streamed_any = True
                    yield delta, label, transport_tag
                return
            except BridgeTimeoutError as exc:
                if streamed_any:
                    raise CloudWatchdogError(str(exc), diagnostic=exc.diagnostic) from exc
                logger.warning(
                    "Chrome Bridge stream failed (%s); attempting cloud API fallback if configured.",
                    exc,
                )
                _, _, api_key = self._lane_config(lane)
                if api_key:
                    content, label, _ = await self._complete_via_api(
                        lane=lane,
                        sanitized_payload=sanitized_payload,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )
                    yield content, label, "api_fallback"
                    return
                raise CloudWatchdogError(str(exc), diagnostic=exc.diagnostic) from exc

        content, label, transport = await self._complete_via_api(
            lane=lane,
            sanitized_payload=sanitized_payload,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        yield content, label, transport

    async def complete_fanout(
        self,
        lane: CloudLane,
        sanitized_payload: str,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> tuple[str, str, str]:
        """Split `sanitized_payload` into shards and dispatch across multiple providers in parallel.

        - In `bridge` mode: dispatches shards across `BRIDGE_TARGETS` (e.g. gemini, chatgpt, deepseek).
        - In `api` mode: dispatches across primary lane + secondary/fast API if configured.
        Returns a combined multi-provider synthesis bundle for local Bottom-Bread merging.
        """
        tasks: list[asyncio.Task[tuple[str, str]]] = []

        if settings.CLOUD_TRANSPORT == "bridge":
            targets = [
                t.strip().lower()
                for t in settings.BRIDGE_TARGETS.split(",")
                if t.strip()
            ] or [settings.BRIDGE_TARGET]
            shards = split_prompt_into_shards(sanitized_payload, max_shards=len(targets))

            for idx, target in enumerate(targets):
                shard_prompt = shards[idx % len(shards)]
                tasks.append(
                    asyncio.create_task(
                        chrome_bridge.submit_and_wait(
                            sanitized_payload=shard_prompt,
                            lane=lane,
                            target=target,
                            timeout_seconds=settings.BRIDGE_TIMEOUT_SECONDS,
                        )
                    )
                )
            transport_tag = f"bridge_fanout:{'+'.join(targets)}"
        else:
            endpoints: list[tuple[str, str, str, str]] = []
            u1, m1, k1 = self._lane_config(lane)
            if u1 and m1 and k1:
                endpoints.append((u1, m1, k1, lane.lower()))
            if (
                settings.CLOUD_SECONDARY_URL
                and settings.CLOUD_SECONDARY_MODEL
                and settings.CLOUD_SECONDARY_API_KEY
            ):
                endpoints.append(
                    (
                        settings.CLOUD_SECONDARY_URL,
                        settings.CLOUD_SECONDARY_MODEL,
                        settings.CLOUD_SECONDARY_API_KEY,
                        "secondary",
                    )
                )
            elif lane == "CLOUD_HEAVY" and settings.CLOUD_FAST_API_KEY and settings.CLOUD_FAST_MODEL != m1:
                endpoints.append(
                    (
                        settings.CLOUD_FAST_URL,
                        settings.CLOUD_FAST_MODEL,
                        settings.CLOUD_FAST_API_KEY,
                        "cloud_fast",
                    )
                )

            if not endpoints:
                raise CloudWatchdogError("No cloud API endpoints configured for fan-out.")

            shards = split_prompt_into_shards(sanitized_payload, max_shards=len(endpoints))
            for idx, (url, model, key, prefix) in enumerate(endpoints):
                shard_prompt = shards[idx % len(shards)]
                tasks.append(
                    asyncio.create_task(
                        self._call_openai_compat(
                            base_url=url,
                            model_name=model,
                            api_key=key,
                            sanitized_payload=shard_prompt,
                            temperature=temperature,
                            max_tokens=max_tokens,
                            label_prefix=prefix,
                        )
                    )
                )
            transport_tag = f"api_fanout:{len(endpoints)}"

        results = await asyncio.gather(*tasks, return_exceptions=True)

        succeeded: list[tuple[str, str]] = []
        errors: list[str] = []
        for res in results:
            if isinstance(res, Exception):
                errors.append(str(res))
            else:
                succeeded.append(res)

        if not succeeded:
            raise CloudWatchdogError(
                f"All fan-out providers failed: {'; '.join(errors[:3])}"
            )

        if len(succeeded) == 1:
            content, label = succeeded[0]
            return content, label, transport_tag

        sections = [
            f"### Provider {idx} ({label})\n{content}"
            for idx, (content, label) in enumerate(succeeded, start=1)
        ]
        combined = "\n\n---\n\n".join(sections)
        labels = "+".join(label for _, label in succeeded)
        return combined, f"fanout[{labels}]", transport_tag


cloud_client = CloudInferenceClient()
