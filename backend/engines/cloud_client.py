"""Async cloud client supporting both OpenAI/Gemini APIs and the Zero-API Chrome Bridge."""

from __future__ import annotations

import logging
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
    """Raised when a cloud call times out or fails, triggering local fallback."""


class CloudInferenceClient:
    """Async client for CLOUD_FAST and CLOUD_HEAVY via API or Zero-API Chrome Bridge."""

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

    async def _complete_via_api(
        self,
        lane: CloudLane,
        sanitized_payload: str,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, str, str]:
        """Call OpenAI/Gemini-compatible cloud endpoint under a hard 15s timeout watchdog."""
        base_url, model_name, api_key = self._lane_config(lane)
        if not api_key:
            raise CloudWatchdogError(
                f"No API key configured for {lane} (set {lane}_API_KEY in .env)."
            )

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
                    f"{base_url}/chat/completions",
                    headers=headers,
                    json=body,
                )
                resp.raise_for_status()
                data = resp.json()
        except httpx.TimeoutException as exc:
            logger.warning(
                "Cloud watchdog triggered: %s (%s) exceeded %.1fs timeout.",
                lane,
                model_name,
                settings.CLOUD_TIMEOUT_SECONDS,
            )
            raise CloudWatchdogError(
                f"Cloud {lane} timed out after {settings.CLOUD_TIMEOUT_SECONDS}s."
            ) from exc
        except httpx.HTTPError as exc:
            logger.warning("Cloud %s (%s) HTTP error: %s", lane, model_name, exc)
            raise CloudWatchdogError(f"Cloud {lane} HTTP error: {exc}") from exc
        except Exception as exc:
            logger.warning("Cloud %s (%s) unexpected error: %s", lane, model_name, exc)
            raise CloudWatchdogError(f"Cloud {lane} error: {exc}") from exc

        choices = data.get("choices", [])
        if not choices:
            raise CloudWatchdogError(f"Cloud {lane} returned empty choices.")

        content = str(choices[0].get("message", {}).get("content", "")).strip()
        if not content:
            raise CloudWatchdogError(f"Cloud {lane} returned empty response content.")

        return content, f"{lane.lower()}:{model_name}", "api"

    async def complete_sanitized(
        self,
        lane: CloudLane,
        sanitized_payload: str,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> tuple[str, str, str]:
        """Send ONLY `sanitized_payload` via Chrome Bridge or Cloud API.

        Returns:
            (cloud_answer_text, engine_label, transport_used)
        Raises:
            CloudWatchdogError: when transport fails/times out and no fallback API key is available.
        """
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
                raise CloudWatchdogError(str(exc)) from exc

        return await self._complete_via_api(
            lane=lane,
            sanitized_payload=sanitized_payload,
            temperature=temperature,
            max_tokens=max_tokens,
        )


cloud_client = CloudInferenceClient()
