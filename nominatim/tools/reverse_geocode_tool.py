"""ReverseGeocodeTool — reverse geocoding via Nominatim (OpenStreetMap).

Converts a ``(latitude, longitude)`` pair into a human-readable address using
the public Nominatim service. No API key or signup required.

Nominatim usage policy:
- A recognizable User-Agent is mandatory.
- At most 1 request per second. For personal use we do not apply an explicit
  rate limiter; the LLM does not fire back-to-back calls.

Ref: https://operations.osmfoundation.org/policies/nominatim/
"""

from __future__ import annotations

import json
import logging
from typing import Any

import httpx

from inaki.tools import ITool, ToolResult

logger = logging.getLogger(__name__)

_ENDPOINT = "https://nominatim.openstreetmap.org/reverse"
_USER_AGENT = "inaki/2.0"
_HTTP_TIMEOUT = 10.0
_DEFAULT_LANGUAGE = "es"


class ReverseGeocodeTool(ITool):
    name = "reverse_geocode"
    description = (
        "Converts a (latitude, longitude) coordinate into a human-readable address "
        "using OpenStreetMap Nominatim. Useful when the user shares a location "
        "({GPS:lat,lon} format) and you need the street, city, country, or other "
        "address components for that position."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "latitude": {
                "type": "number",
                "description": "Latitude in decimal degrees (e.g. 43.251412).",
            },
            "longitude": {
                "type": "number",
                "description": "Longitude in decimal degrees (e.g. 2.301256).",
            },
            "language": {
                "type": "string",
                "description": (
                    "Preferred language for the returned address (e.g. 'es', 'en'). "
                    "Defaults to 'es'."
                ),
            },
        },
        "required": ["latitude", "longitude"],
    }

    async def execute(  # type: ignore[override]
        self,
        latitude: float,
        longitude: float,
        language: str | None = None,
        **_: Any,
    ) -> ToolResult:
        params = {
            "lat": latitude,
            "lon": longitude,
            "format": "jsonv2",
            "addressdetails": 1,
        }
        headers = {
            "User-Agent": _USER_AGENT,
            "Accept-Language": language or _DEFAULT_LANGUAGE,
        }

        logger.info(
            "ReverseGeocodeTool: lat=%s lon=%s lang=%s",
            latitude,
            longitude,
            headers["Accept-Language"],
        )

        try:
            async with httpx.AsyncClient(timeout=_HTTP_TIMEOUT) as client:
                resp = await client.get(_ENDPOINT, params=params, headers=headers)
        except httpx.TimeoutException:
            return ToolResult(
                tool_name=self.name,
                output=f"Timeout ({_HTTP_TIMEOUT}s) calling Nominatim",
                success=False,
                error="timeout",
            )
        except httpx.HTTPError as exc:
            return ToolResult(
                tool_name=self.name,
                output=f"Network error calling Nominatim: {exc}",
                success=False,
                error=str(exc),
            )

        if resp.status_code == 429:
            return ToolResult(
                tool_name=self.name,
                output="Nominatim rate-limited (429). Wait a few seconds before retrying.",
                success=False,
                error="rate_limited",
            )
        if resp.status_code >= 500:
            return ToolResult(
                tool_name=self.name,
                output=f"Nominatim returned error {resp.status_code}.",
                success=False,
                error=f"http_{resp.status_code}",
            )
        if resp.status_code != 200:
            return ToolResult(
                tool_name=self.name,
                output=f"Nominatim returned status {resp.status_code}: {resp.text[:200]}",
                success=False,
                error=f"http_{resp.status_code}",
            )

        try:
            data = resp.json()
        except ValueError as exc:
            return ToolResult(
                tool_name=self.name,
                output=f"Non-JSON response from Nominatim: {exc}",
                success=False,
                error="invalid_json",
            )

        # Nominatim returns {"error": "Unable to geocode"} for coordinates with no match
        # (e.g. mid-ocean).
        if isinstance(data, dict) and data.get("error"):
            return ToolResult(
                tool_name=self.name,
                output=f"No result for ({latitude}, {longitude}): {data['error']}",
                success=False,
                error="not_found",
            )

        resumen = {
            "display_name": data.get("display_name"),
            "address": data.get("address", {}),
            "addresstype": data.get("addresstype"),
            "lat": data.get("lat"),
            "lon": data.get("lon"),
        }

        return ToolResult(
            tool_name=self.name,
            output=json.dumps(resumen, ensure_ascii=False, indent=2),
            success=True,
        )
