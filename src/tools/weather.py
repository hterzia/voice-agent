"""Weather tool — current conditions via the free open-meteo API (no API key).

Two hops, both keyless:
  1. geocode the place name  -> latitude/longitude
  2. fetch the current forecast at those coordinates

The WMO ``weather_code`` is mapped to a short spoken phrase. Output is a single
plain sentence the LLM turns into a natural voice answer.
"""

from __future__ import annotations

import logging

import httpx

from src.tools.base import ToolError
from src.tools.registry import register_tool

log = logging.getLogger(__name__)

_GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

# WMO weather interpretation codes -> short spoken descriptions.
# https://open-meteo.com/en/docs (WMO Weather interpretation codes, WW)
_WEATHER_CODES: dict[int, str] = {
    0: "clear sky",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "foggy",
    48: "depositing rime fog",
    51: "light drizzle",
    53: "moderate drizzle",
    55: "dense drizzle",
    56: "light freezing drizzle",
    57: "dense freezing drizzle",
    61: "light rain",
    63: "moderate rain",
    65: "heavy rain",
    66: "light freezing rain",
    67: "heavy freezing rain",
    71: "light snow",
    73: "moderate snow",
    75: "heavy snow",
    77: "snow grains",
    80: "light rain showers",
    81: "moderate rain showers",
    82: "violent rain showers",
    85: "light snow showers",
    86: "heavy snow showers",
    95: "thunderstorm",
    96: "thunderstorm with light hail",
    99: "thunderstorm with heavy hail",
}


def describe_weather_code(code: int) -> str:
    """Map a WMO weather code to a short human phrase (default: ``"unknown"``)."""
    return _WEATHER_CODES.get(int(code), "unknown conditions")


class WeatherTool:
    """Current weather for a city/place via open-meteo (keyless)."""

    name = "weather"
    description = "Get the current weather for a city, town, or place by name."
    parameters = {
        "type": "object",
        "properties": {
            "location": {
                "type": "string",
                "description": "City or place name, e.g. 'Tokyo' or 'Paris, France'.",
            }
        },
        "required": ["location"],
    }

    def __init__(self, config=None, client: httpx.AsyncClient | None = None) -> None:
        timeout = float(getattr(config, "request_timeout_s", 8.0)) if config else 8.0
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=timeout)

    async def run(self, args: dict) -> str:
        location = (args or {}).get("location") or args.get("city") or args.get("query")
        if not location or not str(location).strip():
            raise ToolError("no location was provided")
        location = str(location).strip()

        # --- 1. Geocode ---
        try:
            geo = await self._client.get(
                _GEOCODE_URL,
                params={"name": location, "count": 1, "language": "en", "format": "json"},
            )
            geo.raise_for_status()
            geo_data = geo.json()
        except httpx.HTTPError as exc:
            raise ToolError(f"could not reach the geocoding service ({exc})") from exc

        results = geo_data.get("results") or []
        if not results:
            raise ToolError(f"could not find a place called '{location}'")
        place = results[0]
        lat, lon = place.get("latitude"), place.get("longitude")
        pretty = ", ".join(p for p in (place.get("name"), place.get("country")) if p) or location

        # --- 2. Forecast ---
        try:
            fc = await self._client.get(
                _FORECAST_URL,
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "current": "temperature_2m,weather_code,wind_speed_10m",
                },
            )
            fc.raise_for_status()
            fc_data = fc.json()
        except httpx.HTTPError as exc:
            raise ToolError(f"could not reach the weather service ({exc})") from exc

        current = fc_data.get("current") or {}
        units = fc_data.get("current_units") or {}
        if "temperature_2m" not in current:
            raise ToolError(f"no current weather available for {pretty}")

        temp = current.get("temperature_2m")
        temp_unit = units.get("temperature_2m", "°C")
        wind = current.get("wind_speed_10m")
        wind_unit = units.get("wind_speed_10m", "km/h")
        desc = describe_weather_code(current.get("weather_code", -1))

        parts = [f"Current weather in {pretty}: {desc}, {temp}{temp_unit}"]
        if wind is not None:
            parts.append(f"wind {wind} {wind_unit}")
        result = ", ".join(parts) + "."
        log.info("weather(%s) -> %s", location, result)
        return result

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


# Self-register with the tool registry.
register_tool("weather", lambda config=None: WeatherTool(config))
