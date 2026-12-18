"""Manifest de la extensión nominatim."""

from __future__ import annotations

from ext.nominatim.tools.reverse_geocode_tool import ReverseGeocodeTool

TOOLS = [ReverseGeocodeTool]
SKILLS = ["nominatim.yaml"]
