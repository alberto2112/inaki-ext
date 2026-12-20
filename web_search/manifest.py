"""Manifest de la extensión web_search."""

from __future__ import annotations

from ext.web_search.tools.web_search_tool import WebSearchTool

TOOLS = [WebSearchTool]
SKILLS: list[str] = []
