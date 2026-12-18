"""Almacén de configuración para Ideogram — wrapper del Tool Config Protocol.

Las credenciales viven en el bloque ``tool_config.ideogram`` de
``<instance home>/config/tool_config.yaml``. Solo ``api_key`` se cifra en reposo
(prefijo ``enc:``); el resto queda en plano y auditable.

Layout YAML::

    tool_config:
      ideogram:
        api_key: "enc:gAAAAABh..."
        base_url: https://api.ideogram.ai
        default_quality: high
        default_size: 1024x1024
"""

from __future__ import annotations

from typing import Any

from inaki.tools import IToolConfigStore

_NAMESPACE = "ideogram"
_SENSITIVE_FIELDS: frozenset[str] = frozenset({"api_key"})


class IdeogramConfigStore:
    """API load/save/masked sobre el Tool Config Protocol."""

    def __init__(self, store: IToolConfigStore) -> None:
        self._store = store

    def load(self) -> dict[str, Any]:
        """Config con campos sensibles descifrados. Dict vacío si no hay nada."""
        return self._store.get(_NAMESPACE)

    def save(self, data: dict[str, Any]) -> None:
        """Mergea sobre la config existente y persiste (api_key cifrada)."""
        self._store.set(_NAMESPACE, data, sensitive=_SENSITIVE_FIELDS)

    def masked(self) -> dict[str, Any]:
        """Config con campos sensibles enmascarados (para show_config)."""
        return self._store.masked(_NAMESPACE)
