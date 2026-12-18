"""Almacén de configuración para Treblo — wrapper del Tool Config Protocol.

Las credenciales viven en el bloque ``tool_config.treblo`` de
``<instance home>/config/tool_config.yaml`` — el fichero propio del store, NO
``global.secrets.yaml`` (que es del operador y el daemon no pisa). Solo
``api_key`` se cifra en reposo (prefijo ``enc:``); el resto queda en plano y
auditable.

Layout YAML::

    tool_config:
      treblo:
        api_key: "enc:gAAAAABh..."
        base_url: https://api.treblo.com/v1
        default_model_version: v3
        default_output_format: mp3
"""

from __future__ import annotations

from typing import Any

from inaki.tools import IToolConfigStore

_NAMESPACE = "treblo"
_SENSITIVE_FIELDS: frozenset[str] = frozenset({"api_key"})


class TrebloConfigStore:
    """API load/save/exists/masked sobre el Tool Config Protocol."""

    def __init__(self, store: IToolConfigStore) -> None:
        self._store = store

    def load(self) -> dict[str, Any]:
        """Config con campos sensibles descifrados. Dict vacío si no hay nada."""
        return self._store.get(_NAMESPACE)

    def save(self, data: dict[str, Any]) -> None:
        """Mergea sobre la config existente y persiste (api_key cifrada)."""
        self._store.set(_NAMESPACE, data, sensitive=_SENSITIVE_FIELDS)

    def exists(self) -> bool:
        return bool(self._store.get(_NAMESPACE))

    def masked(self) -> dict[str, Any]:
        """Config con campos sensibles enmascarados (para show_config)."""
        return self._store.masked(_NAMESPACE)
