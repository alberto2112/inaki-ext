"""Resolución del directorio de descargas para Treblo.

Lee ``workspace.path`` desde ``<instance home>/config/global.yaml`` y devuelve
``<workspace>/treblo``. Si el config no existe o no define el workspace, usa el
default ``~/inaki-workspace/treblo``. La carpeta se crea bajo demanda.

El home se resuelve con ``inaki.config.home.get_inaki_home()``, así la extensión
respeta ``--home`` / ``INAKI_HOME``. ``ext/`` no está bajo import-linter, así que
importar ``inaki.config`` desde acá es legal.

La resolución es en tiempo de LLAMADA, no de import: el bootstrap fija el home
antes de cargar config, y una constante a nivel de módulo se congelaría con el
valor previo.
"""

from __future__ import annotations

from pathlib import Path

import yaml

_DEFAULT_WORKSPACE = Path.home() / "inaki-workspace"
_SUBDIR = "treblo"


def resolve_download_dir() -> Path:
    """Devuelve ``$workspace/treblo`` creando la carpeta si no existe."""
    target = _read_workspace_path() / _SUBDIR
    target.mkdir(parents=True, exist_ok=True)
    return target


def _global_config_path() -> Path:
    from inaki.config.home import get_inaki_home

    return get_inaki_home() / "config" / "global.yaml"


def _read_workspace_path() -> Path:
    config_path = _global_config_path()
    if not config_path.exists():
        return _DEFAULT_WORKSPACE
    try:
        with config_path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    except (OSError, yaml.YAMLError):
        return _DEFAULT_WORKSPACE
    raw = ((data.get("workspace") or {}).get("path")) or str(_DEFAULT_WORKSPACE)
    return Path(str(raw)).expanduser()
