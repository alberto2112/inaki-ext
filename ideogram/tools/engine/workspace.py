"""Resolución del workspace para Ideogram.

Lee ``workspace.path`` desde ``<instance home>/config/global.yaml``. Las imágenes
generadas van a ``<workspace>/ideogram`` y los paths relativos de las imágenes
fuente (``edit``) se resuelven contra ``<workspace>``. Sin config, el default es
``~/inaki-workspace`` (el mismo default del schema).

El home se resuelve con ``inaki.config.home.get_inaki_home()`` en tiempo de
LLAMADA, no de import: el bootstrap fija el home (``--home`` / ``INAKI_HOME``)
antes de cargar config, y una constante de módulo se congelaría con el valor
previo. ``ext/`` no está bajo import-linter, así que importar ``inaki.config``
desde acá es legal.

Limitación conocida: una tool de extensión no sabe para qué agente corre, así
que un ``workspace.path`` pisado en ``agents/{id}.yaml`` no se ve desde acá.
"""

from __future__ import annotations

from pathlib import Path

import yaml

_DEFAULT_WORKSPACE = Path.home() / "inaki-workspace"
_SUBDIR = "ideogram"


def resolve_output_dir() -> Path:
    """Devuelve ``$workspace/ideogram`` creando la carpeta si no existe."""
    target = resolve_workspace_root() / _SUBDIR
    target.mkdir(parents=True, exist_ok=True)
    return target


def resolve_workspace_root() -> Path:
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


def _global_config_path() -> Path:
    from inaki.config.home import get_inaki_home

    return get_inaki_home() / "config" / "global.yaml"
