"""CreateToolTool — meta-tool que genera nuevas tools en el sistema de extensiones."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from inaki.tools import ITool, ToolResult

logger = logging.getLogger(__name__)

EXT_DIR = Path.home() / ".inaki" / "ext"

TOOL_TEMPLATE = '''"""%s — %s"""

from __future__ import annotations

import logging

from inaki.tools import ITool, ToolResult

logger = logging.getLogger(__name__)


class %s(ITool):
    name = "%s"
    description = %s
    parameters_schema = %s

    async def execute(self, **kwargs) -> ToolResult:
        # TODO: implementa aquí la lógica de %s
        raise NotImplementedError("Implementa aquí la lógica de %s")
'''

# Scaffold con Tool Config Protocol (ver core/ports/outbound/tool_config_port.py):
# la tool generada declara config_namespace, recibe el store inyectado por el
# container, y expone configure/show_config para que el usuario cargue las
# credenciales conversando — el patrón de web_search_tool.py.
TOOL_TEMPLATE_CON_CONFIG = '''"""%(tool_name)s — %(description_doc)s

Tool generada por create_tool con Tool Config Protocol: las credenciales se
configuran conversando (operation=configure) y persisten cifradas en
``tool_config.%(tool_name)s`` de ``global.secrets.yaml``.
"""

from __future__ import annotations

import logging
from typing import Any

from inaki.tools import IToolConfigStore
from inaki.tools import ITool, ToolResult

logger = logging.getLogger(__name__)

# Campos cifrados en reposo (enc:) — el resto de _CONFIG_FIELDS queda en plano.
_SENSITIVE_FIELDS: frozenset[str] = frozenset(%(sensitive_fields)s)
# Campos que acepta operation=configure.
_CONFIG_FIELDS: tuple[str, ...] = %(config_fields)s


class %(class_name)s(ITool):
    name = "%(tool_name)s"
    description = %(description)s
    config_namespace = "%(tool_name)s"
    parameters_schema = %(schema)s

    def __init__(self, config_store: IToolConfigStore) -> None:
        self._config_store = config_store

    async def execute(self, **kwargs: Any) -> ToolResult:
        operation = str(kwargs.get("operation") or "run").strip().lower()
        try:
            if operation == "configure":
                return self._do_configure(kwargs)
            if operation == "show_config":
                return self._do_show_config()
            if operation == "run":
                return await self._do_run(kwargs)
            return self._error(
                f"Operación desconocida: '{operation}'. Usá 'run', 'configure' o 'show_config'."
            )
        except Exception as exc:
            logger.exception("%(class_name)s error")
            return self._error(f"Error interno: {exc}", error=str(exc))

    async def _do_run(self, params: dict[str, Any]) -> ToolResult:
        config = self._config_store.get(self.config_namespace)
        faltantes = sorted(c for c in _SENSITIVE_FIELDS if not config.get(c))
        if faltantes:
            return self._error(
                "CONFIGURATION REQUIRED: faltan credenciales: " + ", ".join(faltantes) + ". "
                "NO REINTENTES esta operación. Pedile los valores al usuario y llamá a "
                "esta misma tool con operation='configure'."
            )
        # TODO: implementa aquí la lógica de %(tool_name)s.
        # Las credenciales y defaults configurados están en `config` (dict).
        raise NotImplementedError("Implementa aquí la lógica de %(tool_name)s")

    def _do_configure(self, params: dict[str, Any]) -> ToolResult:
        data = {c: params.get(c) for c in _CONFIG_FIELDS if params.get(c) not in (None, "")}
        if not data:
            return self._error(
                "No se proveyeron campos. Configurables: " + ", ".join(_CONFIG_FIELDS) + "."
            )
        self._config_store.set(self.config_namespace, data, sensitive=_SENSITIVE_FIELDS)
        return ToolResult(
            tool_name=self.name,
            output=(
                f"Configuración guardada. Campos actualizados: {sorted(data)}. "
                "Ya podés usar operation='run'."
            ),
            success=True,
        )

    def _do_show_config(self) -> ToolResult:
        masked = self._config_store.masked(self.config_namespace)
        if not masked:
            return ToolResult(
                tool_name=self.name,
                output="Sin configuración. Usá operation='configure' para cargarla.",
                success=True,
            )
        lines = [f"{k}: {v}" for k, v in masked.items()]
        return ToolResult(
            tool_name=self.name,
            output="Configuración actual:\\n" + "\\n".join(lines),
            success=True,
        )

    def _error(self, message: str, error: str | None = None) -> ToolResult:
        return ToolResult(
            tool_name=self.name,
            output=message,
            success=False,
            error=error or message,
        )
'''

MANIFEST_TEMPLATE = '''"""Manifest de la extensión %s."""
from __future__ import annotations

from ext.%s.tools.%s import %s

TOOLS = [%s]
SKILLS = %s
'''


class CreateToolTool(ITool):
    name = "create_tool"
    description = (
        "Crea una nueva extensión (tool + opcionalmente skill) en ~/.inaki/ext/. "
        "Genera todo el scaffolding: manifest.py, tool Python, __init__.py, y "
        "opcionalmente el YAML de skill. La tool generada queda con un execute() "
        "placeholder listo para que un desarrollador lo implemente. "
        "Si la tool necesita credenciales (API keys, tokens, passwords), pasá "
        "'credential_fields' — el scaffold adopta el Tool Config Protocol: el "
        "usuario podrá configurarlas conversando (operation=configure) y se "
        "persisten cifradas en global.secrets.yaml."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "new_tool_name": {
                "type": "string",
                "description": "Nombre de la tool en snake_case (ej: 'mi_nueva_tool'). También se usará como nombre del archivo .py y como valor de la propiedad 'name' en la clase.",
            },
            "tool_description": {
                "type": "string",
                "description": "Descripción de la tool, una frase clara de para qué sirve.",
            },
            "parameters_schema": {
                "type": "object",
                "description": "JSON Schema de los parámetros que aceptará la tool (dict de Python, no string). Mínimo debe tener 'type': 'object' y 'properties'.",
            },
            "extension_name": {
                "type": "string",
                "description": "Nombre del directorio de la extensión (snake_case). Si no se proporciona, se usa el mismo que new_tool_name.",
            },
            "skill_instructions": {
                "type": "string",
                "description": "Instrucciones markdown para la skill. Si se proporciona, se genera también el archivo YAML de skill.",
            },
            "credential_fields": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Campos de credenciales SENSIBLES que la tool necesita "
                    "(ej: ['api_key']). Si se especifica, el scaffold adopta el "
                    "Tool Config Protocol: operations configure/show_config, "
                    "persistencia cifrada, y chequeo CONFIGURATION REQUIRED."
                ),
            },
            "config_fields": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Campos de configuración NO sensibles adicionales que acepta "
                    "operation=configure (ej: ['base_url', 'max_results']). Solo "
                    "tiene efecto junto con credential_fields."
                ),
            },
        },
        "required": ["new_tool_name", "tool_description", "parameters_schema"],
    }

    async def execute(self, **kwargs) -> ToolResult:
        # Usamos new_tool_name para evitar colisión con tool_name del registry
        tool_name = kwargs.get("new_tool_name")
        tool_description = kwargs.get("tool_description")
        parameters_schema = kwargs.get("parameters_schema")
        extension_name = kwargs.get("extension_name")
        skill_instructions = kwargs.get("skill_instructions")
        credential_fields = [str(c) for c in (kwargs.get("credential_fields") or []) if c]
        config_fields = [str(c) for c in (kwargs.get("config_fields") or []) if c]

        if not tool_name or not tool_description or parameters_schema is None:
            return ToolResult(
                tool_name=self.name,
                output="ERROR: Faltan parámetros obligatorios: new_tool_name, tool_description, parameters_schema",
                success=False,
                error="missing_required_params",
            )

        ext_name = extension_name or tool_name
        ext_path = EXT_DIR / ext_name

        # 1. Validar que no exista
        if ext_path.exists():
            return ToolResult(
                tool_name=self.name,
                output=f"ERROR: La extensión '{ext_name}' ya existe en {ext_path}",
                success=False,
                error="extension_already_exists",
            )

        # 2. Validar parameters_schema básico
        if not isinstance(parameters_schema, dict) or parameters_schema.get("type") != "object":
            return ToolResult(
                tool_name=self.name,
                output="ERROR: parameters_schema debe ser un dict con 'type': 'object'",
                success=False,
                error="invalid_schema",
            )

        # 3. Derivar nombres
        class_name = "".join(part.capitalize() for part in tool_name.split("_")) + "Tool"
        has_skill = bool(skill_instructions and skill_instructions.strip())
        skills_list = f'["{ext_name}.yaml"]' if has_skill else "[]"
        usa_protocolo = bool(credential_fields)

        description_pretty = json.dumps(tool_description, ensure_ascii=False)

        try:
            # 4. Crear estructura
            tools_dir = ext_path / "tools"
            tools_dir.mkdir(parents=True, exist_ok=False)

            # 5. __init__.py (vacío)
            (tools_dir / "__init__.py").write_text("", encoding="utf-8")

            # 6. Tool Python
            if usa_protocolo:
                tool_code = self._render_tool_con_config(
                    tool_name=tool_name,
                    class_name=class_name,
                    tool_description=tool_description,
                    description_pretty=description_pretty,
                    parameters_schema=parameters_schema,
                    credential_fields=credential_fields,
                    config_fields=config_fields,
                )
            else:
                schema_pretty = json.dumps(parameters_schema, indent=4, ensure_ascii=False)
                tool_code = TOOL_TEMPLATE % (
                    tool_name,
                    tool_description,
                    class_name,
                    tool_name,
                    description_pretty,
                    schema_pretty,
                    tool_name,
                    tool_name,
                )
            (tools_dir / f"{tool_name}.py").write_text(tool_code, encoding="utf-8")

            # 7. manifest.py
            manifest_code = MANIFEST_TEMPLATE % (
                ext_name,
                ext_name,
                tool_name,
                class_name,
                class_name,
                skills_list,
            )
            (ext_path / "manifest.py").write_text(manifest_code, encoding="utf-8")

            # 8. Skill YAML (opcional)
            if has_skill:
                yaml_content = self._build_skill_yaml(ext_name, tool_name, skill_instructions)
                (ext_path / f"{ext_name}.yaml").write_text(yaml_content, encoding="utf-8")

            files_created = [
                str(ext_path / "manifest.py"),
                str(tools_dir / "__init__.py"),
                str(tools_dir / f"{tool_name}.py"),
            ]
            if has_skill:
                files_created.append(str(ext_path / f"{ext_name}.yaml"))

            nota_config = ""
            if usa_protocolo:
                nota_config = (
                    f"\n🔑 Tool Config Protocol activo (namespace '{tool_name}').\n"
                    f"    Sensibles: {sorted(credential_fields)}"
                    + (f" | Config extra: {sorted(config_fields)}" if config_fields else "")
                    + "\n    Tras el reinicio, el usuario puede decir por chat: "
                    f'"configurá {tool_name}" y pasarle las credenciales.'
                )

            output = (
                f"✅ Extensión '{ext_name}' creada.\n\n"
                f"Tool: {tool_name} (clase {class_name})\n"
                f"Skill: {'sí' if has_skill else 'no'}\n\n"
                f"Archivos:\n" + "\n".join(f"  • {f}" for f in files_created) + "\n"
                + nota_config + "\n\n"
                f"⚠️  La tool tiene un execute() placeholder con NotImplementedError.\n"
                f"    Edita {tools_dir / f'{tool_name}.py'} para implementar la lógica.\n"
                f"    Reinicia el daemon para que la extensión se cargue."
            )

            logger.info("CreateToolTool: extensión '%s' creada con tool '%s'", ext_name, tool_name)

            return ToolResult(
                tool_name=self.name,
                output=output,
                success=True,
            )

        except Exception as exc:
            logger.exception("CreateToolTool: error creando extensión '%s'", ext_name)
            return ToolResult(
                tool_name=self.name,
                output=f"ERROR inesperado: {exc}",
                success=False,
                error=str(exc),
            )

    @staticmethod
    def _render_tool_con_config(
        *,
        tool_name: str,
        class_name: str,
        tool_description: str,
        description_pretty: str,
        parameters_schema: dict[str, Any],
        credential_fields: list[str],
        config_fields: list[str],
    ) -> str:
        """Renderiza el scaffold con Tool Config Protocol.

        Inyecta en el schema del usuario la property ``operation`` (run/configure/
        show_config) y los campos configurables, y fuerza ``required: []`` — con
        operations mixtas un required global rompería las llamadas a configure
        (mismo criterio que web_search_tool). La validación de los params de
        'run' queda a cargo del placeholder.
        """
        todos_config = list(dict.fromkeys(credential_fields + config_fields))

        schema: dict[str, Any] = dict(parameters_schema)
        props: dict[str, Any] = dict(schema.get("properties") or {})
        props["operation"] = {
            "type": "string",
            "enum": ["run", "configure", "show_config"],
            "description": "Operación a ejecutar. Default: 'run'.",
            "default": "run",
        }
        for campo in todos_config:
            props.setdefault(
                campo,
                {
                    "type": "string",
                    "description": f"Valor de {campo} (solo para operation=configure).",
                },
            )
        schema["properties"] = props
        schema["required"] = []

        return TOOL_TEMPLATE_CON_CONFIG % {
            "tool_name": tool_name,
            "class_name": class_name,
            "description_doc": tool_description,
            "description": description_pretty,
            "schema": json.dumps(schema, indent=4, ensure_ascii=False),
            "sensitive_fields": repr(set(credential_fields)) if credential_fields else "()",
            "config_fields": repr(tuple(todos_config)),
        }

    @staticmethod
    def _build_skill_yaml(ext_name: str, tool_name: str, instructions: str) -> str:
        """Construye el contenido del archivo YAML de skill."""
        instructions_clean = instructions.strip()
        return f'''id: "{ext_name}"
name: "{tool_name.replace('_', ' ').title()}"
description: "Auto-generated skill for {tool_name}"
instructions: |
{chr(10).join('  ' + line for line in instructions_clean.split(chr(10)))}
tags:
  - "generated"
  - "{tool_name}"
'''
