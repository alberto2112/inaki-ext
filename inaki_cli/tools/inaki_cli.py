"""InakiCliTool — invoca el CLI de Inaki de ESTA instancia sin pasar por el shell."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import signal
import sys

from inaki.tools import ITool, ToolResult

logger = logging.getLogger(__name__)

_TIMEOUT_DEFAULT = 120
_TIMEOUT_MAX = 900
_MAX_OUTPUT = 40_000

# Operación -> trozo de argv (después de "inaki"). Los `args` que manda el modelo
# se añaden a continuación, tal cual, sin shell de por medio.
_OPERATIONS: dict[str, tuple[str, ...]] = {
    # --- lectura ---
    "status": ("status",),
    "logs": ("logs",),
    "users.list": ("users", "list"),
    "users.show": ("users", "show"),
    "users.links": ("users", "links"),
    "scheduler.list": ("scheduler", "list"),
    "scheduler.show": ("scheduler", "show"),
    "config.show": ("config", "show"),
    "config.get": ("config", "get"),
    "memory.list": ("memory", "list"),
    "memory.search": ("memory", "search"),
    "memory.show": ("memory", "show"),
    "history.search": ("history", "search"),
    "history.last": ("history", "last"),
    "history.export": ("history", "export"),
    "sessions.list": ("sessions", "list"),
    "sessions.show": ("sessions", "show"),
    "sessions.find": ("sessions", "find"),
    "backup.inspect": ("backup", "inspect"),
    "tool.list": ("tool", "--list"),
    "knowledge.list": ("knowledge", "list"),
    "knowledge.stats": ("knowledge", "stats"),
    "knowledge.docs": ("knowledge", "docs"),
    # --- escritura (solo turno de operador) ---
    "users.token": ("users", "token"),
    "users.add": ("users", "add"),
    "users.role": ("users", "role"),
    "users.agents": ("users", "agents"),
    "users.rename": ("users", "rename"),
    "users.revoke": ("users", "revoke"),
    "users.unlink": ("users", "unlink"),
    "users.remove": ("users", "remove"),
    "scheduler.enable": ("scheduler", "enable"),
    "scheduler.disable": ("scheduler", "disable"),
    "scheduler.run": ("scheduler", "run"),
    "scheduler.rm": ("scheduler", "rm"),
    "memory.delete": ("memory", "delete"),
    "backup.export": ("backup", "export"),
    "tool.run": ("tool",),
    "knowledge.ingest": ("knowledge", "ingest"),
    "knowledge.index": ("knowledge", "index"),
    "knowledge.delete": ("knowledge", "delete"),
    "reload": ("reload",),
    "consolidate": ("consolidate",),
}

_READ_ONLY = frozenset(
    {
        "status",
        "logs",
        "users.list",
        "users.show",
        "users.links",
        "scheduler.list",
        "scheduler.show",
        "config.show",
        "config.get",
        "memory.list",
        "memory.search",
        "memory.show",
        "history.search",
        "history.last",
        "history.export",
        "sessions.list",
        "sessions.show",
        "sessions.find",
        "backup.inspect",
        "tool.list",
        "knowledge.list",
        "knowledge.stats",
        "knowledge.docs",
    }
)
_WRITES = frozenset(_OPERATIONS) - _READ_ONLY

# Cuánto se espera a un comando ya matado: un nieto que se separó del grupo
# mantiene la tubería abierta y esperarlo colgaría el turno.
_KILL_WAIT = 2.0

_OPERATIONS_HELP = (
    "Lectura: status, logs, users.list, users.show, users.links, scheduler.list, "
    "scheduler.show, config.show, config.get, memory.list, memory.search, memory.show, "
    "history.search, history.last, history.export, sessions.list, sessions.show, "
    "sessions.find, backup.inspect, tool.list, knowledge.list, knowledge.stats, "
    "knowledge.docs. "
    "Escritura (sólo operador): users.token, users.add, users.role, users.agents, "
    "users.rename, users.revoke, users.unlink, users.remove, scheduler.enable, "
    "scheduler.disable, scheduler.run, scheduler.rm, memory.delete, backup.export, "
    "tool.run, knowledge.ingest, knowledge.index, knowledge.delete, reload, consolidate."
)


async def _kill(proc: asyncio.subprocess.Process) -> None:
    """Mata el proceso ENTERO (su grupo), no sólo el hijo directo."""
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)
    with contextlib.suppress(asyncio.TimeoutError):
        await asyncio.wait_for(proc.wait(), timeout=_KILL_WAIT)


async def _spawn(argv: list[str], env: dict[str, str]) -> asyncio.subprocess.Process:
    """Lanza el CLI; si cancelan mientras arranca, lo mata antes de salir."""
    starting = asyncio.ensure_future(
        asyncio.create_subprocess_exec(
            *argv,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
    )
    try:
        return await asyncio.shield(starting)
    except asyncio.CancelledError:
        with contextlib.suppress(Exception):
            await _kill(await starting)
        raise


def _inaki_home() -> str:
    """El home de la instancia donde vive este proceso (para pasárselo al CLI)."""
    try:
        from inaki.config.home import get_inaki_home

        return str(get_inaki_home())
    except Exception:  # noqa: BLE001 — fuera del daemon no hay home resuelto
        return os.environ.get("INAKI_HOME", "")


class InakiCliTool(ITool):
    name = "inaki_cli"
    description = (
        "Run the Inaki CLI for this instance: daemon status, service logs, users and "
        "registration tokens, scheduled tasks, effective config, memories, chat history, "
        "gateway sessions, backups, knowledge base and tool introspection. "
        "Read operations run in any turn; write operations require the operator. "
        "Pass extra arguments (flags, ids, paths) as a list in 'args'. "
        + _OPERATIONS_HELP
    )
    routing_keywords = (
        "cli de inaki, inaki status, estado del daemon, estado del servicio, logs del "
        "servicio, journalctl, usuarios, token de registro, tareas programadas, scheduler, "
        "config efectiva, configuracion de inaki, recuerdos, memoria, historial, sesiones, "
        "backups, copias de seguridad, base de conocimiento, recargar daemon, reload. "
        "inaki cli, inaki command, service status, logs, users, token, scheduled tasks, "
        "effective config, memories, chat history, sessions, backups, reload. "
        "cli inaki, statut du service, journaux, utilisateurs, jeton, taches planifiees, "
        "config effective, souvenirs, historique, sessions, sauvegardes."
    )
    # Privilegio por operación: las lecturas corren en cualquier turno, las
    # escrituras (tokens, borrados, reinicios) sólo cuando lo pide el operador.
    requires_operator = True
    operation_param = "operation"
    unlocked_operations = _READ_ONLY
    # Las escrituras dejan rastro fuera de la conversación (tokens, tareas,
    # borrados): un turno efímero no puede ejecutarlas.
    trace_operations = _WRITES
    # Un /stop la corta a mitad: execute mata el subproceso al cancelarse.
    interruptible = True
    parameters_schema = {
        "type": "object",
        "properties": {
            "operation": {
                "type": "string",
                "enum": list(_OPERATIONS),
                "description": (
                    "Operación del CLI de Inaki. " + _OPERATIONS_HELP
                ),
            },
            "args": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Argumentos extra que se añaden al comando tal cual, sin shell. "
                    'Ejemplos: ["alberto"], ["-n", "50"], ["-v"], ["--since", "today"], '
                    '["--json"].'
                ),
            },
            "timeout": {
                "type": "integer",
                "description": "Timeout en segundos (5-900, por defecto 120).",
                "minimum": 5,
                "maximum": 900,
            },
        },
        "required": ["operation"],
    }

    async def execute(self, **kwargs) -> ToolResult:  # type: ignore[override]
        operation = self.operation_of(kwargs)
        if operation is None:
            return self._fail(
                "Falta el parámetro 'operation'. Válidas: "
                + ", ".join(sorted(_OPERATIONS))
            )
        prefix = _OPERATIONS.get(operation)
        if prefix is None:
            return self._fail(
                f"Operación desconocida: '{operation}'. Válidas: "
                + ", ".join(sorted(_OPERATIONS))
            )

        raw_args = kwargs.get("args") or []
        if isinstance(raw_args, (str, int, float)):
            raw_args = [raw_args]
        args = [str(a) for a in raw_args]
        if any(("\n" in a or "\x00" in a) for a in args):
            return self._fail("Los 'args' no pueden contener saltos de línea ni NUL.")

        timeout = kwargs.get("timeout") or _TIMEOUT_DEFAULT
        try:
            timeout = int(timeout)
        except (TypeError, ValueError):
            timeout = _TIMEOUT_DEFAULT
        timeout = max(5, min(timeout, _TIMEOUT_MAX))

        argv = [sys.executable, "-m", "inaki", *prefix, *args]
        env = dict(os.environ)
        home = _inaki_home()
        if home:
            env["INAKI_HOME"] = home
        env["NO_COLOR"] = "1"
        env["COLUMNS"] = "200"

        logger.info("inaki_cli: %s", " ".join(argv[2:]))
        try:
            proc = await _spawn(argv, env)
            try:
                stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
            except asyncio.CancelledError:
                await _kill(proc)
                raise
            except asyncio.TimeoutError:
                await _kill(proc)
                return self._fail(
                    f"Timeout ({timeout}s) ejecutando: inaki {' '.join(argv[2:])}. "
                    "Si era un comando interactivo o en primer plano (--follow, chat...), "
                    "no sirve desde la tool.",
                    success=False,
                    error="timeout",
                )
        except Exception as exc:  # noqa: BLE001
            logger.exception("inaki_cli: error lanzando el CLI")
            return self._fail(f"Error lanzando el CLI: {exc}", error=str(exc))

        output = stdout.decode("utf-8", errors="replace").strip()
        if len(output) > _MAX_OUTPUT:
            output = (
                output[:_MAX_OUTPUT]
                + f"\n… (salida truncada; había {len(output)} caracteres)"
            )
        ok = proc.returncode == 0
        return ToolResult(
            tool_name=self.name,
            output=output or "(sin salida)",
            success=ok,
            error=None if ok else f"exit code {proc.returncode}",
        )

    def _fail(
        self, message: str, *, success: bool = False, error: str | None = None
    ) -> ToolResult:
        return ToolResult(
            tool_name=self.name,
            output=message,
            success=success,
            error=error or message,
            retryable=False,
        )
