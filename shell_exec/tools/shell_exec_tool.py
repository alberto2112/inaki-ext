"""ShellExecTool — ejecución de comandos shell."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import signal

from inaki.tools import ITool, ToolResult

logger = logging.getLogger(__name__)

_TIMEOUT = 900  # segundos

# Cuánto se espera a un comando ya matado. Con tope: un proceso que se separó del grupo
# (un demonio) mantiene abierta la salida, y esperarla colgaría el turno.
_KILL_WAIT = 2.0


async def _kill(proc: asyncio.subprocess.Process) -> None:
    """Mata el comando ENTERO: el shell y lo que haya lanzado (su grupo de procesos)."""
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)
    with contextlib.suppress(asyncio.TimeoutError):
        await asyncio.wait_for(proc.wait(), timeout=_KILL_WAIT)


async def _spawn(command: str, working_dir: str | None) -> asyncio.subprocess.Process:
    """Lanza el comando; si cancelan MIENTRAS arranca, lo mata antes de salir."""
    starting = asyncio.ensure_future(
        asyncio.create_subprocess_shell(
            command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            cwd=working_dir,
            # Grupo de procesos propio, para poder matarlo entero.
            start_new_session=True,
        )
    )
    try:
        return await asyncio.shield(starting)
    except asyncio.CancelledError:
        with contextlib.suppress(Exception):
            await _kill(await starting)
        raise


class ShellExecTool(ITool):
    name = "shell_exec"
    # Un /stop la corta a mitad: `execute` mata el comando al recibir la cancelación.
    interruptible = True
    description = (
        "Ejecuta un comando shell en el sistema. "
        "NUNCA usar flags destructivos sin confirmación explícita del usuario. "
        "Reportar el output verbatim sin interpretarlo."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "El comando shell a ejecutar",
            },
            "working_dir": {
                "type": "string",
                "description": "Directorio de trabajo (opcional)",
            },
        },
        "required": ["command"],
    }

    async def execute(  # type: ignore[override]
        self, command: str, working_dir: str | None = None, **kwargs
    ) -> ToolResult:
        logger.info("ShellExecTool ejecutando: %s", command)
        try:
            proc = await _spawn(command, working_dir)
            try:
                stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=_TIMEOUT)
            except asyncio.CancelledError:
                await _kill(proc)
                raise
            except asyncio.TimeoutError:
                await _kill(proc)
                return ToolResult(
                    tool_name=self.name,
                    output=f"Timeout ({_TIMEOUT}s) ejecutando: {command}",
                    success=False,
                    error="timeout",
                )

            output = stdout.decode("utf-8", errors="replace").strip()
            success = proc.returncode == 0

            if not success:
                logger.warning("ShellExecTool: exit code %d para: %s", proc.returncode, command)

            return ToolResult(
                tool_name=self.name,
                output=output or "(sin output)",
                success=success,
                error=None if success else f"exit code {proc.returncode}",
            )
        except Exception as exc:
            return ToolResult(
                tool_name=self.name,
                output=f"Error: {exc}",
                success=False,
                error=str(exc),
            )
