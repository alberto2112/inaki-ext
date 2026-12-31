"""ShellExecTool — ejecución de comandos shell."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import signal

from inaki.tools import ITool, ToolResult

logger = logging.getLogger(__name__)

_TIMEOUT = 900  # segundos: default y tope de ``timeout``
_READ_CHUNK = 65536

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


async def _collect(proc: asyncio.subprocess.Process, chunks: list[bytes]) -> None:
    """Junta la salida en ``chunks`` a medida que sale: un corte no pierde lo ya leído."""
    assert proc.stdout is not None
    while chunk := await proc.stdout.read(_READ_CHUNK):
        chunks.append(chunk)
    await proc.wait()


def _decode(chunks: list[bytes]) -> str:
    return b"".join(chunks).decode("utf-8", errors="replace").strip() or "(sin output)"


class ShellExecTool(ITool):
    name = "shell_exec"
    # Nombres que los modelos se inventan para esta tool, por costumbre de otros agentes.
    aliases = frozenset(
        {
            "bash",
            "exec_command",
            "execute_command",
            "run_command",
            "run_shell_command",
            "shell",
            "shell_command",
        }
    )
    # Un /stop la corta a mitad: `execute` mata el comando al recibir la cancelación.
    interruptible = True
    description = (
        "Runs a shell command on the host system. "
        "NEVER use destructive flags without explicit confirmation from the user. "
        "stdout and stderr come together; a failed command ends with its exit code. "
        "Set a short `timeout` for commands that may not finish on their own. "
        "Report the output verbatim, without interpreting it."
    )
    routing_keywords = (
        "ejecutar comando, terminal, consola, script, proceso, instalar paquete, "
        "run command, shell, bash, process, install package, "
        "exécuter une commande, console, installer un paquet"
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "The shell command to run",
            },
            "working_dir": {
                "type": "string",
                "description": "Working directory (optional)",
            },
            "timeout": {
                "type": "integer",
                "minimum": 1,
                "maximum": _TIMEOUT,
                "description": (
                    "Seconds before the command is killed (optional, default and maximum "
                    f"{_TIMEOUT}). The output printed until then is returned"
                ),
            },
        },
        "required": ["command"],
    }

    async def execute(  # type: ignore[override]
        self,
        command: str,
        working_dir: str | None = None,
        timeout: int | None = None,
        **kwargs,
    ) -> ToolResult:
        # Ignorar un argumento ajeno (`cwd`) ejecutaría algo distinto de lo pedido.
        if kwargs:
            return self._invalid(
                f"argumentos desconocidos: {', '.join(sorted(kwargs))}. "
                f"Los válidos son: {', '.join(self.parameters_schema['properties'])}"
            )
        if not isinstance(command, str):
            return self._invalid("'command' tiene que ser un string con el comando entero")
        if timeout is None:
            timeout = _TIMEOUT
        if type(timeout) is not int or not 1 <= timeout <= _TIMEOUT:
            return self._invalid(f"'timeout' tiene que ser un entero entre 1 y {_TIMEOUT}")

        # INFO sin contenido: un comando puede llevar datos del usuario o credenciales.
        logger.info("shell_exec: comando de %d chars (timeout %d s)", len(command), timeout)
        logger.debug("shell_exec comando: %s", command)
        chunks: list[bytes] = []
        try:
            proc = await _spawn(command, working_dir)
            try:
                await asyncio.wait_for(_collect(proc, chunks), timeout=timeout)
            except asyncio.CancelledError:
                await _kill(proc)
                raise
            except asyncio.TimeoutError:
                await _kill(proc)
                logger.warning("shell_exec: timeout de %d s, comando detenido", timeout)
                return self._failed(
                    chunks,
                    f"timeout: comando detenido a los {timeout} s, la salida puede estar incompleta",
                    error="timeout",
                )
        except Exception as exc:
            return ToolResult(
                tool_name=self.name,
                output=f"Error: {exc}",
                success=False,
                error=str(exc),
            )

        if proc.returncode != 0:
            logger.warning("shell_exec: exit code %s", proc.returncode)
            status = f"exit code {proc.returncode}"
            return self._failed(chunks, status, error=status)
        return ToolResult(tool_name=self.name, output=_decode(chunks), success=True)

    def _invalid(self, reason: str) -> ToolResult:
        message = f"No se ejecutó nada: {reason}."
        return ToolResult(tool_name=self.name, output=message, success=False, error=message)

    def _failed(self, chunks: list[bytes], status: str, *, error: str) -> ToolResult:
        """Fallo con su motivo DENTRO de ``output``: es lo único que recibe el modelo."""
        return ToolResult(
            tool_name=self.name,
            output=f"{_decode(chunks)}\n[{status}]",
            success=False,
            error=error,
        )
