"""Tests para la tool shell_exec. Correr con::

pytest ext/shell_exec/tests/ -q
"""

from __future__ import annotations

import asyncio
import logging
import time

import pytest

from ext.shell_exec.tools.shell_exec_tool import ShellExecTool


async def test_successful_command_returns_its_output_untouched():
    result = await ShellExecTool().execute(command="echo hola; echo mal >&2")
    assert result.success is True
    assert result.error is None
    assert result.output == "hola\nmal"


async def test_successful_command_without_output():
    result = await ShellExecTool().execute(command="true")
    assert result.success is True
    assert result.output == "(sin output)"


async def test_working_dir_is_honored(tmp_path):
    result = await ShellExecTool().execute(command="pwd -P", working_dir=str(tmp_path))
    assert result.output == str(tmp_path.resolve())


@pytest.mark.parametrize(
    ("command", "expected"),
    [("echo roto; exit 3", "roto\n[exit code 3]"), ("exit 3", "(sin output)\n[exit code 3]")],
)
async def test_failed_command_shows_the_exit_code_in_the_output(command, expected):
    """El modelo solo recibe ``output``: el código tiene que estar ahí, no solo en ``error``."""
    result = await ShellExecTool().execute(command=command)
    assert result.success is False
    assert result.error == "exit code 3"
    assert result.output == expected


async def test_timeout_kills_the_command_and_keeps_the_partial_output():
    started = time.monotonic()
    result = await ShellExecTool().execute(command="echo avance; sleep 30", timeout=1)
    assert time.monotonic() - started < 10
    assert result.success is False
    assert result.error == "timeout"
    assert result.output.startswith("avance\n[timeout")
    assert "1 s" in result.output


@pytest.mark.parametrize("timeout", [0, -1, 901, "mucho", True])
async def test_invalid_timeout_is_rejected_without_running(tmp_path, timeout):
    mark = tmp_path / "corrio"
    result = await ShellExecTool().execute(command=f"touch {mark}", timeout=timeout)
    assert result.success is False
    assert result.retryable is True
    assert "900" in result.output
    assert not mark.exists()


async def test_unknown_argument_is_rejected_without_running(tmp_path):
    """Ignorar ``cwd`` ejecutaría el comando en otra carpeta sin avisar."""
    mark = tmp_path / "corrio"
    result = await ShellExecTool().execute(command=f"touch {mark}", cwd="/")
    assert result.success is False
    assert result.retryable is True
    assert "cwd" in result.output
    assert "working_dir" in result.output
    assert not mark.exists()


async def test_command_must_be_a_string():
    result = await ShellExecTool().execute(command=["bash", "-lc", "echo hola"])
    assert result.success is False
    assert result.retryable is True
    assert "string" in result.output


async def test_cancellation_kills_the_command(tmp_path):
    mark = tmp_path / "corrio"
    task = asyncio.create_task(ShellExecTool().execute(command=f"sleep 1; touch {mark}"))
    await asyncio.sleep(0.3)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(1.2)
    assert not mark.exists()


async def test_normal_logs_do_not_carry_the_command(caplog):
    with caplog.at_level(logging.INFO):
        await ShellExecTool().execute(command="echo secreto123; exit 1")
        await ShellExecTool().execute(command="echo secreto123; sleep 30", timeout=1)
    assert caplog.records
    assert "secreto123" not in caplog.text


def test_common_invented_names_are_aliases():
    assert {"shell_command", "run_command", "bash"} <= ShellExecTool.aliases
