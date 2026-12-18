"""Tests del engine de Treblo contra un backend HTTP simulado.

Cubren los caminos que hablan con la red: encolado, polleo, descarga y el mapeo
de errores HTTP. El doble es ``httpx.MockTransport`` — se monkeypatchea la
factory ``httpx.AsyncClient`` DENTRO del módulo del engine para inyectarlo, ya
que el engine crea sus clientes inline (mismo patrón que ``ext/fal_music``).

Correr con::

    pytest ext/treblo/tests/ -q
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

import ext.treblo.tools.engine.engine as engine_module
from ext.treblo.tools.engine.engine import TrebloEngine

from .test_engine import FakeConfigStore

_TASK_ID = "abc123-def456"
_CDN_URL = f"https://cdn.treblo.com/pubapi/generations3/audio_{_TASK_ID}_0.mp3"


def _install_transport(
    monkeypatch: pytest.MonkeyPatch, handler: Callable[[httpx.Request], httpx.Response]
) -> list[httpx.Request]:
    """Enruta todos los ``AsyncClient`` del engine a ``handler``.

    Devuelve la lista (viva) de requests observadas, para poder afirmar sobre el
    body que efectivamente salió a la red.
    """
    seen: list[httpx.Request] = []

    def _recording(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    original = httpx.AsyncClient

    def _factory(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = httpx.MockTransport(_recording)
        return original(*args, **kwargs)

    monkeypatch.setattr(engine_module.httpx, "AsyncClient", _factory)
    return seen


@pytest.fixture
def engine() -> TrebloEngine:
    return TrebloEngine(FakeConfigStore({"api_key": "sk-test"}))


@pytest.fixture(autouse=True)
def _sin_esperas(monkeypatch: pytest.MonkeyPatch) -> None:
    """El polleo duerme 5s entre intentos — en tests no esperamos de verdad."""

    async def _no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr(engine_module.asyncio, "sleep", _no_sleep)


# ----------------------------------------------------------------------
# create_song / extend_song
# ----------------------------------------------------------------------


async def test_create_song_encola_y_devuelve_task_id(
    engine: TrebloEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _install_transport(
        monkeypatch, lambda _r: httpx.Response(200, json={"task_id": _TASK_ID})
    )

    result = await engine.execute(operation="create_song", prompt="a chill lofi beat")

    assert result["success"] is True
    assert result["task_id"] == _TASK_ID
    assert result["model_version"] == "v3"
    # La hint tiene que frenar al LLM antes de encadenar la descarga.
    assert "NO encadenes download_song" in result["hint"]

    request = seen[0]
    assert request.method == "POST"
    assert str(request.url) == "https://api.treblo.com/v1/generations/v3"
    assert request.headers["Authorization"] == "Bearer sk-test"
    body = json.loads(request.content)
    assert body == {"prompt": "a chill lofi beat", "output_format": "mp3"}


async def test_create_song_v2_pega_al_endpoint_v2(
    engine: TrebloEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _install_transport(
        monkeypatch, lambda _r: httpx.Response(200, json={"task_id": _TASK_ID})
    )

    result = await engine.execute(operation="create_song", prompt="rock", model_version="v2")

    assert result["success"] is True
    assert str(seen[0].url) == "https://api.treblo.com/v1/generations/v2"


async def test_extend_song_pega_al_endpoint_extend(
    engine: TrebloEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _install_transport(
        monkeypatch, lambda _r: httpx.Response(200, json={"task_id": "nuevo-task"})
    )

    result = await engine.execute(
        operation="extend_song",
        audio_url=_CDN_URL,
        prompt="otra estrofa",
        context_seconds=30,
    )

    assert result["success"] is True
    assert result["task_id"] == "nuevo-task"
    assert str(seen[0].url) == "https://api.treblo.com/v1/generations/v3/extend"
    body = json.loads(seen[0].content)
    assert body["audio_url"] == _CDN_URL
    assert body["context_seconds"] == 30


# ----------------------------------------------------------------------
# check_status — incluido el string pelado que devuelve el API
# ----------------------------------------------------------------------


async def test_check_status_en_progreso_no_pide_el_resultado(
    engine: TrebloEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mientras genera, ``check_status`` tiene que ser UNA sola llamada barata."""
    seen = _install_transport(monkeypatch, lambda _r: httpx.Response(200, json="GENERATING"))

    result = await engine.execute(operation="check_status", task_id=_TASK_ID)

    assert result["success"] is True
    assert result["status"] == "GENERATING"
    assert result["ready"] is False
    assert result["audio_url"] is None
    assert len(seen) == 1


async def test_check_status_success_trae_la_url(
    engine: TrebloEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "/status/" in str(request.url):
            # El API devuelve un JSON string PELADO, no un objeto.
            return httpx.Response(200, json="SUCCESS")
        return httpx.Response(
            200,
            json={
                "id": _TASK_ID,
                "status": "SUCCESS",
                "song_paths": [_CDN_URL],
                "lyrics": "[verse] hola",
                "model_version": "v3-preview",
            },
        )

    _install_transport(monkeypatch, handler)

    result = await engine.execute(operation="check_status", task_id=_TASK_ID)

    assert result["success"] is True
    assert result["status"] == "SUCCESS"
    assert result["ready"] is True
    assert result["audio_url"] == _CDN_URL
    assert result["lyrics"] == "[verse] hola"
    assert "168h" in result["hint"]


async def test_check_status_failure_es_error_con_aviso_de_creditos(
    engine: TrebloEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "/status/" in str(request.url):
            return httpx.Response(200, json="FAILURE")
        return httpx.Response(
            200, json={"status": "FAILURE", "song_paths": [], "error_message": "gpu exploded"}
        )

    _install_transport(monkeypatch, handler)

    result = await engine.execute(operation="check_status", task_id=_TASK_ID)

    assert result["success"] is False
    assert result["code"] == "generation_failed"
    assert result["detail"]["error_message"] == "gpu exploded"
    # Que el LLM no le diga al usuario que perdió plata: Treblo no debita en FAILURE.
    assert "NO debita" in result["hint"]


# ----------------------------------------------------------------------
# download_song
# ----------------------------------------------------------------------


async def test_download_song_baja_al_workspace(
    engine: TrebloEngine, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    monkeypatch.setattr(engine_module, "resolve_download_dir", lambda: tmp_path)

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/status/" in url:
            return httpx.Response(200, json="SUCCESS")
        if url == _CDN_URL:
            return httpx.Response(200, content=b"ID3fake-mp3-bytes")
        return httpx.Response(
            200, json={"status": "SUCCESS", "song_paths": [_CDN_URL], "model_version": "v3-preview"}
        )

    _install_transport(monkeypatch, handler)

    result = await engine.execute(operation="download_song", task_id=_TASK_ID)

    assert result["success"] is True
    destino = tmp_path / f"{_TASK_ID}.mp3"
    assert result["path"] == str(destino)
    assert destino.read_bytes() == b"ID3fake-mp3-bytes"
    assert result["size_bytes"] == len(b"ID3fake-mp3-bytes")
    # El fichero no se escucha solo: la hint tiene que empujar a send_to_telegram.
    assert "send_to_telegram" in result["hint"]


async def test_download_song_no_lista_no_reintenta_sola(
    engine: TrebloEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_transport(monkeypatch, lambda _r: httpx.Response(200, json="GENERATING"))

    result = await engine.execute(operation="download_song", task_id=_TASK_ID, max_wait_seconds=0)

    assert result["success"] is False
    assert result["code"] == "not_ready_yet"
    assert "NO reintentes automáticamente" in result["hint"]


async def test_download_song_con_song_paths_vacio_avisa_caducidad(
    engine: TrebloEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Una generación de hace más de una semana llega SUCCESS pero sin URL: el
    engine tiene que decir 'no la tengo', no inventar una ruta."""

    def handler(request: httpx.Request) -> httpx.Response:
        if "/status/" in str(request.url):
            return httpx.Response(200, json="SUCCESS")
        return httpx.Response(200, json={"status": "SUCCESS", "song_paths": []})

    _install_transport(monkeypatch, handler)

    result = await engine.execute(operation="download_song", task_id=_TASK_ID)

    assert result["success"] is False
    assert result["code"] == "no_audio_url"
    assert "168" in result["hint"]


async def test_download_song_pollea_hasta_que_esta_lista(
    engine: TrebloEngine, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    monkeypatch.setattr(engine_module, "resolve_download_dir", lambda: tmp_path)
    estados = iter(["GENERATING", "DECOMPRESSING", "SAVING", "SUCCESS"])

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/status/" in url:
            return httpx.Response(200, json=next(estados, "SUCCESS"))
        if url == _CDN_URL:
            return httpx.Response(200, content=b"audio")
        return httpx.Response(200, json={"status": "SUCCESS", "song_paths": [_CDN_URL]})

    _install_transport(monkeypatch, handler)

    result = await engine.execute(operation="download_song", task_id=_TASK_ID, max_wait_seconds=60)

    assert result["success"] is True
    assert (tmp_path / f"{_TASK_ID}.mp3").exists()


# ----------------------------------------------------------------------
# credits_balance
# ----------------------------------------------------------------------


async def test_credits_balance_estima_canciones(
    engine: TrebloEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_transport(
        monkeypatch,
        lambda _r: httpx.Response(200, json={"num_credits": 1500, "num_credits_payg": 200}),
    )

    result = await engine.execute(operation="credits_balance")

    assert result["success"] is True
    assert result["num_credits"] == 1500
    assert result["num_credits_payg"] == 200
    assert result["songs_remaining_estimate"] == 17  # (1500 + 200) // 100


# ----------------------------------------------------------------------
# Mapeo de errores HTTP
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status_code", "code"),
    [
        (401, "auth_failed"),
        (402, "payment_required"),
        (403, "auth_failed"),
        (404, "not_found"),
        (422, "invalid_input"),
        (429, "rate_limit"),
        (503, "server_error"),
        (418, "http_error"),  # sin entrada en el mapa → fallback genérico
    ],
)
async def test_errores_http_traen_code_y_hint_accionable(
    engine: TrebloEngine, monkeypatch: pytest.MonkeyPatch, status_code: int, code: str
) -> None:
    _install_transport(
        monkeypatch,
        lambda _r: httpx.Response(status_code, json={"detail": "boom"}),
    )

    result = await engine.execute(operation="create_song", prompt="lofi")

    assert result["success"] is False
    assert result["code"] == code
    assert result["hint"]
    assert result["detail"]["status"] == status_code
    assert result["detail"]["body"] == {"detail": "boom"}


async def test_timeout_se_reporta_como_reintentable(
    engine: TrebloEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.TimeoutException("too slow")

    _install_transport(monkeypatch, handler)

    result = await engine.execute(operation="create_song", prompt="lofi")

    assert result["success"] is False
    assert result["code"] == "timeout"
