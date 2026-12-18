"""Tests del engine de Ideogram: validación local y caminos HTTP simulados.

El doble de red es ``httpx.MockTransport``: se monkeypatchea la factory
``httpx.AsyncClient`` dentro del módulo del engine (mismo patrón que
``ext/treblo``). Correr con::

    pytest ext/ideogram/tests/ -q
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

import ext.ideogram.tools.engine.engine as engine_module
from ext.ideogram.tools.engine.engine import IdeogramEngine

_PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
_JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 32
_GENERATE_URL = "https://api.ideogram.ai/v2/image/generate/ideogram-4-5"


class FakeConfigStore:
    """Doble en memoria de ``IToolConfigStore``."""

    def __init__(self, initial: dict[str, Any] | None = None) -> None:
        self._data: dict[str, dict[str, Any]] = {"ideogram": dict(initial or {})}

    def get(self, namespace: str) -> dict[str, Any]:
        return dict(self._data.get(namespace, {}))

    def set(
        self, namespace: str, values: dict[str, Any], sensitive: frozenset[str] = frozenset()
    ) -> None:
        self._data.setdefault(namespace, {}).update(values)

    def masked(self, namespace: str) -> dict[str, Any]:
        out = dict(self._data.get(namespace, {}))
        if "api_key" in out:
            out["api_key"] = "***"
        return out


def _install_transport(
    monkeypatch: pytest.MonkeyPatch, handler: Callable[[httpx.Request], httpx.Response]
) -> list[httpx.Request]:
    seen: list[httpx.Request] = []

    def _recording(request: httpx.Request) -> httpx.Response:
        request.read()
        seen.append(request)
        return handler(request)

    original = httpx.AsyncClient

    def _factory(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = httpx.MockTransport(_recording)
        return original(*args, **kwargs)

    monkeypatch.setattr(engine_module.httpx, "AsyncClient", _factory)
    return seen


def _make_engine(tmp_path: Path, config: dict[str, Any] | None = None) -> IdeogramEngine:
    out_dir = tmp_path / "ws" / "ideogram"
    out_dir.mkdir(parents=True, exist_ok=True)
    return IdeogramEngine(
        FakeConfigStore({"api_key": "ik-test"} if config is None else config),
        output_dir=lambda: out_dir,
        workspace_root=lambda: tmp_path / "ws",
    )


def _generation(items: list[dict[str, Any]]) -> dict[str, Any]:
    return {"generation_id": "AbC-12_xyz", "generation_kind": "sampling", "seed": 7, "data": items}


def _ok_handler(items: list[dict[str, Any]]) -> Callable[[httpx.Request], httpx.Response]:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json=_generation(items))
        return httpx.Response(200, content=_PNG, headers={"content-type": "image/png"})

    return handler


def _item(url: str | None = "https://ideogram.ai/api/images/ephemeral/a.png", safe: bool = True):
    return {
        "url": url,
        "is_image_safe": safe,
        "prompt": "final",
        "resolution": "1024x1024",
        "seed": 7,
    }


# ----------------------------------------------------------------------
# Configuración
# ----------------------------------------------------------------------


async def test_sin_api_key_pide_configurar(tmp_path: Path) -> None:
    engine = _make_engine(tmp_path, config={})
    result = await engine.execute(operation="generate", prompt="a cat")
    assert result["code"] == "not_configured"


async def test_configure_verifica_la_key_con_dry_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _install_transport(
        monkeypatch,
        lambda r: httpx.Response(
            200, json={"object": "price_quote", "usd_micros": 1, "credit_millis": 0}
        ),
    )
    engine = _make_engine(tmp_path, config={})
    result = await engine.execute(operation="configure", api_key="ik-new")
    assert result["success"] is True and result["key_verified"] is True
    assert seen[0].url.params["dry_run"] == "true"
    assert seen[0].headers["Api-Key"] == "ik-new"
    assert (await engine.execute(operation="show_config"))["config"]["api_key"] == "***"


async def test_configure_no_guarda_una_key_rechazada(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_transport(monkeypatch, lambda r: httpx.Response(401, json={"error": "nope"}))
    engine = _make_engine(tmp_path, config={})
    result = await engine.execute(operation="configure", api_key="ik-bad")
    assert result["code"] == "auth_failed"
    assert (await engine.execute(operation="show_config"))["configured"] is False


async def test_configure_rechaza_very_low_como_default(tmp_path: Path) -> None:
    engine = _make_engine(tmp_path)
    result = await engine.execute(operation="configure", default_quality="very_low")
    assert result["code"] == "invalid_quality"


# ----------------------------------------------------------------------
# Validación local: nada sale a la red
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("params", "code"),
    [
        ({"operation": "generate"}, "missing_prompt"),
        (
            {"operation": "generate", "prompt": "x", "source_images": ["a.png"]},
            "source_images_require_edit",
        ),
        ({"operation": "edit", "prompt": "x"}, "missing_source_images"),
        ({"operation": "generate", "prompt": "x", "quality": "very_low"}, "very_low_requires_edit"),
        ({"operation": "generate", "prompt": "x", "size": "source"}, "invalid_size"),
        ({"operation": "generate", "prompt": "x", "size": "1000x1000"}, "invalid_size"),
        ({"operation": "generate", "prompt": "x", "size": "4096x4096"}, "invalid_size"),
        ({"operation": "generate", "prompt": "x", "size": "16:9"}, "invalid_size"),
        ({"operation": "generate", "prompt": "x", "num_images": 9}, "invalid_num_images"),
        ({"operation": "generate", "prompt": "x", "num_images": True}, "invalid_num_images"),
        ({"operation": "generate", "prompt": "x", "background": "green"}, "invalid_background"),
        (
            {"operation": "edit", "prompt": "x", "source_images": ["no-existe.png"]},
            "source_not_found",
        ),
    ],
)
async def test_rechazos_locales_no_tocan_la_red(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, params: dict[str, Any], code: str
) -> None:
    seen = _install_transport(monkeypatch, lambda r: httpx.Response(500))
    result = await _make_engine(tmp_path).execute(**params)
    assert result["success"] is False and result["code"] == code
    assert seen == []


async def test_edit_rechaza_un_fichero_que_no_es_imagen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _install_transport(monkeypatch, lambda r: httpx.Response(500))
    (tmp_path / "ws").mkdir(exist_ok=True)
    (tmp_path / "ws" / "secreto.png").write_text("api_key: hunter2")
    result = await _make_engine(tmp_path).execute(
        operation="edit", prompt="x", source_images=["secreto.png"]
    )
    assert result["code"] == "unsupported_source"
    assert seen == []


# ----------------------------------------------------------------------
# generate / edit / quote contra el API simulado
# ----------------------------------------------------------------------


async def test_generate_manda_json_y_baja_las_imagenes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _install_transport(monkeypatch, _ok_handler([_item(), _item()]))
    engine = _make_engine(tmp_path)
    result = await engine.execute(
        operation="generate", prompt="  a cat  ", size="1024X1024", num_images=2, seed=0
    )
    assert result["success"] is True
    body = json.loads(seen[0].content)
    # seed=0 es relleno del LLM: no sale a la red.
    assert body == {"prompt": "a cat", "size": "1024x1024", "num_images": 2}
    assert seen[0].headers["Api-Key"] == "ik-test"
    assert "dry_run" not in seen[0].url.params
    paths = [Path(img["path"]) for img in result["images"]]
    assert len(paths) == 2 and all(p.read_bytes() == _PNG for p in paths)
    assert all(p.suffix == ".png" and "AbC12xyz" in p.name for p in paths)
    assert result["final_prompt"] == "final"


async def test_generate_usa_los_defaults_configurados(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _install_transport(monkeypatch, _ok_handler([_item()]))
    engine = _make_engine(
        tmp_path,
        config={"api_key": "k", "default_quality": "low", "default_size": "1024x1024"},
    )
    await engine.execute(operation="generate", prompt="a cat")
    body = json.loads(seen[0].content)
    assert body["quality"] == "low" and body["size"] == "1024x1024"


async def test_generate_sin_size_usa_1024_y_auto_se_puede_configurar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _install_transport(monkeypatch, _ok_handler([_item()]))
    await _make_engine(tmp_path).execute(operation="generate", prompt="a cat")
    assert json.loads(seen[0].content)["size"] == "1024x1024"

    engine = _make_engine(tmp_path, config={"api_key": "k", "default_size": "auto"})
    await engine.execute(operation="generate", prompt="a cat")
    assert json.loads(seen[-2].content)["size"] == "auto"


async def test_edit_sin_size_no_impone_1024(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _install_transport(monkeypatch, _ok_handler([_item()]))
    (tmp_path / "ws").mkdir(exist_ok=True)
    (tmp_path / "ws" / "foto.jpg").write_bytes(_JPEG)
    await _make_engine(tmp_path).execute(
        operation="edit", prompt="make it night", source_images=["foto.jpg"]
    )
    assert b'name="size"' not in seen[0].content


async def test_generate_cuenta_las_imagenes_filtradas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_transport(monkeypatch, _ok_handler([_item(), _item(url=None, safe=False)]))
    result = await _make_engine(tmp_path).execute(operation="generate", prompt="a cat")
    assert result["success"] is True
    assert len(result["images"]) == 1 and result["blocked"] == 1


async def test_generate_todo_filtrado_es_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_transport(monkeypatch, _ok_handler([_item(url=None, safe=False)]))
    result = await _make_engine(tmp_path).execute(operation="generate", prompt="a cat")
    assert result["code"] == "unsafe_output"


async def test_descarga_fallida_entrega_la_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json=_generation([_item()]))
        return httpx.Response(404)

    _install_transport(monkeypatch, handler)
    result = await _make_engine(tmp_path).execute(operation="generate", prompt="a cat")
    assert result["success"] is True
    assert result["images"][0]["url"].startswith("https://")
    assert "download_error" in result["images"][0]


async def test_edit_manda_multipart_con_las_fuentes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _install_transport(monkeypatch, _ok_handler([_item()]))
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    (ws / "foto.jpg").write_bytes(_JPEG)
    result = await _make_engine(tmp_path).execute(
        operation="edit", prompt="make it night", source_images=["foto.jpg"], quality="very_low"
    )
    assert result["success"] is True
    request = seen[0]
    assert request.headers["content-type"].startswith("multipart/form-data")
    raw = request.content
    assert b'name="images"; filename="foto.jpg"' in raw
    assert b"Content-Type: image/jpeg" in raw
    assert b'name="quality"\r\n\r\nvery_low' in raw


async def test_quote_devuelve_usd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _install_transport(
        monkeypatch,
        lambda r: httpx.Response(
            200,
            json={
                "object": "price_quote",
                "billing_identifier": "ideogram_v4_5_generation",
                "quantity": 2,
                "usd_micros": 120000,
                "credit_millis": 6000,
                "qualifier": "exact",
            },
        ),
    )
    result = await _make_engine(tmp_path).execute(operation="quote", prompt="a cat", num_images=2)
    assert seen[0].url.params["dry_run"] == "true"
    assert result["usd"] == 0.12 and result["credits"] == 6.0
    assert result["operation_quoted"] == "generate"


@pytest.mark.parametrize(
    ("status", "body", "code"),
    [
        (402, {"error": "x", "reject_reason": "insufficient_funds"}, "insufficient_funds"),
        (429, {"error": "x", "reject_reason": "inflight_limit"}, "inflight_limit"),
        (422, {"error": "unsafe"}, "safety_rejected"),
        (401, {"error": "bad key"}, "auth_failed"),
        (400, {"error": "bad size"}, "bad_request"),
    ],
)
async def test_errores_http_mapeados(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    body: dict[str, Any],
    code: str,
) -> None:
    _install_transport(monkeypatch, lambda r: httpx.Response(status, json=body))
    result = await _make_engine(tmp_path).execute(operation="generate", prompt="a cat")
    assert result["success"] is False and result["code"] == code
    assert result["detail"]["status"] == status
