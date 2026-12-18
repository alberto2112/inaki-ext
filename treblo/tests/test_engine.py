"""Tests del engine de Treblo.

Viven DENTRO de la extensión (no en ``tests/``) porque ``ext/`` es territorio de
usuario: está gitignoreado y excluido de mypy, así que un test versionado que
importe ``ext.treblo`` rompería la suite de cualquiera que no tenga esta
extensión instalada. ``testpaths = ["tests"]`` hace que pytest NO los levante
por default; se corren explícitamente::

    pytest ext/treblo/tests/ -q
"""

from __future__ import annotations

from typing import Any

import pytest

from ext.treblo.tools.engine.engine import (
    TrebloEngine,
    _first_song_path,
    _guess_extension,
    _parse_status,
    _validate_length_range,
)


class FakeConfigStore:
    """Doble en memoria de ``IToolConfigStore``."""

    def __init__(self, initial: dict[str, Any] | None = None) -> None:
        self._data: dict[str, dict[str, Any]] = {"treblo": dict(initial or {})}

    def get(self, namespace: str) -> dict[str, Any]:
        return dict(self._data.get(namespace, {}))

    def set(
        self,
        namespace: str,
        values: dict[str, Any],
        sensitive: frozenset[str] = frozenset(),
    ) -> None:
        self._data.setdefault(namespace, {}).update(values)

    def masked(self, namespace: str) -> dict[str, Any]:
        out = dict(self._data.get(namespace, {}))
        if "api_key" in out:
            out["api_key"] = "***"
        return out


@pytest.fixture
def engine() -> TrebloEngine:
    return TrebloEngine(FakeConfigStore({"api_key": "sk-test"}))


@pytest.fixture
def blank_engine() -> TrebloEngine:
    return TrebloEngine(FakeConfigStore())


# ----------------------------------------------------------------------
# _parse_status — la trampa del string pelado
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("payload", "esperado"),
    [
        ("SUCCESS", "SUCCESS"),
        ("GENERATING", "GENERATING"),
        ('"SUCCESS"', "SUCCESS"),
        ("  success  ", "SUCCESS"),
        ({"status": "SUCCESS", "alignment_status": None}, "SUCCESS"),
        ({"status": "failure"}, "FAILURE"),
        ({}, ""),
        (None, ""),
        (123, ""),
    ],
)
def test_parse_status_normaliza_string_pelado_y_objeto(payload: Any, esperado: str) -> None:
    """El endpoint devuelve ``"SUCCESS"`` pelado por default y un objeto con
    ``include_alignment=true``. Ambas formas tienen que resolver igual."""
    assert _parse_status(payload) == esperado


# ----------------------------------------------------------------------
# _first_song_path
# ----------------------------------------------------------------------


def test_first_song_path_devuelve_la_primera_url() -> None:
    result = {"song_paths": ["https://cdn.treblo.com/a.mp3", "https://cdn.treblo.com/b.mp3"]}
    assert _first_song_path(result) == "https://cdn.treblo.com/a.mp3"


@pytest.mark.parametrize(
    "result",
    [
        {"song_paths": []},
        {"song_paths": None},
        {},
        {"song_paths": ["no-soy-una-url"]},
    ],
)
def test_first_song_path_devuelve_none_sin_url_valida(result: dict[str, Any]) -> None:
    """Una canción caducada del CDN llega como ``song_paths`` vacío — eso NO es
    una URL, y el engine tiene que poder decir 'no la tengo'."""
    assert _first_song_path(result) is None


# ----------------------------------------------------------------------
# _guess_extension
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("url", "esperado"),
    [
        ("https://cdn.treblo.com/audio_x.mp3", ".mp3"),
        ("https://cdn.treblo.com/audio_x.ogg", ".ogg"),
        ("https://cdn.treblo.com/audio_x.flac?sig=abc", ".flac"),
        ("https://cdn.treblo.com/audio_x", ".mp3"),
    ],
)
def test_guess_extension(url: str, esperado: str) -> None:
    assert _guess_extension(url) == esperado


# ----------------------------------------------------------------------
# _validate_length_range
# ----------------------------------------------------------------------


@pytest.mark.parametrize("value", [None, [60, 120], [0, 30], [270, 300]])
def test_length_range_valido(value: Any) -> None:
    assert _validate_length_range(value) is None


@pytest.mark.parametrize(
    "value",
    [
        [45, 120],  # no es múltiplo de 30
        [60, 330],  # max fuera de rango
        [300, 300],  # min fuera de rango (máx 270)
        [120, 60],  # invertido
        [60],  # longitud incorrecta
        "60-120",  # tipo incorrecto
    ],
)
def test_length_range_invalido(value: Any) -> None:
    error = _validate_length_range(value)
    assert error is not None
    assert error["success"] is False
    assert error["code"] == "invalid_length_range"
    assert error["hint"]


# ----------------------------------------------------------------------
# _build_payload — las trampas documentadas del API
# ----------------------------------------------------------------------


def test_build_payload_elimina_tags_vacios(engine: TrebloEngine) -> None:
    """Causa #1 de output malo según la doc: mandar ``tags: []``. Omitir el
    campo NO es lo mismo que mandarlo vacío."""
    payload, error = engine._build_payload(
        {"prompt": "lofi beat", "tags": []}, version="v3", extend=False
    )
    assert error is None
    assert "tags" not in payload
    assert payload["prompt"] == "lofi beat"


def test_build_payload_elimina_negative_tags_vacios(engine: TrebloEngine) -> None:
    payload, error = engine._build_payload(
        {"prompt": "lofi", "negative_tags": []}, version="v3", extend=False
    )
    assert error is None
    assert "negative_tags" not in payload


def test_build_payload_exige_prompt_tags_o_lyrics(engine: TrebloEngine) -> None:
    payload, error = engine._build_payload({"instrumental": True}, version="v3", extend=False)
    assert payload == {}
    assert error is not None
    assert error["code"] == "missing_input"


def test_build_payload_rechaza_ambos_strength_mayores_a_uno(engine: TrebloEngine) -> None:
    """v3: exactamente uno de prompt_strength / style_scale puede ser > 1.0.
    Se valida en local para no quemar la llamada contra un 422."""
    payload, error = engine._build_payload(
        {"prompt": "rock", "prompt_strength": 2.5}, version="v3", extend=False
    )
    assert payload == {}
    assert error is not None
    assert error["code"] == "invalid_strength_combo"


def test_build_payload_acepta_prompt_strength_alto_con_style_scale_en_uno(
    engine: TrebloEngine,
) -> None:
    payload, error = engine._build_payload(
        {"prompt": "rock", "prompt_strength": 2.5, "style_scale": 1.0},
        version="v3",
        extend=False,
    )
    assert error is None
    assert payload["prompt_strength"] == 2.5
    assert payload["style_scale"] == 1.0


@pytest.mark.parametrize(
    ("campo", "valor", "code"),
    [
        ("prompt_strength", 9.0, "invalid_prompt_strength"),
        ("style_scale", 99.0, "invalid_style_scale"),
    ],
)
def test_build_payload_valida_rangos_v3(
    engine: TrebloEngine, campo: str, valor: float, code: str
) -> None:
    params = {"prompt": "rock", campo: valor}
    if campo == "prompt_strength":
        params["style_scale"] = 1.0
    payload, error = engine._build_payload(params, version="v3", extend=False)
    assert payload == {}
    assert error is not None
    assert error["code"] == code


def test_build_payload_default_output_format_es_mp3(engine: TrebloEngine) -> None:
    """El default del API es ogg/opus; lo pisamos con mp3 para que
    ``send_to_telegram`` con content_type='audio' ande en todos lados."""
    payload, error = engine._build_payload({"prompt": "lofi"}, version="v3", extend=False)
    assert error is None
    assert payload["output_format"] == "mp3"


def test_build_payload_respeta_output_format_explicito(engine: TrebloEngine) -> None:
    payload, error = engine._build_payload(
        {"prompt": "lofi", "output_format": "wav"}, version="v3", extend=False
    )
    assert error is None
    assert payload["output_format"] == "wav"


def test_build_payload_rechaza_bitrate_en_formato_sin_bitrate(engine: TrebloEngine) -> None:
    payload, error = engine._build_payload(
        {"prompt": "lofi", "output_format": "wav", "output_bit_rate": 320},
        version="v3",
        extend=False,
    )
    assert payload == {}
    assert error is not None
    assert error["code"] == "invalid_bit_rate"


def test_build_payload_rechaza_bitrate_no_soportado(engine: TrebloEngine) -> None:
    payload, error = engine._build_payload(
        {"prompt": "lofi", "output_bit_rate": 999}, version="v3", extend=False
    )
    assert payload == {}
    assert error is not None
    assert error["code"] == "invalid_bit_rate"


def test_build_payload_instrumental_descarta_lyrics(engine: TrebloEngine) -> None:
    payload, error = engine._build_payload(
        {"prompt": "ambient", "instrumental": True, "lyrics": "[verse] hola"},
        version="v3",
        extend=False,
    )
    assert error is None
    assert "lyrics" not in payload


def test_build_payload_rechaza_campos_de_otra_version_sin_descartarlos(
    engine: TrebloEngine,
) -> None:
    """``bpm``/``seed`` son v2-only. Pedirlos en v3 tiene que ser un ERROR, no un
    descarte silencioso: si desaparecen sin aviso, el LLM le dice al usuario "la
    generé a 85 BPM" y eso nunca salió a la red. Acción fantasma."""
    payload, error = engine._build_payload(
        {"prompt": "rock", "seed": 42, "bpm": 120}, version="v3", extend=False
    )
    assert payload == {}
    assert error is not None
    assert error["code"] == "wrong_version_field"
    assert error["detail"]["rejected"] == ["bpm", "seed"]
    # El hint tiene que explicar la salida concreta, no solo "está mal".
    assert "model_version='v2'" in error["hint"]
    assert "NUNCA le digas al usuario" in error["hint"]


def test_build_payload_rechaza_campos_v3_en_v2(engine: TrebloEngine) -> None:
    payload, error = engine._build_payload(
        {"prompt": "rock", "style_scale": 6.0, "negative_tags": ["jazz"]},
        version="v2",
        extend=False,
    )
    assert payload == {}
    assert error is not None
    assert error["code"] == "wrong_version_field"
    assert error["detail"]["rejected"] == ["negative_tags", "style_scale"]


def test_build_payload_acepta_campos_de_su_propia_version(engine: TrebloEngine) -> None:
    v2_payload, error = engine._build_payload(
        {"prompt": "rock", "seed": 42, "bpm": 120}, version="v2", extend=False
    )
    assert error is None
    assert v2_payload["seed"] == 42
    assert v2_payload["bpm"] == 120


def test_build_payload_extend_no_exige_prompt(engine: TrebloEngine) -> None:
    """En extend, el audio de origen ya aporta el contexto."""
    payload, error = engine._build_payload(
        {"audio_url": "https://cdn.treblo.com/a.mp3", "context_seconds": 30},
        version="v3",
        extend=True,
    )
    assert error is None
    assert payload["audio_url"] == "https://cdn.treblo.com/a.mp3"
    assert payload["context_seconds"] == 30


def test_build_payload_rechaza_campos_de_extend_en_create(engine: TrebloEngine) -> None:
    """Un `audio_url` en create_song significa que el LLM se equivocó de
    operación. Ignorarlo generaría una canción nueva mientras el usuario cree
    que le extendiste la suya."""
    payload, error = engine._build_payload(
        {"prompt": "rock", "audio_url": "https://cdn.treblo.com/a.mp3"},
        version="v3",
        extend=False,
    )
    assert payload == {}
    assert error is not None
    assert error["code"] == "wrong_version_field"
    assert error["detail"]["rejected"] == ["audio_url"]


def test_build_payload_rechaza_params_de_extend_v2_en_extend_v3(engine: TrebloEngine) -> None:
    payload, error = engine._build_payload(
        {"audio_url": "https://cdn.treblo.com/a.mp3", "side": "right", "extend_duration": 45.0},
        version="v3",
        extend=True,
    )
    assert payload == {}
    assert error is not None
    assert error["detail"]["rejected"] == ["extend_duration", "side"]
    assert error["detail"]["context"] == "v3/extend"


# ----------------------------------------------------------------------
# _is_provided — contenedores vacíos NO son valores
# ----------------------------------------------------------------------


def test_build_payload_length_range_vacio_se_omite_sin_error(engine: TrebloEngine) -> None:
    """Regresión del incidente 2026-08-10: el LLM mandó `length_range=[]` para
    decir "sin preferencia" y la tool lo rechazó con "tiene que ser [min, max]",
    obligando a un reintento. Un contenedor vacío es ausencia, no un valor."""
    payload, error = engine._build_payload(
        {"prompt": "lofi", "length_range": []}, version="v3", extend=False
    )
    assert error is None
    assert "length_range" not in payload


def test_build_payload_conserva_cero_y_false(engine: TrebloEngine) -> None:
    """`0` y `False` SÍ son valores: no se pueden filtrar por falsedad genérica."""
    payload, error = engine._build_payload(
        {
            "prompt": "rock",
            "instrumental": False,
            "audio_url": "https://x/a.mp3",
            "crop_duration": 0.0,
        },
        version="v3",
        extend=True,
    )
    assert error is None
    assert payload["instrumental"] is False
    assert payload["crop_duration"] == 0.0


def test_build_payload_prompt_en_blanco_no_cuenta_como_provisto(engine: TrebloEngine) -> None:
    payload, error = engine._build_payload({"prompt": "   "}, version="v3", extend=False)
    assert payload == {}
    assert error is not None
    assert error["code"] == "missing_input"


# ----------------------------------------------------------------------
# _carries_intent — el rechazo no puede volverse un muro
# ----------------------------------------------------------------------


def test_defaults_rociados_por_el_llm_no_bloquean(engine: TrebloEngine) -> None:
    """Regresión 2026-08-10 (2ª vuelta): el LLM rellenaba el schema con los
    defaults documentados (`seed: 0`, `context_seconds: 0`, `crop_duration: 0.0`)
    y el rechazo estricto lo dejaba sin poder generar NUNCA. Un default no
    promete nada al usuario, así que descartarlo no puede ser acción fantasma."""
    payload, error = engine._build_payload(
        {
            "prompt": "Spanish pop instrumental",
            "instrumental": True,
            "seed": 0,
            "context_seconds": 0,
            "crop_duration": 0.0,
        },
        version="v3",
        extend=False,
    )
    assert error is None
    assert payload["prompt"] == "Spanish pop instrumental"
    assert payload["instrumental"] is True
    for ruido in ("seed", "context_seconds", "crop_duration"):
        assert ruido not in payload


def test_valor_real_sigue_bloqueando_y_solo_nombra_al_culpable(engine: TrebloEngine) -> None:
    """`bpm: 85` SÍ es una promesa al usuario → tiene que fallar ruidosamente. Y
    el error no debe arrastrar los defaults inocuos que vinieron en la misma
    llamada: nombrar cuatro campos cuando el problema es uno confunde al LLM."""
    payload, error = engine._build_payload(
        {
            "prompt": "Spanish pop",
            "bpm": 85,
            "seed": 0,
            "context_seconds": 0,
            "crop_duration": 0.0,
        },
        version="v3",
        extend=False,
    )
    assert payload == {}
    assert error is not None
    assert error["detail"]["rejected"] == ["bpm"]


def test_error_de_rechazo_dice_que_no_se_envio_nada(engine: TrebloEngine) -> None:
    """Iñaki y Anacleto leyeron el error viejo como 'la tool está enviando esos
    campos al API'. El mensaje tiene que ser imposible de malinterpretar."""
    _, error = engine._build_payload({"prompt": "rock", "bpm": 85}, version="v3", extend=False)
    assert error is not None
    assert error["detail"]["sent_to_api"] is False
    assert "No se envió NADA a Treblo" in error["error"]
    assert "es la tool frenándote a vos" in error["hint"]
    assert "OMITIENDO" in error["hint"]


def test_crop_duration_cero_sigue_siendo_valido_en_extend(engine: TrebloEngine) -> None:
    """El filtro de ruido es SOLO para campos no aplicables. Dentro de un extend,
    `crop_duration=0.0` es un valor legítimo que va al body."""
    payload, error = engine._build_payload(
        {"audio_url": "https://cdn.treblo.com/a.mp3", "crop_duration": 0.0},
        version="v3",
        extend=True,
    )
    assert error is None
    assert payload["crop_duration"] == 0.0


# ----------------------------------------------------------------------
# Regresión del incidente real: instrumental=true tiene que llegar a la red
# ----------------------------------------------------------------------


_PROMPT_INCIDENTE = (
    "Spanish pop, 85 BPM, nylon-string arpeggio, fluid fingerpicking, expressive bass "
    "line, natural room reverb, warm tape saturation, close-mic guitar, Mediterranean "
    "harmony, soft hand percussion, restrained kick, spacious stereo mix, andante "
    "pulse, romantic intimacy, retro analog sheen"
)


def test_instrumental_true_sobrevive_hasta_el_payload(engine: TrebloEngine) -> None:
    """2026-08-10: Treblo devolvió una canción CANTADA con `instrumental=true`.
    Este test fija que la culpa no es de la tool — el flag llega al body."""
    payload, error = engine._build_payload(
        {"prompt": _PROMPT_INCIDENTE, "instrumental": True, "length_range": [120, 240]},
        version="v3",
        extend=False,
    )
    assert error is None
    assert payload["instrumental"] is True
    assert payload["length_range"] == [120, 240]
    assert payload["output_format"] == "mp3"


# ----------------------------------------------------------------------
# Dispatcher — validaciones que no tocan la red
# ----------------------------------------------------------------------


async def test_execute_sin_operation(engine: TrebloEngine) -> None:
    result = await engine.execute()
    assert result["success"] is False
    assert result["code"] == "missing_operation"


async def test_execute_operation_desconocida(engine: TrebloEngine) -> None:
    result = await engine.execute(operation="hacer_magia")
    assert result["success"] is False
    assert result["code"] == "unknown_operation"


async def test_execute_sin_api_key_pide_configurar(blank_engine: TrebloEngine) -> None:
    result = await blank_engine.execute(operation="create_song", prompt="lofi")
    assert result["success"] is False
    assert result["code"] == "not_configured"
    assert "configure" in result["hint"]


async def test_show_config_sin_configurar(blank_engine: TrebloEngine) -> None:
    result = await blank_engine.execute(operation="show_config")
    assert result["success"] is True
    assert result["configured"] is False


async def test_configure_guarda_y_enmascara() -> None:
    engine = TrebloEngine(FakeConfigStore())
    saved = await engine.execute(operation="configure", api_key="sk-nueva")
    assert saved["success"] is True
    assert saved["configured_fields"] == ["api_key"]

    shown = await engine.execute(operation="show_config")
    assert shown["configured"] is True
    assert shown["config"]["api_key"] == "***"


async def test_configure_sin_campos(blank_engine: TrebloEngine) -> None:
    result = await blank_engine.execute(operation="configure")
    assert result["success"] is False
    assert result["code"] == "missing_config_fields"


async def test_configure_rechaza_version_invalida(blank_engine: TrebloEngine) -> None:
    result = await blank_engine.execute(
        operation="configure", api_key="sk-x", default_model_version="v9"
    )
    assert result["success"] is False
    assert result["code"] == "invalid_model_version"


async def test_create_song_rechaza_model_version_invalida(engine: TrebloEngine) -> None:
    result = await engine.execute(operation="create_song", prompt="lofi", model_version="v9")
    assert result["success"] is False
    assert result["code"] == "invalid_model_version"


async def test_check_status_sin_task_id(engine: TrebloEngine) -> None:
    result = await engine.execute(operation="check_status")
    assert result["success"] is False
    assert result["code"] == "missing_task_id"


async def test_download_song_sin_task_id(engine: TrebloEngine) -> None:
    result = await engine.execute(operation="download_song")
    assert result["success"] is False
    assert result["code"] == "missing_task_id"


async def test_extend_song_sin_audio_url(engine: TrebloEngine) -> None:
    result = await engine.execute(operation="extend_song", prompt="seguí el tema")
    assert result["success"] is False
    assert result["code"] == "missing_audio_url"
    assert "168h" in result["hint"]
