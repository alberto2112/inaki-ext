"""Engine de Treblo: dispatch de operaciones contra la API de Treblo via httpx.

Treblo (ex-Sonauto) genera canciones con el modelo **Melodia** (latent diffusion).
Una sola superficie de API, ``https://api.treblo.com/v1``, con auth Bearer:

  - ``POST /generations/v3``        — encola una generación → ``{"task_id": ...}``
  - ``POST /generations/v3/extend`` — extiende una canción existente
  - ``GET  /generations/status/{task_id}`` — estado (barato)
  - ``GET  /generations/{task_id}``        — resultado final (``song_paths``)
  - ``GET  /credits/balance``              — saldo

Diseño **model-agnostic NO** (a diferencia de ``ext/fal_music``): fal es un
marketplace donde cada modelo tiene sus propios params, y por eso allá se pasa un
``input`` libre. Treblo tiene UN modelo con schema estable y documentado, así que
acá los params son tipados y validados. Un ``input`` libre solo sería una vía para
que el LLM mande basura.

Cuatro particularidades que este engine encapsula:

1. ``GET /generations/status/{task_id}`` devuelve un **JSON string pelado**
   (``"SUCCESS"``), no un objeto — salvo con ``include_alignment=true``, que sí
   devuelve ``{"status": ..., "alignment_status": ...}``. :func:`_parse_status`
   normaliza ambas formas.
2. Las canciones se **borran del CDN a las 168 horas** (1 semana). Por eso
   ``download_song`` baja el fichero al workspace y nunca se guarda la URL como
   si fuera permanente.
3. Un **contenedor vacío es ausencia, no un valor** (:func:`_is_provided`):
   ``tags: []`` es la causa #1 de output malo según la propia doc, y
   ``length_range: []`` —que los LLM mandan para decir "sin preferencia"— hacía
   fallar la validación con un error engañoso.
4. Los params **no son los mismos en v2 y v3** (``bpm``/``seed`` son v2,
   ``style_scale``/``length_range`` son v3). Pedir uno en la versión equivocada
   es un **error explícito**, nunca un descarte silencioso: si desaparece sin
   aviso, el LLM le promete al usuario un parámetro que jamás salió a la red.

Lo que este engine NO puede arreglar: ``instrumental: true`` se envía siempre
que el LLM lo pase (hay test de regresión), pero Melodia **v3-preview lo trata
como condicionamiento blando** y a veces canta igual. Además, en modo
instrumental el API usa el prompt SOLO para derivar tags, así que la prosa de
ingeniería de audio se pierde. Para instrumental de verdad: ``negative_tags``
con las voces, o ``model_version="v2"``.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

import httpx

from inaki.tools import IToolConfigStore
from ext.treblo.tools.engine.config_store import TrebloConfigStore
from ext.treblo.tools.engine.workspace import resolve_download_dir

logger = logging.getLogger(__name__)

_DEFAULT_BASE_URL = "https://api.treblo.com/v1"
_DEFAULT_MODEL_VERSION = "v3"
# El default del API es ogg/opus. Forzamos mp3 porque es lo que `send_to_telegram`
# con content_type='audio' reproduce sin sorpresas en todos los clientes.
_DEFAULT_OUTPUT_FORMAT = "mp3"
_DEFAULT_TIMEOUT = 30.0
_DOWNLOAD_TIMEOUT = 300.0
_POLL_INTERVAL_SECONDS = 5.0
_MAX_POLL_SECONDS = 15.0

# Retención del CDN de Treblo. Documentado: "Songs will be deleted from our
# servers one week (168 hours) after they were generated."
_RETENTION_HOURS = 168

_MODEL_VERSIONS = ("v3", "v2")
_OUTPUT_FORMATS = ("mp3", "flac", "wav", "ogg", "m4a")
_BIT_RATES = (128, 192, 256, 320)

_STATUS_SUCCESS = "SUCCESS"
_STATUS_FAILURE = "FAILURE"
_TERMINAL_STATUSES = frozenset({_STATUS_SUCCESS, _STATUS_FAILURE})

# Campos que se pasan tal cual al body de generación, comunes a v2 y v3.
_COMMON_PAYLOAD_FIELDS = (
    "prompt",
    "tags",
    "lyrics",
    "instrumental",
    "prompt_strength",
    "webhook_url",
    "output_format",
    "output_bit_rate",
    "align_lyrics",
)
_V3_ONLY_FIELDS = (
    "style_scale",
    "negative_tags",
    "length_range",
    "enable_streaming",
    "stream_format",
)
_V2_ONLY_FIELDS = (
    "balance_strength",
    "seed",
    "num_songs",
    "bpm",
)
# Extras de /extend, separados por versión: v3/extend usa ``context_seconds``;
# v2/extend usa ``side`` + ``extend_duration``.
_EXTEND_COMMON_FIELDS = (
    "audio_url",
    "audio_base64",
    "crop_duration",
)
_EXTEND_V3_FIELDS = ("context_seconds",)
_EXTEND_V2_FIELDS = ("side", "extend_duration")

# Hints puntuales para los campos que más se piden en la versión equivocada.
_WRONG_VERSION_HINTS: dict[str, str] = {
    "bpm": (
        "El tempo no es un parámetro de v3. O pedís v2 con model_version='v2', o "
        "metés el tempo dentro del texto del prompt (ej: '... at 85 BPM')."
    ),
    "seed": (
        "v3 no soporta semilla: no hay forma de reproducir exactamente la misma "
        "canción. Si el usuario necesita reproducibilidad, usá model_version='v2'."
    ),
    "num_songs": "v3 genera SIEMPRE una sola canción. Para dos variantes, usá v2.",
    "style_scale": "'style_scale' es exclusivo de v3. En v2 el equivalente es 'balance_strength'.",
    "negative_tags": "Excluir estilos solo existe en v3. En v2 no hay equivalente.",
    "length_range": "Acotar duración solo existe en v3. v2 genera siempre 1m35s fijos.",
    "context_seconds": "'context_seconds' es de v3/extend. En v2/extend usá 'extend_duration'.",
    "side": "'side' es de v2/extend. v3 extiende siempre hacia adelante.",
    "extend_duration": (
        "'extend_duration' es de v2/extend. En v3/extend la longitud la decide el "
        "modelo; usá 'context_seconds' para controlar cuánto contexto recibe."
    ),
}

_ALL_KNOWN_FIELDS: frozenset[str] = frozenset(
    _COMMON_PAYLOAD_FIELDS
    + _V3_ONLY_FIELDS
    + _V2_ONLY_FIELDS
    + _EXTEND_COMMON_FIELDS
    + _EXTEND_V3_FIELDS
    + _EXTEND_V2_FIELDS
)

_OPERATIONS = (
    "configure",
    "show_config",
    "credits_balance",
    "create_song",
    "check_status",
    "download_song",
    "extend_song",
)


def _is_provided(value: Any) -> bool:
    """¿El LLM realmente pasó este campo?

    Un contenedor VACÍO (``[]``, ``{}``) cuenta como "no lo pasó", no como un
    valor. Los LLM mandan ``length_range=[]`` o ``tags=[]`` para decir "sin
    preferencia", y tratarlo como valor rompe de dos maneras distintas:

    - ``tags: []`` es, según la propia doc de Treblo, la causa #1 de output malo
      (y v3 lo rechaza directamente).
    - ``length_range: []`` hacía fallar la validación con un error engañoso
      ("tiene que ser [min, max]") en vez de simplemente omitir el campo.

    ``0`` y ``False`` SÍ son valores legítimos (``crop_duration=0.0``,
    ``instrumental=False``), así que no se puede usar la falsedad genérica.
    """
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple, dict, set)):
        return bool(value)
    return True


# Valores que un campo toma cuando el LLM lo "rellena" sin querer decir nada:
# el default documentado del API, o un cero neutro. Solo se consultan para
# decidir si un campo NO aplicable merece un error.
_NEUTRAL_VALUES: dict[str, tuple[Any, ...]] = {
    "bpm": (0,),
    "seed": (0,),
    "num_songs": (0, 1),
    "balance_strength": (0, 0.7),
    "style_scale": (0, 4.5),
    "prompt_strength": (0, 1.0),
    "length_range": ((0, 0), [0, 0]),
    "context_seconds": (0, 0.0),
    "crop_duration": (0, 0.0),
    "extend_duration": (0, 0.0),
    "side": ("",),
}


def _carries_intent(field: str, value: Any) -> bool:
    """¿Este campo NO aplicable expresa una intención real del usuario?

    Los LLM rellenan el schema con los defaults documentados (``crop_duration:
    0.0``, ``seed: 0``, ``context_seconds: 0``). Tratar eso como intención
    convierte el rechazo explícito en un MURO: el modelo no logra generar nunca
    y encima reporta el error como si la tool estuviera mandando basura al API.

    Un default no promete nada al usuario, así que descartarlo no puede producir
    una acción fantasma — que es lo único que el rechazo existe para evitar. Un
    valor distinto del default SÍ es una promesa (``bpm: 85``) y tiene que
    fallar ruidosamente.
    """
    if not _is_provided(value):
        return False
    neutros = _NEUTRAL_VALUES.get(field, ())
    return not any(value == neutro for neutro in neutros)


class TrebloEngine:
    """Despacha operaciones contra la API de Treblo."""

    def __init__(self, config_store: IToolConfigStore) -> None:
        # Tool Config Protocol — el store lo inyecta el container via la tool.
        self._config_store = TrebloConfigStore(config_store)
        self._config = self._config_store.load()

    # ------------------------------------------------------------------
    # Helpers de config
    # ------------------------------------------------------------------

    def _reload_config(self) -> None:
        self._config = self._config_store.load()

    def _api_key(self) -> str | None:
        return (self._config.get("api_key") or "").strip() or None

    def _base_url(self) -> str:
        return (self._config.get("base_url") or _DEFAULT_BASE_URL).rstrip("/")

    def _default_model_version(self) -> str:
        return self._config.get("default_model_version") or _DEFAULT_MODEL_VERSION

    def _default_output_format(self) -> str:
        return self._config.get("default_output_format") or _DEFAULT_OUTPUT_FORMAT

    def _headers(self, *, content_type: bool = False) -> dict[str, str]:
        key = self._api_key()
        headers = {"Accept": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        if content_type:
            headers["Content-Type"] = "application/json"
        return headers

    # ------------------------------------------------------------------
    # Dispatcher
    # ------------------------------------------------------------------

    async def execute(self, **kwargs: Any) -> dict[str, Any]:
        operation = str(kwargs.get("operation", "")).strip().lower()
        try:
            if not operation:
                return _err(
                    "Falta el parámetro 'operation'.",
                    code="missing_operation",
                    hint=f"Pasá operation con uno de estos valores: {', '.join(_OPERATIONS)}.",
                )
            if operation == "configure":
                return self._configure(kwargs)
            if operation == "show_config":
                return self._show_config()

            if not self._api_key():
                return _err(
                    "No hay API key configurada para Treblo.",
                    code="not_configured",
                    hint=(
                        "Pedile al usuario su Treblo API key (se crea gratis en "
                        "https://treblo.com/developers — 1500 créditos de prueba, 15 "
                        "canciones, sin tarjeta) y guardala con operation=configure "
                        "(parámetro 'api_key')."
                    ),
                )

            if operation == "credits_balance":
                return await self._credits_balance()
            if operation == "create_song":
                return await self._create_song(kwargs)
            if operation == "check_status":
                return await self._check_status(kwargs)
            if operation == "download_song":
                return await self._download_song(kwargs)
            if operation == "extend_song":
                return await self._extend_song(kwargs)
            return _err(
                f"Operación desconocida: '{operation}'.",
                code="unknown_operation",
                hint=f"Reintentá con una de estas operations: {', '.join(_OPERATIONS)}.",
            )
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            code, hint = _HTTP_ERROR_MAP.get(
                status,
                (
                    "http_error",
                    "Revisá el campo 'detail' para entender qué pasó y decidí si "
                    "reintentar o reportarle al usuario.",
                ),
            )
            return _err(
                f"Treblo respondió HTTP {status} en operation='{operation}'.",
                code=code,
                hint=hint,
                detail={
                    "status": status,
                    "url": str(exc.request.url),
                    "body": _parse_error_body(exc.response),
                },
            )
        except httpx.TimeoutException as exc:
            return _err(
                f"Timeout esperando respuesta de Treblo en operation='{operation}'.",
                code="timeout",
                hint=(
                    "La red o el servidor tardó demasiado. Reintentá la misma "
                    "operación en unos segundos."
                ),
                detail=str(exc),
            )
        except httpx.ConnectError as exc:
            return _err(
                f"No se pudo conectar a Treblo en operation='{operation}'.",
                code="connection_error",
                hint=(
                    "Verificá la conexión a internet del Pi. Si persiste, revisá si "
                    "api.treblo.com está caído."
                ),
                detail=str(exc),
            )
        except httpx.HTTPError as exc:
            return _err(
                f"Error HTTP genérico llamando a Treblo en operation='{operation}'.",
                code="http_error",
                hint="Reintentá una vez. Si vuelve a fallar, reportale al usuario el detail.",
                detail=str(exc),
            )
        except Exception as exc:  # noqa: BLE001 — superficie hacia el LLM
            logger.exception("treblo: error inesperado en operation='%s'", operation)
            return _err(
                f"Error inesperado en operation='{operation}': {type(exc).__name__}.",
                code="internal_error",
                hint=(
                    "No reintentes automáticamente — reportale al usuario el detail "
                    "para que lo investigue."
                ),
                detail=str(exc),
            )

    # ------------------------------------------------------------------
    # Operaciones
    # ------------------------------------------------------------------

    def _configure(self, params: dict[str, Any]) -> dict[str, Any]:
        data: dict[str, Any] = {}
        for field in ("api_key", "base_url", "default_model_version", "default_output_format"):
            val = str(params.get(field) or "").strip()
            if val:
                data[field] = val
        if not data:
            return _err(
                "No se pasaron campos para configurar.",
                code="missing_config_fields",
                hint=(
                    "Como mínimo pasá api_key='<Treblo API key>'. Opcionalmente "
                    "default_model_version ('v3' | 'v2'), default_output_format "
                    "('mp3' | 'flac' | 'wav' | 'ogg' | 'm4a') y base_url."
                ),
            )
        version = data.get("default_model_version")
        if version and version not in _MODEL_VERSIONS:
            return _err(
                f"default_model_version inválido: '{version}'.",
                code="invalid_model_version",
                hint=f"Valores válidos: {', '.join(_MODEL_VERSIONS)}. v3 es el recomendado.",
            )
        fmt = data.get("default_output_format")
        if fmt and fmt not in _OUTPUT_FORMATS:
            return _err(
                f"default_output_format inválido: '{fmt}'.",
                code="invalid_output_format",
                hint=f"Valores válidos: {', '.join(_OUTPUT_FORMATS)}.",
            )
        self._config_store.save(data)
        self._reload_config()
        return {
            "success": True,
            "message": "Configuración de Treblo guardada.",
            "configured_fields": list(data.keys()),
        }

    def _show_config(self) -> dict[str, Any]:
        masked = self._config_store.masked()
        if not masked:
            return {
                "success": True,
                "configured": False,
                "message": (
                    "No hay configuración. Usá operation=configure con el parámetro 'api_key'."
                ),
            }
        return {"success": True, "configured": True, "config": masked}

    async def _credits_balance(self) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=_DEFAULT_TIMEOUT) as client:
            resp = await client.get(f"{self._base_url()}/credits/balance", headers=self._headers())
            resp.raise_for_status()
            data = _json_or_text(resp)
        subscription = data.get("num_credits") if isinstance(data, dict) else None
        payg = data.get("num_credits_payg") if isinstance(data, dict) else None
        total = _safe_sum(subscription, payg)
        return {
            "success": True,
            "num_credits": subscription,
            "num_credits_payg": payg,
            "songs_remaining_estimate": (total // 100) if total is not None else None,
            "hint": "Una canción cuesta 100 créditos.",
            "data": data,
        }

    async def _create_song(self, params: dict[str, Any]) -> dict[str, Any]:
        version = self._resolve_version(params)
        if version not in _MODEL_VERSIONS:
            return _invalid_version(version)

        payload, error = self._build_payload(params, version=version, extend=False)
        if error:
            return error

        return await self._post_generation(
            path=f"/generations/{version}",
            payload=payload,
            version=version,
            kind="create_song",
        )

    async def _extend_song(self, params: dict[str, Any]) -> dict[str, Any]:
        version = self._resolve_version(params)
        if version not in _MODEL_VERSIONS:
            return _invalid_version(version)

        if not str(params.get("audio_url") or "").strip():
            return _err(
                "Operation 'extend_song' requiere 'audio_url'.",
                code="missing_audio_url",
                hint=(
                    "Pasá la URL de la canción a extender. Si es una generación de "
                    "Treblo, usá la URL del CDN que devolvió check_status/download_song "
                    "(campo 'audio_url'), NO un fichero local: Treblo reusa su "
                    "representación latente y evita degradar la calidad. OJO: esa URL "
                    f"vive solo {_RETENTION_HOURS}h desde la generación."
                ),
            )

        payload, error = self._build_payload(params, version=version, extend=True)
        if error:
            return error

        return await self._post_generation(
            path=f"/generations/{version}/extend",
            payload=payload,
            version=version,
            kind="extend_song",
        )

    async def _post_generation(
        self, *, path: str, payload: dict[str, Any], version: str, kind: str
    ) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=_DEFAULT_TIMEOUT) as client:
            resp = await client.post(
                f"{self._base_url()}{path}",
                headers=self._headers(content_type=True),
                json=payload,
            )
            resp.raise_for_status()
            data = _json_or_text(resp)

        task_id = data.get("task_id") if isinstance(data, dict) else None
        return {
            "success": True,
            "operation": kind,
            "model_version": version,
            "task_id": task_id,
            "sent_payload": payload,
            "data": data,
            "hint": (
                "La generación arrancó (asíncrona). Comunicale el task_id al usuario y "
                "TERMINÁ EL TURNO. Cuando pregunte 'está lista?' usás check_status; "
                "cuando pida 'bajala' usás download_song. NO encadenes download_song en "
                "este mismo turno: bloquea al agente polleando."
            ),
        }

    async def _check_status(self, params: dict[str, Any]) -> dict[str, Any]:
        task_id = str(params.get("task_id") or "").strip()
        if not task_id:
            return _err(
                "Operation 'check_status' requiere 'task_id'.",
                code="missing_task_id",
                hint="Pasá el task_id que devolvió create_song o extend_song.",
            )

        async with httpx.AsyncClient(timeout=_DEFAULT_TIMEOUT) as client:
            resp = await client.get(
                f"{self._base_url()}/generations/status/{task_id}", headers=self._headers()
            )
            resp.raise_for_status()
            status = _parse_status(_json_or_text(resp))

            audio_url: str | None = None
            error_message: Any = None
            lyrics: str | None = None
            if status in _TERMINAL_STATUSES:
                result_resp = await client.get(
                    f"{self._base_url()}/generations/{task_id}", headers=self._headers()
                )
                result_resp.raise_for_status()
                result = _json_or_text(result_resp)
                if isinstance(result, dict):
                    audio_url = _first_song_path(result)
                    error_message = result.get("error_message")
                    lyrics = result.get("lyrics")

        if status == _STATUS_FAILURE:
            return _err(
                f"La generación '{task_id}' falló (status=FAILURE).",
                code="generation_failed",
                hint=(
                    "Treblo NO debita créditos cuando una generación falla. Contale al "
                    "usuario el error_message y ofrecele reintentar con create_song."
                ),
                detail={"task_id": task_id, "error_message": error_message},
            )

        return {
            "success": True,
            "task_id": task_id,
            "status": status,
            "ready": status == _STATUS_SUCCESS and bool(audio_url),
            "audio_url": audio_url,
            "lyrics": lyrics,
            "hint": (
                f"Lista. La URL del CDN caduca a las {_RETENTION_HOURS}h de generada — "
                "usá download_song para bajarla al workspace si el usuario la quiere "
                "conservar."
                if status == _STATUS_SUCCESS
                else "Todavía procesando. Decile al usuario que espere y NO pollees en loop."
            ),
        }

    async def _download_song(self, params: dict[str, Any]) -> dict[str, Any]:
        task_id = str(params.get("task_id") or "").strip()
        if not task_id:
            return _err(
                "Operation 'download_song' requiere 'task_id'.",
                code="missing_task_id",
                hint=(
                    "Pasá el task_id que devolvió create_song. Si lo perdiste, buscalo en "
                    "el historial reciente de la conversación — Treblo no expone un "
                    "endpoint de listado."
                ),
            )
        max_wait = float(params.get("max_wait_seconds") or _MAX_POLL_SECONDS)

        status, result = await self._poll_task(task_id, max_wait)

        if status == _STATUS_FAILURE:
            error_message = result.get("error_message") if isinstance(result, dict) else None
            return _err(
                f"La generación '{task_id}' falló (status=FAILURE).",
                code="generation_failed",
                hint=(
                    "Treblo NO debita créditos cuando una generación falla. Contale al "
                    "usuario el error_message y ofrecele reintentar con create_song."
                ),
                detail={"task_id": task_id, "error_message": error_message},
            )
        if status != _STATUS_SUCCESS:
            return _err(
                f"La canción todavía no está lista (status='{status}') tras esperar "
                f"{int(max_wait)}s.",
                code="not_ready_yet",
                hint=(
                    "Decile al usuario que todavía está procesando y que en un minuto te "
                    "vuelva a pedir la descarga. NO reintentes automáticamente."
                ),
                detail={"task_id": task_id, "status": status},
            )

        audio_url = _first_song_path(result) if isinstance(result, dict) else None
        if not audio_url:
            return _err(
                f"La generación '{task_id}' está en SUCCESS pero 'song_paths' vino vacío.",
                code="no_audio_url",
                hint=(
                    f"Puede que hayan pasado más de {_RETENTION_HOURS}h desde la "
                    "generación (Treblo borra las canciones del CDN al cabo de una "
                    "semana). Reportale al usuario el detail; si caducó, hay que "
                    "regenerar."
                ),
                detail={"result": result},
            )

        dest = resolve_download_dir() / f"{task_id}{_guess_extension(audio_url)}"
        await _stream_download(audio_url, dest)

        return {
            "success": True,
            "task_id": task_id,
            "path": str(dest),
            "size_bytes": dest.stat().st_size,
            "audio_url": audio_url,
            "model_version": result.get("model_version") if isinstance(result, dict) else None,
            "hint": (
                "Descargada al workspace. Si el usuario la quiere escuchar en Telegram, "
                "mandásela con send_to_telegram usando content_type='audio' y este 'path'."
            ),
        }

    async def _poll_task(self, task_id: str, max_wait: float) -> tuple[str, Any]:
        """Pollea el status hasta un estado terminal o timeout.

        Devuelve ``(status, result)``. ``result`` es el payload de
        ``GET /generations/{task_id}`` solo cuando el status es terminal; en
        cualquier otro caso es ``None``.
        """
        elapsed = 0.0
        last_status = "timeout"
        async with httpx.AsyncClient(timeout=_DEFAULT_TIMEOUT) as client:
            while True:
                resp = await client.get(
                    f"{self._base_url()}/generations/status/{task_id}", headers=self._headers()
                )
                resp.raise_for_status()
                status = _parse_status(_json_or_text(resp))
                if status:
                    last_status = status
                if status in _TERMINAL_STATUSES:
                    result_resp = await client.get(
                        f"{self._base_url()}/generations/{task_id}", headers=self._headers()
                    )
                    result_resp.raise_for_status()
                    return status, _json_or_text(result_resp)
                if elapsed >= max_wait:
                    break
                await asyncio.sleep(_POLL_INTERVAL_SECONDS)
                elapsed += _POLL_INTERVAL_SECONDS
        return last_status, None

    # ------------------------------------------------------------------
    # Construcción del payload
    # ------------------------------------------------------------------

    def _resolve_version(self, params: dict[str, Any]) -> str:
        return str(params.get("model_version") or self._default_model_version()).strip().lower()

    def _build_payload(
        self, params: dict[str, Any], *, version: str, extend: bool
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """Arma el body de generación validando las trampas documentadas del API.

        Devuelve ``(payload, None)`` si está OK, o ``({}, error)`` si hay que
        abortar ANTES de gastar la llamada.
        """
        allowed = list(_COMMON_PAYLOAD_FIELDS)
        allowed += list(_V3_ONLY_FIELDS) if version == "v3" else list(_V2_ONLY_FIELDS)
        if extend:
            allowed += list(_EXTEND_COMMON_FIELDS)
            allowed += list(_EXTEND_V3_FIELDS) if version == "v3" else list(_EXTEND_V2_FIELDS)

        # Un campo que existe en el API pero NO en esta combinación (versión /
        # create-vs-extend) se RECHAZA, no se descarta. Descartarlo en silencio
        # hace que el LLM le diga al usuario "lo generé a 85 BPM" cuando el bpm
        # nunca salió a la red: una acción fantasma. Misma regla que el invariante
        # `scheduler-trigger-type-mutable` de CLAUDE.md.
        rejected = sorted(
            f for f in _ALL_KNOWN_FIELDS - set(allowed) if _carries_intent(f, params.get(f))
        )
        if rejected:
            contexto = f"{version}/extend" if extend else version
            detalles = " ".join(
                _WRONG_VERSION_HINTS[f] for f in rejected if f in _WRONG_VERSION_HINTS
            )
            return {}, _err(
                f"Bloqueado ANTES de llamar al API: pediste {', '.join(rejected)}, que no "
                f"existe(n) en {contexto}. No se envió NADA a Treblo y no se gastaron créditos.",
                code="wrong_version_field",
                hint=(
                    f"{detalles} ACCIÓN: volvé a llamar create_song con los MISMOS "
                    f"parámetros pero OMITIENDO {', '.join(rejected)} (no los pongas en "
                    "null ni en 0: no los incluyas). Esto NO es un fallo del API ni de la "
                    "tool enviando campos de más — es la tool frenándote a vos. NUNCA le "
                    "digas al usuario que aplicaste un parámetro que fue rechazado."
                ).strip(),
                detail={"rejected": rejected, "context": contexto, "sent_to_api": False},
            )

        payload: dict[str, Any] = {}
        for field in allowed:
            value = params.get(field)
            if not _is_provided(value):
                continue
            payload[field] = value

        if not extend and not any(k in payload for k in ("prompt", "tags", "lyrics")):
            return {}, _err(
                "Hace falta al menos uno de 'prompt', 'tags' o 'lyrics'.",
                code="missing_input",
                hint=(
                    "Lo recomendado por Treblo es mandar SOLO 'prompt' (ej: 'a chill "
                    "lofi beat for studying') y dejar que el modelo infiera tags, letra "
                    "y strengths. Pasá 'lyrics' solo si el usuario te dio una letra."
                ),
            )

        # Trampa #2 (v3): exactamente uno de prompt_strength / style_scale puede ser
        # > 1.0. Se valida acá para no quemar la llamada contra un 422.
        if version == "v3":
            ps = _as_float(payload.get("prompt_strength"))
            ss = _as_float(payload.get("style_scale"))
            if ps is not None and ps > 1.0 and (ss is None or ss > 1.0):
                return {}, _err(
                    "En v3, exactamente uno de 'prompt_strength' y 'style_scale' puede "
                    f"ser > 1.0 (recibí prompt_strength={ps}, style_scale={ss or 4.5}).",
                    code="invalid_strength_combo",
                    hint=(
                        "Si subís prompt_strength por encima de 1.0, tenés que bajar "
                        "style_scale a 1.0 en la misma llamada. Lo MEJOR es no mandar "
                        "ninguno de los dos: los defaults están tuneados."
                    ),
                )
            if ps is not None and not (1.0 <= ps <= 4.0):
                return {}, _err(
                    f"'prompt_strength' fuera de rango: {ps}. En v3 el rango es 1.0 – 4.0.",
                    code="invalid_prompt_strength",
                    hint="Omitilo para usar el default (1.0).",
                )
            if ss is not None and not (1.0 <= ss <= 12.0):
                return {}, _err(
                    f"'style_scale' fuera de rango: {ss}. En v3 el rango es 1.0 – 12.0.",
                    code="invalid_style_scale",
                    hint="Omitilo para usar el default (4.5).",
                )

        error = _validate_length_range(payload.get("length_range"))
        if error:
            return {}, error

        fmt = payload.get("output_format") or self._default_output_format()
        if fmt not in _OUTPUT_FORMATS:
            return {}, _err(
                f"'output_format' inválido: '{fmt}'.",
                code="invalid_output_format",
                hint=f"Valores válidos: {', '.join(_OUTPUT_FORMATS)}. Para Telegram usá mp3.",
            )
        payload["output_format"] = fmt

        bit_rate = payload.get("output_bit_rate")
        if bit_rate is not None:
            if fmt not in ("mp3", "m4a"):
                return {}, _err(
                    f"'output_bit_rate' solo aplica a mp3 y m4a (output_format='{fmt}').",
                    code="invalid_bit_rate",
                    hint="Sacá output_bit_rate, o cambiá output_format a 'mp3'.",
                )
            if int(bit_rate) not in _BIT_RATES:
                return {}, _err(
                    f"'output_bit_rate' inválido: {bit_rate}.",
                    code="invalid_bit_rate",
                    hint=f"Bit rates soportados (kbps): {', '.join(str(b) for b in _BIT_RATES)}.",
                )

        # Instrumental sin letra: la doc dice que en ese caso solo valen tags/prompt.
        if payload.get("instrumental") and payload.get("lyrics"):
            payload.pop("lyrics")

        return payload, None


# ----------------------------------------------------------------------
# Utilidades libres
# ----------------------------------------------------------------------


def _err(
    message: str,
    *,
    code: str | None = None,
    hint: str | None = None,
    detail: Any = None,
) -> dict[str, Any]:
    """Construye un error estructurado que el LLM puede interpretar y accionar.

    - ``message``: una frase clara de qué falló.
    - ``code``: categoría machine-readable (ej: 'missing_input', 'auth_failed').
    - ``hint``: instrucción explícita de qué hacer ahora (cómo reintentar).
    - ``detail``: payload crudo de la API o info adicional.
    """
    out: dict[str, Any] = {"success": False, "error": message}
    if code:
        out["code"] = code
    if hint:
        out["hint"] = hint
    if detail is not None:
        out["detail"] = detail
    return out


def _invalid_version(version: str) -> dict[str, Any]:
    return _err(
        f"model_version inválido: '{version}'.",
        code="invalid_model_version",
        hint=(
            f"Valores válidos: {', '.join(_MODEL_VERSIONS)}. Usá v3 (default) salvo que "
            "el usuario pida explícitamente v2, que está deprecado."
        ),
    )


def _parse_status(payload: Any) -> str:
    """Normaliza la respuesta de ``GET /generations/status/{task_id}``.

    El endpoint devuelve un **JSON string pelado** (``"SUCCESS"``) por default, y
    un objeto ``{"status": ..., "alignment_status": ...}`` con
    ``include_alignment=true``. Aceptamos ambas formas: si mañana Treblo cambia el
    default a objeto, el engine no se rompe.
    """
    if isinstance(payload, str):
        return payload.strip().strip('"').upper()
    if isinstance(payload, dict):
        raw = payload.get("status")
        if isinstance(raw, str):
            return raw.strip().upper()
    return ""


def _first_song_path(result: dict[str, Any]) -> str | None:
    """Primera URL de ``song_paths``, o ``None`` si el array vino vacío/ausente."""
    paths = result.get("song_paths")
    if isinstance(paths, list):
        for item in paths:
            if isinstance(item, str) and item.startswith(("http://", "https://")):
                return item
    return None


def _as_float(value: Any) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _safe_sum(*values: Any) -> int | None:
    total = 0
    seen = False
    for v in values:
        if isinstance(v, int):
            total += v
            seen = True
    return total if seen else None


def _validate_length_range(value: Any) -> dict[str, Any] | None:
    """``length_range`` = ``[min, max]``, múltiplos de 30, min 0-270, max 30-300."""
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return _err(
            f"'length_range' tiene que ser [min_seconds, max_seconds]; recibí: {value!r}.",
            code="invalid_length_range",
            hint="Ejemplo: length_range=[60, 120]. Omitilo para dejar la duración libre.",
        )
    try:
        low, high = int(value[0]), int(value[1])
    except (TypeError, ValueError):
        return _err(
            f"'length_range' tiene que contener dos enteros; recibí: {value!r}.",
            code="invalid_length_range",
            hint="Ejemplo: length_range=[60, 120].",
        )
    if low % 30 or high % 30:
        return _err(
            f"'length_range' tiene que usar múltiplos de 30; recibí [{low}, {high}].",
            code="invalid_length_range",
            hint="Redondeá a múltiplos de 30, ej: [60, 120].",
        )
    if not (0 <= low <= 270):
        return _err(
            f"'length_range' min fuera de rango: {low}. Válido: 0–270.",
            code="invalid_length_range",
            hint="Bajá el mínimo a 270 o menos.",
        )
    if not (30 <= high <= 300):
        return _err(
            f"'length_range' max fuera de rango: {high}. Válido: 30–300.",
            code="invalid_length_range",
            hint="Ajustá el máximo entre 30 y 300 segundos (5 minutos es el techo).",
        )
    if low > high:
        return _err(
            f"'length_range' invertido: min={low} > max={high}.",
            code="invalid_length_range",
            hint="Poné el menor primero, ej: [60, 120].",
        )
    return None


def _json_or_text(resp: httpx.Response) -> Any:
    try:
        return resp.json()
    except ValueError:
        return resp.text


def _parse_error_body(resp: httpx.Response) -> Any:
    """Cuerpo del error como dict si es JSON, sino texto truncado."""
    try:
        body = resp.json()
        if isinstance(body, (dict, list)):
            return body
        return str(body)[:500]
    except ValueError:
        try:
            return resp.text[:500]
        except Exception:  # noqa: BLE001
            return "<sin cuerpo>"


# Mapa status code → (code, hint) para errores HTTP de Treblo.
# El hint le dice al LLM qué hacer SIN que tenga que adivinar.
_HTTP_ERROR_MAP: dict[int, tuple[str, str]] = {
    400: (
        "bad_request",
        "Treblo rechazó la request. Si venías de streaming, la canción todavía no "
        "llegó a GENERATING_STREAMING_READY. Mirá el 'detail' antes de reintentar.",
    ),
    401: (
        "auth_failed",
        "La api_key de Treblo es inválida o expiró. Pedile al usuario una key nueva "
        "(https://treblo.com/developers) y guardala con operation=configure. NO "
        "reintentes la operación actual.",
    ),
    402: (
        "payment_required",
        "La cuenta de Treblo se quedó sin créditos. Una canción cuesta 100. Pedile al "
        "usuario que revise su plan en https://treblo.com/developers/pricing. NO reintentes.",
    ),
    403: (
        "auth_failed",
        "La api_key no tiene permisos para esta operación. Pedile al usuario que "
        "verifique la key en su dashboard de Treblo. NO reintentes.",
    ),
    404: (
        "not_found",
        "El task_id no existe. Verificá que sea el que devolvió create_song. OJO: "
        "Treblo borra las generaciones al cabo de una semana. NO inventes un task_id.",
    ),
    422: (
        "invalid_input",
        "Treblo rechazó los parámetros. Mirá 'detail' para ver qué campo está mal. La "
        "causa más común es mandar tags vacíos o combinar prompt_strength y style_scale "
        "ambos > 1.0. Lo más seguro es reintentar mandando SOLO 'prompt'. NO reintentes "
        "con los mismos params: vas a fallar igual.",
    ),
    429: (
        "rate_limit",
        "Demasiadas requests a Treblo. Esperá ~30 segundos antes de reintentar.",
    ),
    500: ("server_error", "Treblo tuvo un error interno (5xx). Reintentá en 1-2 minutos."),
    502: ("server_error", "Treblo devolvió 502 Bad Gateway. Reintentá en 1-2 minutos."),
    503: ("server_error", "Treblo está saturado (503). Reintentá en 1-2 minutos."),
}


def _guess_extension(url: str) -> str:
    lower = url.split("?", 1)[0].lower()
    for ext in (".mp3", ".wav", ".flac", ".m4a", ".ogg"):
        if lower.endswith(ext):
            return ext
    return ".mp3"


async def _stream_download(url: str, dest: Path) -> None:
    """Baja el audio del CDN de Treblo al workspace.

    Se baja SIEMPRE en lugar de guardar la URL: el CDN borra las canciones a las
    168 horas de generadas. Una URL persistida es una promesa que caduca.
    """
    async with httpx.AsyncClient(timeout=_DOWNLOAD_TIMEOUT, follow_redirects=True) as client:
        async with client.stream("GET", url) as resp:
            resp.raise_for_status()
            with dest.open("wb") as f:
                async for chunk in resp.aiter_bytes(chunk_size=64 * 1024):
                    f.write(chunk)
