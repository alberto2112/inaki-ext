"""Engine de Ideogram: genera y edita imágenes con Ideogram 4.5 via httpx.

Una sola ruta de la API v2 (``https://api.ideogram.ai``, auth por header ``Api-Key``):

  - ``POST /v2/image/generate/ideogram-4-5`` — genera. Acepta ``application/json``
    o, si hay imágenes fuente (``images``), ``multipart/form-data``: con fuentes
    la MISMA ruta edita (la primera imagen es la editada, el resto referencias).
  - El mismo POST con ``?dry_run=true`` valida y cotiza sin generar ni cobrar:
    devuelve un ``PriceQuote`` (dinero en millonésimas de USD).

Particularidades que este engine encapsula:

1. **Las URLs de las imágenes caducan.** La generación se pide en modo síncrono
   (el default del API) y cada imagen se baja al workspace en el mismo turno. Al
   LLM se le devuelve el path local, nunca la URL como si fuera permanente.
2. **No hay endpoint de saldo con API key** (los de créditos piden JWT de sesión),
   así que el coste se consulta con ``quote`` (dry_run, gratis).
3. **Una imagen que no pasa el filtro de seguridad vuelve con ``url`` vacía**
   (``is_image_safe: false``). Se cuenta como ``blocked`` y se le dice al LLM:
   si no, le promete al usuario una imagen que no existe.
4. **``seed: 0`` es el relleno típico del LLM, no una intención.** Mandarlo haría
   que cada "otra versión" salga idéntica, así que se trata como ausencia. Los
   campos que no aplican a la operación (fuentes en ``generate``, ``very_low`` o
   ``size=source`` sin fuentes) son error explícito, nunca descarte mudo.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

from inaki.tools import IToolConfigStore
from ext.ideogram.tools.engine.config_store import IdeogramConfigStore
from ext.ideogram.tools.engine.workspace import resolve_output_dir, resolve_workspace_root

logger = logging.getLogger(__name__)

_DEFAULT_BASE_URL = "https://api.ideogram.ai"
_GENERATE_PATH = "/v2/image/generate/ideogram-4-5"
_SETUP_URL = "https://developer.ideogram.ai/ideogram-api/api-setup"

# Síncrono: el POST espera a que las imágenes estén listas. Hasta 8 imágenes en
# calidad alta pueden tardar; el techo es generoso para no cortar una generación
# que ya se está cobrando.
_GENERATE_TIMEOUT = 240.0
_DEFAULT_TIMEOUT = 30.0
_DOWNLOAD_TIMEOUT = 120.0

_QUALITIES = ("very_low", "low", "medium", "high")
_CONFIGURABLE_QUALITIES = ("low", "medium", "high")
_MAGIC_PROMPT_MODES = ("auto", "on", "off")
_BACKGROUNDS = ("auto", "transparent", "opaque")
_MAX_IMAGES = 8
_MAX_SOURCES = 5
_MAX_SOURCE_BYTES = 25 * 1024 * 1024
_MAX_PROMPT_CHARS = 10_000
_SEED_MAX = 2_147_483_647
# Tamaño de ``generate`` cuando ni el LLM ni ``default_size`` dicen nada. Sin él,
# Ideogram usa ``auto``, que se factura SIEMPRE como 2K; 1024x1024 entra en el
# tramo 1K. ``configure`` con ``default_size='auto'`` vuelve al comportamiento
# del API. En ``edit`` no aplica: ahí el API elige según la imagen fuente.
_DEFAULT_SIZE = "1024x1024"
_FINAL_PROMPT_PREVIEW_CHARS = 1_000

_SIZE_RE = re.compile(r"^(\d+)x(\d+)$")

_OPERATIONS = ("configure", "show_config", "generate", "edit", "quote")


class _Rechazo(Exception):
    """Validación local fallida: lleva el dict de error listo para el LLM."""

    def __init__(self, error: dict[str, Any]) -> None:
        super().__init__(error.get("error"))
        self.error = error


def _err(message: str, *, code: str, hint: str, detail: Any = None) -> dict[str, Any]:
    out: dict[str, Any] = {"success": False, "error": message, "code": code, "hint": hint}
    if detail is not None:
        out["detail"] = detail
    return out


def _is_provided(value: Any) -> bool:
    """¿El LLM realmente pasó este campo? Un string o contenedor vacío es ausencia."""
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple, dict, set)):
        return bool(value)
    return True


class IdeogramEngine:
    """Dispatcher de operaciones de la tool ``ideogram``."""

    def __init__(
        self,
        config_store: IToolConfigStore,
        *,
        output_dir: Callable[[], Path] = resolve_output_dir,
        workspace_root: Callable[[], Path] = resolve_workspace_root,
    ) -> None:
        self._config_store = IdeogramConfigStore(config_store)
        self._output_dir = output_dir
        self._workspace_root = workspace_root
        self._config: dict[str, Any] = {}
        self._reload_config()

    def _reload_config(self) -> None:
        self._config = self._config_store.load()

    def _api_key(self) -> str | None:
        return (self._config.get("api_key") or "").strip() or None

    def _base_url(self) -> str:
        return (self._config.get("base_url") or _DEFAULT_BASE_URL).rstrip("/")

    def _headers(self, api_key: str | None = None) -> dict[str, str]:
        return {"Accept": "application/json", "Api-Key": api_key or self._api_key() or ""}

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
                return await self._configure(kwargs)
            if operation == "show_config":
                return self._show_config()

            if not self._api_key():
                return _err(
                    "No hay API key configurada para Ideogram.",
                    code="not_configured",
                    hint=(
                        "Pedile al usuario su API key de Ideogram (se crea en la sección "
                        f"API de su cuenta, ver {_SETUP_URL}) y guardala con "
                        "operation=configure (parámetro 'api_key')."
                    ),
                )

            if operation == "generate":
                return await self._generate(kwargs, editing=False)
            if operation == "edit":
                return await self._generate(kwargs, editing=True)
            if operation == "quote":
                return await self._quote(kwargs)
            return _err(
                f"Operación desconocida: '{operation}'.",
                code="unknown_operation",
                hint=f"Reintentá con una de estas operations: {', '.join(_OPERATIONS)}.",
            )
        except _Rechazo as rechazo:
            return rechazo.error
        except httpx.HTTPStatusError as exc:
            return _http_error(exc, operation)
        except httpx.TimeoutException as exc:
            return _err(
                f"Timeout esperando respuesta de Ideogram en operation='{operation}'.",
                code="timeout",
                hint=(
                    "Ideogram tardó demasiado. OJO: la generación pudo haber terminado "
                    "y cobrarse del lado de Ideogram aunque acá no llegó. Avisale al "
                    "usuario antes de reintentar."
                ),
                detail=str(exc),
            )
        except httpx.ConnectError as exc:
            return _err(
                f"No se pudo conectar a Ideogram en operation='{operation}'.",
                code="connection_error",
                hint="Verificá la conexión a internet. No se generó ni cobró nada.",
                detail=str(exc),
            )
        except httpx.HTTPError as exc:
            return _err(
                f"Error HTTP llamando a Ideogram en operation='{operation}'.",
                code="http_error",
                hint="Reintentá una vez. Si vuelve a fallar, reportale al usuario el detail.",
                detail=str(exc),
            )
        except Exception as exc:  # noqa: BLE001 — superficie hacia el LLM
            logger.exception("ideogram: error inesperado en operation='%s'", operation)
            return _err(
                f"Error inesperado en operation='{operation}': {type(exc).__name__}.",
                code="internal_error",
                hint="No reintentes automáticamente — reportale al usuario el detail.",
                detail=str(exc),
            )

    # ------------------------------------------------------------------
    # configure / show_config
    # ------------------------------------------------------------------

    async def _configure(self, params: dict[str, Any]) -> dict[str, Any]:
        data: dict[str, Any] = {}
        for field in ("api_key", "base_url", "default_quality", "default_size"):
            val = str(params.get(field) or "").strip()
            if val:
                data[field] = val
        if not data:
            return _err(
                "No se pasaron campos para configurar.",
                code="missing_config_fields",
                hint=(
                    "Como mínimo pasá api_key='<Ideogram API key>'. Opcionalmente "
                    "default_quality ('low' | 'medium' | 'high') y default_size "
                    "('auto' o un preset como '1024x1024')."
                ),
            )
        quality = data.get("default_quality")
        if quality is not None:
            data["default_quality"] = quality = quality.lower()
            if quality not in _CONFIGURABLE_QUALITIES:
                return _err(
                    f"default_quality inválido: '{quality}'.",
                    code="invalid_quality",
                    hint=(
                        f"Valores válidos: {', '.join(_CONFIGURABLE_QUALITIES)}. 'very_low' "
                        "solo sirve para ediciones, no puede ser el default."
                    ),
                )
        if "default_size" in data:
            data["default_size"] = _validate_size(data["default_size"], editing=False)

        warning: str | None = None
        key = data.get("api_key")
        if key:
            warning = await self._verify_key(key, data.get("base_url"))

        self._config_store.save(data)
        self._reload_config()
        out: dict[str, Any] = {
            "success": True,
            "message": "Configuración de Ideogram guardada.",
            "configured_fields": list(data.keys()),
        }
        if key:
            out["key_verified"] = warning is None
        if warning:
            out["warning"] = warning
        return out

    async def _verify_key(self, key: str, base_url: str | None) -> str | None:
        """Prueba la key con un dry_run (no genera ni cobra).

        Una key rechazada (401/403) aborta el configure con error. Cualquier otro
        fallo (red, 5xx) no prueba nada sobre la key: se guarda igual y se avisa.
        """
        base = (base_url or self._base_url()).rstrip("/")
        try:
            async with httpx.AsyncClient(timeout=_DEFAULT_TIMEOUT) as client:
                resp = await client.post(
                    f"{base}{_GENERATE_PATH}",
                    params={"dry_run": "true"},
                    json={"prompt": "key check"},
                    headers=self._headers(key),
                )
        except httpx.HTTPError as exc:
            return f"No se pudo verificar la key contra Ideogram ({type(exc).__name__})."
        if resp.status_code in (401, 403):
            raise _Rechazo(
                _err(
                    "Ideogram rechazó la API key: no se guardó.",
                    code="auth_failed",
                    hint=(
                        "La key es inválida o fue revocada. Pedile al usuario que la copie "
                        "de nuevo desde su cuenta de Ideogram (sección API)."
                    ),
                    detail={"status": resp.status_code, "body": _parse_error_body(resp)},
                )
            )
        if resp.status_code >= 400:
            return f"La verificación de la key devolvió HTTP {resp.status_code}; se guardó igual."
        return None

    def _show_config(self) -> dict[str, Any]:
        masked = self._config_store.masked()
        if not masked:
            return {
                "success": True,
                "configured": False,
                "message": "No hay configuración. Usá operation=configure con 'api_key'.",
            }
        return {"success": True, "configured": True, "config": masked}

    # ------------------------------------------------------------------
    # generate / edit / quote
    # ------------------------------------------------------------------

    async def _generate(self, params: dict[str, Any], *, editing: bool) -> dict[str, Any]:
        fields, files = self._build_request(params, editing=editing)
        body = await self._post(fields, files, dry_run=False, timeout=_GENERATE_TIMEOUT)
        items = body.get("data") if isinstance(body, dict) else None
        if not isinstance(items, list) or not items:
            return _err(
                "Ideogram respondió sin imágenes.",
                code="unexpected_response",
                hint="Reportale al usuario el detail; no reintentes en loop (cada intento cobra).",
                detail=body,
            )

        generation_id = str(body.get("generation_id") or "")
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        tag = re.sub(r"[^A-Za-z0-9]", "", generation_id)[:8] or "img"
        out_dir = self._output_dir()

        images: list[dict[str, Any]] = []
        blocked = 0
        async with httpx.AsyncClient(timeout=_DOWNLOAD_TIMEOUT, follow_redirects=True) as client:
            for index, item in enumerate(items, start=1):
                url = item.get("url")
                if not item.get("is_image_safe") or not url:
                    blocked += 1
                    continue
                entry: dict[str, Any] = {
                    "resolution": item.get("resolution"),
                    "seed": item.get("seed"),
                }
                try:
                    resp = await client.get(url)
                    resp.raise_for_status()
                    content = resp.content
                    suffix = _image_suffix(content, resp.headers.get("content-type", ""))
                    dest = out_dir / f"ideogram_{stamp}_{tag}_{index}{suffix}"
                    dest.write_bytes(content)
                    entry["path"] = str(dest)
                except httpx.HTTPError as exc:
                    # La generación ya se cobró: no se tira el resultado, se entrega
                    # la URL (caduca) para que el usuario la pueda bajar igual.
                    entry["url"] = url
                    entry["download_error"] = f"{type(exc).__name__}: {exc}"
                images.append(entry)

        if not images:
            return _err(
                f"Ideogram filtró las {blocked} imagen(es) por seguridad: no hay ningún fichero.",
                code="unsafe_output",
                hint=(
                    "La generación corrió, así que probablemente se cobró. Decíselo al "
                    "usuario y, si quiere reintentar, reformulá el prompt evitando lo que "
                    "pudo disparar el filtro. No reintentes el mismo prompt."
                ),
                detail={"generation_id": generation_id},
            )

        transparent = fields.get("background") == "transparent"
        out: dict[str, Any] = {
            "success": True,
            "generation_id": generation_id,
            "seed": body.get("seed"),
            "images": images,
            "next_step": (
                "Show the result to the user with send_to_telegram: content_type='photo' "
                "for one image, 'album' (filename = list of paths) for several"
                + (
                    ", or 'file' to keep the transparent background (Telegram photos lose "
                    "the alpha channel)."
                    if transparent
                    else "."
                )
            ),
        }
        final_prompt = items[0].get("prompt")
        if isinstance(final_prompt, str) and final_prompt:
            out["final_prompt"] = _preview(final_prompt)
        if blocked:
            out["blocked"] = blocked
            out["blocked_note"] = (
                f"{blocked} imagen(es) no pasaron el filtro de seguridad de Ideogram y "
                "no se entregan. Decíselo al usuario."
            )
        if any("download_error" in img for img in images):
            out["download_note"] = (
                "Alguna imagen no se pudo bajar. Su URL caduca: pasásela al usuario ya."
            )
        return out

    async def _quote(self, params: dict[str, Any]) -> dict[str, Any]:
        editing = _is_provided(params.get("source_images"))
        fields, files = self._build_request(params, editing=editing)
        body = await self._post(fields, files, dry_run=True, timeout=_DEFAULT_TIMEOUT)
        if not isinstance(body, dict) or "usd_micros" not in body:
            return _err(
                "Ideogram respondió a la cotización con un formato inesperado.",
                code="unexpected_response",
                hint="Reportale al usuario el detail.",
                detail=body,
            )
        out: dict[str, Any] = {
            "success": True,
            "operation_quoted": "edit" if editing else "generate",
            "usd": round(int(body["usd_micros"]) / 1_000_000, 4),
            "qualifier": body.get("qualifier"),
            "quantity": body.get("quantity"),
            "billing_identifier": body.get("billing_identifier"),
            "note": "Cotización sin coste: no se generó ni cobró nada.",
        }
        if body.get("credit_millis") is not None:
            out["credits"] = int(body["credit_millis"]) / 1000
        if body.get("upper_bound_usd_micros") is not None:
            out["upper_bound_usd"] = round(int(body["upper_bound_usd_micros"]) / 1_000_000, 4)
        return out

    async def _post(
        self,
        fields: dict[str, Any],
        files: list[tuple[str, tuple[str, bytes, str]]],
        *,
        dry_run: bool,
        timeout: float,
    ) -> Any:
        url = f"{self._base_url()}{_GENERATE_PATH}"
        query = {"dry_run": "true"} if dry_run else None
        async with httpx.AsyncClient(timeout=timeout) as client:
            if files:
                form = {k: _form_value(v) for k, v in fields.items()}
                resp = await client.post(
                    url, params=query, data=form, files=files, headers=self._headers()
                )
            else:
                resp = await client.post(url, params=query, json=fields, headers=self._headers())
            resp.raise_for_status()
            return _json_or_text(resp)

    # ------------------------------------------------------------------
    # Construcción y validación de la request
    # ------------------------------------------------------------------

    def _build_request(
        self, params: dict[str, Any], *, editing: bool
    ) -> tuple[dict[str, Any], list[tuple[str, tuple[str, bytes, str]]]]:
        """Traduce los params del LLM al body de Ideogram, o lanza ``_Rechazo``."""
        prompt = str(params.get("prompt") or "").strip()
        if not prompt:
            raise _Rechazo(
                _err(
                    "Falta 'prompt'.",
                    code="missing_prompt",
                    hint=(
                        "Describí la imagen (o, en edit, el cambio a aplicar) en 'prompt'. "
                        "No se envió nada."
                    ),
                )
            )
        if len(prompt) > _MAX_PROMPT_CHARS:
            raise _Rechazo(
                _err(
                    f"'prompt' demasiado largo ({len(prompt)} caracteres, máximo "
                    f"{_MAX_PROMPT_CHARS}).",
                    code="prompt_too_long",
                    hint="Acortá el prompt. No se envió nada.",
                )
            )

        has_sources = _is_provided(params.get("source_images"))
        if has_sources and not editing:
            raise _Rechazo(
                _err(
                    "'source_images' no aplica a operation='generate'.",
                    code="source_images_require_edit",
                    hint=(
                        "Para modificar o tomar como referencia imágenes existentes usá "
                        "operation='edit'. No se envió nada."
                    ),
                )
            )
        if editing and not has_sources:
            raise _Rechazo(
                _err(
                    "operation='edit' necesita 'source_images'.",
                    code="missing_source_images",
                    hint=(
                        "Pasá en 'source_images' el path (dentro del workspace) de la imagen "
                        "a editar; si el usuario la mandó por Telegram, bajala antes con "
                        "download_from_telegram. Para crear una imagen desde cero usá "
                        "operation='generate'. No se envió nada."
                    ),
                )
            )

        fields: dict[str, Any] = {"prompt": prompt}

        magic = params.get("magic_prompt")
        if _is_provided(magic):
            magic = str(magic).strip().lower()
            if magic not in _MAGIC_PROMPT_MODES:
                raise _Rechazo(
                    _err(
                        f"magic_prompt inválido: '{magic}'.",
                        code="invalid_magic_prompt",
                        hint=f"Valores válidos: {', '.join(_MAGIC_PROMPT_MODES)}.",
                    )
                )
            fields["magic_prompt"] = magic

        size = params.get("size") if _is_provided(params.get("size")) else None
        if size is None and not editing:
            size = self._config.get("default_size") or _DEFAULT_SIZE
        if size is not None:
            fields["size"] = _validate_size(str(size), editing=editing)

        quality = params.get("quality") if _is_provided(params.get("quality")) else None
        if quality is None and not editing:
            quality = self._config.get("default_quality")
        if quality is not None:
            quality = str(quality).strip().lower()
            if quality not in _QUALITIES:
                raise _Rechazo(
                    _err(
                        f"quality inválido: '{quality}'.",
                        code="invalid_quality",
                        hint=f"Valores válidos: {', '.join(_QUALITIES)}.",
                    )
                )
            if quality == "very_low" and not editing:
                raise _Rechazo(
                    _err(
                        "quality='very_low' solo existe para ediciones.",
                        code="very_low_requires_edit",
                        hint="En generate usá 'low' para lo más barato. No se envió nada.",
                    )
                )
            fields["quality"] = quality

        background = params.get("background")
        if _is_provided(background):
            background = str(background).strip().lower()
            if background not in _BACKGROUNDS:
                raise _Rechazo(
                    _err(
                        f"background inválido: '{background}'.",
                        code="invalid_background",
                        hint=f"Valores válidos: {', '.join(_BACKGROUNDS)}.",
                    )
                )
            fields["background"] = background

        num_images = params.get("num_images")
        if _is_provided(num_images):
            n = _as_int(num_images, "num_images")
            if not 1 <= n <= _MAX_IMAGES:
                raise _Rechazo(
                    _err(
                        f"num_images fuera de rango: {n}. Válido: 1–{_MAX_IMAGES}.",
                        code="invalid_num_images",
                        hint="Cada imagen se cobra aparte. No se envió nada.",
                    )
                )
            fields["num_images"] = n

        seed = params.get("seed")
        if _is_provided(seed):
            s = _as_int(seed, "seed")
            if not 0 <= s <= _SEED_MAX:
                raise _Rechazo(
                    _err(
                        f"seed fuera de rango: {s}. Válido: 0–{_SEED_MAX}.",
                        code="invalid_seed",
                        hint="Omití 'seed' salvo que quieras reproducir una imagen previa.",
                    )
                )
            # 0 es el relleno típico del LLM: mandarlo haría idénticas todas las
            # "otra versión". Ver docstring del módulo, punto 4.
            if s != 0:
                fields["seed"] = s

        files: list[tuple[str, tuple[str, bytes, str]]] = []
        if editing:
            files = self._load_sources(params.get("source_images"))
        return fields, files

    def _load_sources(self, raw: Any) -> list[tuple[str, tuple[str, bytes, str]]]:
        paths = [raw] if isinstance(raw, str) else list(raw or [])
        paths = [str(p).strip() for p in paths if _is_provided(p)]
        if len(paths) > _MAX_SOURCES:
            raise _Rechazo(
                _err(
                    f"Demasiadas source_images: {len(paths)} (máximo {_MAX_SOURCES}).",
                    code="too_many_sources",
                    hint="La primera es la que se edita; el resto son referencias. Quitá alguna.",
                )
            )
        root = self._workspace_root()
        files: list[tuple[str, tuple[str, bytes, str]]] = []
        for raw_path in paths:
            path = Path(raw_path).expanduser()
            if not path.is_absolute():
                path = root / path
            if not path.is_file():
                raise _Rechazo(
                    _err(
                        f"No existe la imagen fuente: {path}.",
                        code="source_not_found",
                        hint=(
                            "Pasá un path real dentro del workspace (relativo a "
                            f"{root} o absoluto). No inventes paths. No se envió nada."
                        ),
                    )
                )
            size = path.stat().st_size
            if size > _MAX_SOURCE_BYTES:
                raise _Rechazo(
                    _err(
                        f"La imagen {path.name} pesa {size // (1024 * 1024)} MB (máximo 25 MB).",
                        code="source_too_large",
                        hint="Usá una versión más liviana de la imagen. No se envió nada.",
                    )
                )
            content = path.read_bytes()
            # Se valida por los bytes, no por la extensión: además de lo que acepta
            # Ideogram, impide que un path cualquiera del disco salga a un tercero.
            mime = _sniff_image_mime(content)
            if mime is None:
                raise _Rechazo(
                    _err(
                        f"{path.name} no es una imagen JPEG, PNG ni WEBP.",
                        code="unsupported_source",
                        hint="Ideogram solo acepta JPEG, PNG o WEBP. No se envió nada.",
                    )
                )
            files.append(("images", (path.name, content, mime)))
        return files


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------


def _validate_size(raw: str, *, editing: bool) -> str:
    size = raw.strip().lower().replace(" ", "").replace("*", "x").replace("×", "x")
    if size == "auto":
        return size
    if size == "source":
        if not editing:
            raise _Rechazo(
                _err(
                    "size='source' solo aplica a ediciones.",
                    code="invalid_size",
                    hint="En generate usá 'auto' o un preset como '1024x1024'. No se envió nada.",
                )
            )
        return size
    match = _SIZE_RE.match(size)
    if not match:
        raise _Rechazo(
            _err(
                f"size inválido: '{raw}'.",
                code="invalid_size",
                hint="Usá 'auto' o 'ANCHOxALTO' (ej: '1024x1024', '2560x1440').",
            )
        )
    width, height = int(match.group(1)), int(match.group(2))
    problems: list[str] = []
    if width % 32 or height % 32:
        problems.append("ambos lados tienen que ser múltiplos de 32")
    if min(width, height) < 256:
        problems.append("cada lado tiene que medir al menos 256 px")
    if width * height > 2048 * 2048:
        problems.append("el total no puede superar 2048x2048 píxeles")
    if max(width, height) > 6 * min(width, height):
        problems.append("la proporción máxima es 6:1")
    if problems:
        raise _Rechazo(
            _err(
                f"size '{size}' no es válido: {'; '.join(problems)}.",
                code="invalid_size",
                hint=(
                    "Presets seguros: 1024x1024, 2048x2048, 2560x1440, 1440x2560, "
                    "2496x1664, 1664x2496. No se envió nada."
                ),
            )
        )
    return size


def _as_int(value: Any, field: str) -> int:
    if isinstance(value, bool):
        raise _Rechazo(
            _err(
                f"'{field}' tiene que ser un entero.",
                code=f"invalid_{field}",
                hint="No se envió nada.",
            )
        )
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = float("nan")
    if number != number or number != int(number):
        raise _Rechazo(
            _err(
                f"'{field}' tiene que ser un entero, llegó {value!r}.",
                code=f"invalid_{field}",
                hint="No se envió nada.",
            )
        )
    return int(number)


def _form_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _sniff_image_mime(content: bytes) -> str | None:
    if content.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if content.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if len(content) >= 12 and content[:4] == b"RIFF" and content[8:12] == b"WEBP":
        return "image/webp"
    return None


def _image_suffix(content: bytes, content_type: str) -> str:
    mime = _sniff_image_mime(content) or content_type.split(";", 1)[0].strip().lower()
    return {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}.get(mime, ".png")


def _preview(text: str) -> str:
    if len(text) <= _FINAL_PROMPT_PREVIEW_CHARS:
        return text
    return text[:_FINAL_PROMPT_PREVIEW_CHARS] + f"… [{len(text)} caracteres en total]"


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


def _http_error(exc: httpx.HTTPStatusError, operation: str) -> dict[str, Any]:
    status = exc.response.status_code
    body = _parse_error_body(exc.response)
    code, hint = _HTTP_ERROR_MAP.get(
        status,
        ("http_error", "Mirá el 'detail' y decidí si reintentar o reportarle al usuario."),
    )
    reason = body.get("reject_reason") if isinstance(body, dict) else None
    if reason in _REJECT_HINTS:
        code, hint = reason, _REJECT_HINTS[reason]
    return _err(
        f"Ideogram respondió HTTP {status} en operation='{operation}'.",
        code=code,
        hint=hint,
        detail={"status": status, "body": body},
    )


# Mapa status → (code, hint). El hint le dice al LLM qué hacer sin adivinar, y
# qué NO pasó (si se cobró o no), para que no le mienta al usuario.
_HTTP_ERROR_MAP: dict[int, tuple[str, str]] = {
    400: (
        "bad_request",
        "Ideogram rechazó los parámetros (mirá 'detail'). No se cobró. Lo más seguro es "
        "reintentar con solo 'prompt'; no repitas los mismos params.",
    ),
    401: (
        "auth_failed",
        "La API key de Ideogram es inválida o fue revocada. Pedile una nueva al usuario y "
        "guardala con operation=configure. No reintentes.",
    ),
    402: (
        "payment_required",
        "La cuenta de Ideogram no tiene saldo o cuota para esto. No se generó nada. El "
        "usuario tiene que recargar en su cuenta de Ideogram (sección API).",
    ),
    403: (
        "auth_failed",
        "La key no tiene permisos para esta operación. No reintentes.",
    ),
    422: (
        "safety_rejected",
        "El prompt no pasó el filtro de seguridad de Ideogram. No se generó nada. "
        "Decíselo al usuario; no reintentes el mismo prompt.",
    ),
    429: (
        "rate_limit",
        "Demasiadas requests a Ideogram. Esperá unos segundos antes de reintentar.",
    ),
    500: ("server_error", "Error interno de Ideogram. Reintentá en 1-2 minutos."),
    503: ("server_error", "Ideogram no está disponible ahora (503). Reintentá en 1-2 minutos."),
}

_REJECT_HINTS: dict[str, str] = {
    "insufficient_funds": (
        "La cuenta de Ideogram se quedó sin saldo. No se generó ni cobró nada. Decile al "
        "usuario que recargue en su cuenta de Ideogram (sección API). No reintentes."
    ),
    "subscription_required": (
        "Esta operación requiere una suscripción de Ideogram que la cuenta no tiene. No reintentes."
    ),
    "daily_limit": "Se alcanzó el límite diario de la cuenta de Ideogram. Reintentá mañana.",
    "priority_credit_required": (
        "Hacen falta créditos prioritarios para esta request. Probá con quality más baja "
        "o avisale al usuario."
    ),
    "inflight_limit": (
        "Hay demasiadas generaciones en curso en la cuenta. Esperá ~30 segundos y "
        "reintentá una sola vez."
    ),
    "feature_limit": "La cuenta alcanzó el límite de esta función. No reintentes.",
}
