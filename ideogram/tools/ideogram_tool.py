"""IdeogramTool — generación y edición de imágenes con Ideogram 4.5."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from inaki.tools import IToolConfigStore
from inaki.tools import ITool, ToolResult

_engine: Any = None


def _get_engine(config_store: IToolConfigStore) -> Any:
    global _engine
    if _engine is None:
        from ext.ideogram.tools.engine.engine import IdeogramEngine

        _engine = IdeogramEngine(config_store)
    return _engine


class IdeogramTool(ITool):
    name = "ideogram"
    config_namespace = "ideogram"
    description = (
        "Generate images from a text description, or edit existing images, with the "
        "Ideogram 4.5 model. Excellent at rendering legible text inside images (posters, "
        "logos, cards, memes, signs), photorealism and illustration. "
        "Requires an Ideogram API key — the first time, ask the user for it by chat and "
        "store it with operation=configure (stored encrypted, verified for free). "
        "Operations: configure, show_config, generate, edit, quote. "
        "'generate' creates new images from 'prompt'. 'edit' modifies the image(s) in "
        "'source_images' (local workspace paths; the FIRST one is edited, the rest are "
        "references) following the instruction in 'prompt' — if the user sent a photo "
        "over Telegram, fetch it first with download_from_telegram. 'quote' returns the "
        "price in USD of the same request without generating or charging anything. "
        "generate/edit are synchronous: they wait for the images (usually 10-60 s), save "
        "them to $workspace/ideogram/ and return local paths. Ideogram's URLs expire, so "
        "always use the returned paths and then show them to the user with "
        "send_to_telegram. "
        "EVERY generate/edit call costs real money: do not regenerate in a loop, and "
        "ask before generating several images. "
        "ONLY send the parameters you deliberately use; omit everything else — do NOT "
        "fill unused fields with defaults, 0 or null."
    )
    # Disparadores SOLO para el embedding del semantic routing (no se muestran al
    # LLM). Español, inglés y francés porque multilingual-e5-small matchea mejor
    # dentro del mismo idioma que cruzando idiomas.
    routing_keywords = (
        # español
        "imagen, imagenes, generar una imagen, haceme una imagen, crear una imagen, "
        "dibujame, dibujo, ilustracion, foto generada, generar foto, pintame, cartel, "
        "poster, logo, logotipo, sticker, meme, tarjeta, invitacion, portada, fondo de "
        "pantalla, editar la foto, modificar la imagen, retocar la foto, cambiar el fondo, "
        "quitar el fondo, fondo transparente, cuanto cuesta la imagen, "
        # inglés
        "image, generate an image, make me a picture, create an image, draw me, drawing, "
        "illustration, generated photo, poster, logo, sticker, meme, greeting card, "
        "invitation, cover art, wallpaper, edit the photo, modify the image, retouch, "
        "change the background, transparent background, text to image, "
        # francés
        "image, generer une image, fais-moi une image, creer une image, dessine-moi, "
        "dessin, illustration, affiche, logo, autocollant, carte, fond d'ecran, modifier "
        "la photo, retoucher l'image, changer le fond, fond transparent, "
        # marca / modelo
        "ideogram"
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "operation": {
                "type": "string",
                "description": (
                    "'generate' (new image from text), 'edit' (modify source_images), "
                    "'quote' (free price check of the same request), 'configure' (store "
                    "the API key and defaults), 'show_config' (key is masked)."
                ),
                "enum": ["configure", "show_config", "generate", "edit", "quote"],
            },
            # --- configure ---
            "api_key": {
                "type": "string",
                "description": (
                    "Ideogram API key, for 'configure'. Stored encrypted. Never echo it back."
                ),
            },
            "base_url": {
                "type": "string",
                "description": "For 'configure'. Optional; defaults to https://api.ideogram.ai.",
            },
            "default_quality": {
                "type": "string",
                "description": (
                    "For 'configure'. Quality used by 'generate' when 'quality' is omitted. "
                    "Without it, Ideogram uses 'high'."
                ),
                "enum": ["low", "medium", "high"],
            },
            "default_size": {
                "type": "string",
                "description": (
                    "For 'configure'. Size used by 'generate' when 'size' is omitted. "
                    "Without it the tool uses '1024x1024' (cheaper 1K tier); set 'auto' "
                    "to let Ideogram choose from the prompt (billed at the 2K tier)."
                ),
            },
            # --- generate / edit / quote ---
            "prompt": {
                "type": "string",
                "description": (
                    "THE MAIN PARAMETER. For 'generate': a description of the image "
                    "(subject, setting, style, composition, lighting, mood). Put any text "
                    "that must appear in the image in double quotes, e.g. a poster that "
                    "says \"Feliz cumpleaños Ana\". For 'edit': the change to apply, e.g. "
                    "'replace the background with a snowy forest'. Max 10000 chars. Write "
                    "it in English for best results, but keep in-image text in the user's "
                    "language."
                ),
            },
            "source_images": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Only for 'edit' (or to quote an edit). 1-5 local image paths (JPEG, "
                    "PNG or WEBP, max 25 MB each), relative to the workspace or absolute. "
                    "The first image is the one edited; the others are style/content "
                    "references. Never invent paths."
                ),
            },
            "size": {
                "type": "string",
                "description": (
                    "Output size. Omit for the default, '1024x1024' (square, 1K tier = "
                    "cheaper). 'auto' lets Ideogram choose from the prompt (billed at the "
                    "2K tier). Other presets: '2048x2048' (square 2K), '2560x1440' (landscape 16:9), "
                    "'1440x2560' (portrait 9:16 / phone wallpaper), '2496x1664' "
                    "(landscape 3:2), '1664x2496' (portrait 2:3). For 'edit', 'source' "
                    "keeps the source image's own size."
                ),
            },
            "quality": {
                "type": "string",
                "description": (
                    "Rendering quality; higher is slower and costs more. Omit for the "
                    "default ('high' for generate, 'medium' for edit). 'very_low' is only "
                    "valid for edit."
                ),
                "enum": ["very_low", "low", "medium", "high"],
            },
            "magic_prompt": {
                "type": "string",
                "description": (
                    "'auto'/'on' let Ideogram rewrite and enrich the prompt (good for short "
                    "prompts). 'off' keeps your wording exactly — use it when the user gave "
                    "a precise, detailed prompt. Omit for 'auto'."
                ),
                "enum": ["auto", "on", "off"],
            },
            "background": {
                "type": "string",
                "description": (
                    "'transparent' returns a PNG with alpha channel — use it for logos, "
                    "stickers and icons. Omit otherwise."
                ),
                "enum": ["auto", "transparent", "opaque"],
            },
            "num_images": {
                "type": "integer",
                "description": (
                    "Number of variants, 1-8. Each one is billed. Omit for 1; only raise it "
                    "when the user asked for several options."
                ),
            },
            "seed": {
                "type": "integer",
                "description": (
                    "Only to reproduce a previous image: pass the 'seed' returned by an "
                    "earlier call with the same prompt. Omit otherwise (0 is ignored)."
                ),
            },
        },
        "required": ["operation"],
    }

    def __init__(self, config_store: IToolConfigStore) -> None:
        self._config_store = config_store

    @staticmethod
    def _is_failure(result: Any) -> bool:
        return isinstance(result, dict) and result.get("success") is False

    def can_interrupt(self, kwargs: Mapping[str, Any]) -> bool:
        """Un /stop corta la espera de la imagen, nunca el guardado de la API key."""
        return str(kwargs.get("operation", "")).strip().lower() in {"generate", "edit"}

    async def execute(self, **kwargs: Any) -> ToolResult:
        result = await _get_engine(self._config_store).execute(**kwargs)
        output = json.dumps(result, ensure_ascii=False, default=str)
        if self._is_failure(result):
            return ToolResult(
                tool_name=self.name,
                output=output,
                success=False,
                error=str(result.get("error", "Operation failed")),
            )
        return ToolResult(tool_name=self.name, output=output, success=True)
