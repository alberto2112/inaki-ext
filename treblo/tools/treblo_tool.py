"""TrebloTool — generación de canciones via Treblo (modelo Melodia v3)."""

from __future__ import annotations

import json
from typing import Any

from inaki.tools import IToolConfigStore
from inaki.tools import ITool, ToolResult

_engine: Any = None


def _get_engine(config_store: IToolConfigStore) -> Any:
    global _engine
    if _engine is None:
        from ext.treblo.tools.engine.engine import TrebloEngine

        _engine = TrebloEngine(config_store)
    return _engine


class TrebloTool(ITool):
    name = "treblo"
    config_namespace = "treblo"
    description = (
        "Generate full songs (with vocals and lyrics) or instrumental music via Treblo, "
        "using the Melodia v3 model. Also extends an existing song. "
        "Requires a Treblo API key — the first time, ask the user for it by chat "
        "(free signup at https://treblo.com/developers gives 1500 credits = 15 songs, "
        "no card required) and store it with operation=configure. It is stored encrypted. "
        "One song costs 100 credits. "
        "BEST PRACTICE: send ONLY 'prompt' and let the model infer tags, lyrics and "
        "strength settings — per Treblo's own docs this gives the highest quality. "
        "Pass 'lyrics' only when the user supplied a specific lyric. "
        "Operations: configure, show_config, credits_balance, create_song, check_status, "
        "download_song, extend_song. "
        "create_song is ASYNCHRONOUS: it returns a task_id immediately. Use check_status "
        "(a cheap GET) to know whether it is ready, and download_song when the user asks "
        "for the file — it saves the audio to $workspace/treblo/. "
        "NEVER chain create_song + download_song in the same turn: download_song polls "
        "and would leave the agent unable to answer messages. "
        "ONLY send the parameters you are deliberately using. Omit everything else "
        "entirely — do NOT fill unused fields with 0, null or their documented default. "
        "Several parameters exist only on one model version (bpm and seed are v2-only; "
        "style_scale, negative_tags and length_range are v3-only) or only on extend_song "
        "(audio_url, context_seconds, crop_duration); passing one where it does not apply "
        "is rejected before any API call is made. "
        "IMPORTANT: Treblo deletes songs from its CDN 168 hours (one week) after "
        "generation — download anything the user wants to keep."
    )
    # Disparadores SOLO para el embedding del semantic routing (no se muestran al
    # LLM). `description` va en inglés para comprensión del modelo; acá van los
    # tres idiomas porque multilingual-e5-small matchea mejor query↔texto dentro
    # del mismo idioma que cruzando idiomas.
    routing_keywords = (
        # español
        "cancion, canciones, generar una cancion, componeme una cancion, hacer una cancion, "
        "escribir una cancion, componer musica, generar musica, hacer musica, musica "
        "instrumental, ponele letra, cantada, canto, tema musical, banda sonora, jingle, "
        "alargar la cancion, extender la cancion, "
        # inglés
        "song, make me a song, write me a song, generate a song, compose music, generate "
        "music, make music, instrumental music, lyrics, sung vocals, soundtrack, backing "
        "track, jingle, ai music, extend the song, "
        # francés
        "chanson, fais-moi une chanson, ecrire une chanson, generer une chanson, composer "
        "de la musique, generer de la musique, faire de la musique, musique instrumentale, "
        "paroles, chantee, morceau, bande sonore, prolonger la chanson, "
        # marca / modelo
        "treblo, melodia"
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "operation": {
                "type": "string",
                "description": (
                    "Operation to perform. Use 'configure' the first time to store the "
                    "API key, and 'show_config' to verify it (key is masked)."
                ),
                "enum": [
                    "configure",
                    "show_config",
                    "credits_balance",
                    "create_song",
                    "check_status",
                    "download_song",
                    "extend_song",
                ],
            },
            # --- configure ---
            "api_key": {
                "type": "string",
                "description": (
                    "Treblo API key. Required for 'configure'. Stored encrypted under "
                    "tool_config.treblo. Never echo it back to the user."
                ),
            },
            "base_url": {
                "type": "string",
                "description": "API base URL. Optional; defaults to https://api.treblo.com/v1.",
            },
            "default_model_version": {
                "type": "string",
                "description": (
                    "Default model version for 'configure': 'v3' (recommended) or 'v2' "
                    "(deprecated, fixed 1m35s songs)."
                ),
                "enum": ["v3", "v2"],
            },
            "default_output_format": {
                "type": "string",
                "description": (
                    "Default audio format for 'configure'. Defaults to 'mp3' (best choice "
                    "for sending over Telegram)."
                ),
                "enum": ["mp3", "flac", "wav", "ogg", "m4a"],
            },
            # --- create_song / extend_song ---
            "model_version": {
                "type": "string",
                "description": (
                    "Model version for this call: 'v3' (default, variable length 2-4 min, "
                    "best quality) or 'v2' (deprecated, fixed 1m35s). Omit unless the user "
                    "explicitly asks for v2."
                ),
                "enum": ["v3", "v2"],
            },
            "prompt": {
                "type": "string",
                "description": (
                    "Free-text description of the song: style, mood, era, instruments. "
                    "THIS IS THE MAIN PARAMETER — sending only this gives the best results. "
                    "Example: 'a chill lofi beat for studying', 'an upbeat rock song with "
                    "heavy guitar riffs'."
                ),
            },
            "tags": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Style tags (genres, moods, instruments). OMIT THIS unless the user "
                    "demanded a specific style — the model infers better tags from the "
                    "prompt alone. If you do pass it, give at least 3; an empty array is "
                    "rejected and is the single most common cause of bad output."
                ),
            },
            "lyrics": {
                "type": "string",
                "description": (
                    "Lyrics for the song. Omit to let the model write them from the prompt. "
                    "Pass only when the user gave you a specific lyric."
                ),
            },
            "instrumental": {
                "type": "boolean",
                "description": (
                    "True for an instrumental track with no vocals. When true, do not pass "
                    "lyrics (they are ignored)."
                ),
            },
            "negative_tags": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "v3 only. Style tags the model should AVOID. Useful to steer away from "
                    "a genre or instrument the user dislikes."
                ),
            },
            "length_range": {
                "type": "array",
                "items": {"type": "integer"},
                "description": (
                    "v3 only. Target length hint as [min_seconds, max_seconds]. Both must be "
                    "multiples of 30; min in 0-270, max in 30-300. Omit to let the model "
                    "decide (typically 2-4 minutes)."
                ),
            },
            "prompt_strength": {
                "type": "number",
                "description": (
                    "How strongly to adhere to the prompt. v3 range 1.0-4.0, default 1.0. "
                    "LEAVE UNSET — defaults are tuned. In v3, exactly one of prompt_strength "
                    "and style_scale may exceed 1.0, so raising this forces style_scale=1.0."
                ),
            },
            "style_scale": {
                "type": "number",
                "description": (
                    "v3 only. How strongly to adhere to the implied style. Range 1.0-12.0, "
                    "default 4.5. LEAVE UNSET unless actively iterating."
                ),
            },
            "output_format": {
                "type": "string",
                "description": (
                    "Audio format. Defaults to mp3 (chosen so the file plays everywhere, "
                    "including Telegram). The Treblo API default would be ogg."
                ),
                "enum": ["mp3", "flac", "wav", "ogg", "m4a"],
            },
            "output_bit_rate": {
                "type": "integer",
                "description": (
                    "Bit rate in kbps for mp3/m4a only: 128, 192, 256 or 320. Omit for a "
                    "sensible default."
                ),
                "enum": [128, 192, 256, 320],
            },
            "align_lyrics": {
                "type": "boolean",
                "description": (
                    "Run lyrics alignment after generation to produce word-level timings. "
                    "Only works on non-instrumental songs that have lyrics."
                ),
            },
            # --- v2-only ---
            "bpm": {
                "type": "integer",
                "description": "v2 only. Beats per minute. Omit to let the model choose.",
            },
            "seed": {
                "type": "integer",
                "description": (
                    "v2 only. Random seed — same tags + lyrics + seed reproduce the same "
                    "song. Not supported on v3."
                ),
            },
            # --- extend_song ---
            "audio_url": {
                "type": "string",
                "description": (
                    "Required for 'extend_song'. Publicly reachable URL of the song to "
                    "extend. For a Treblo generation, use the CDN URL returned by "
                    "check_status/download_song (field 'audio_url'), NOT a re-uploaded copy "
                    "— Treblo reuses its latent representation and avoids quality loss."
                ),
            },
            "context_seconds": {
                "type": "number",
                "description": (
                    "For 'extend_song'. How many seconds of the parent song feed the model "
                    "as context (>0, max 284). Larger means more continuity but less new "
                    "audio per call. 30 is a good default."
                ),
            },
            "crop_duration": {
                "type": "number",
                "description": (
                    "For 'extend_song'. Seconds trimmed off the end of the parent song "
                    "before the extension starts. Useful to cut an unwanted outro."
                ),
            },
            # --- check_status / download_song ---
            "task_id": {
                "type": "string",
                "description": (
                    "Task ID returned by create_song or extend_song. Required for "
                    "check_status and download_song. Never invent one — Treblo has no "
                    "listing endpoint, so recover it from the conversation history."
                ),
            },
            "max_wait_seconds": {
                "type": "number",
                "description": (
                    "For 'download_song': maximum polling time in seconds. Default 15. If "
                    "the song is not ready yet it returns an error and the user can retry "
                    "later. Do not raise this — it blocks the agent."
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
