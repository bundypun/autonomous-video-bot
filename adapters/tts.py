"""Text-to-speech backend adapter.

HONEST STATUS: no LOCAL TTS is installed; no Cantonese TTS exists here; no cloud
fallback (local-only). Clearly-marked extension point. NEVER fabricates audio.

Open-source local backends (download permitted; see README + docs/LOCAL_BACKENDS.md):
  * CosyVoice2  (Cantonese <|yue|> + Mandarin + English; needs a reference voice
                 clip; output NOT verified)        https://github.com/FunAudioLLM/CosyVoice
                 model FunAudioLLM/CosyVoice2-0.5B (current main also: Fun-CosyVoice3 + dialects)
  * GPT-SoVITS  (fine-tune Cantonese + Mandarin + EN) https://github.com/RVC-Boss/GPT-SoVITS
  * Piper       (fast; Mandarin; NOT Cantonese)     https://github.com/rhasspy/piper
  * espeak-ng   (robotic; has 'yue' Cantonese)      https://github.com/espeak-ng/espeak-ng

CANTONESE GAP: source supports <|yue|>, but high-quality *local* Cantonese
voiceover is NOT verified; needs a Cantonese reference voice; weakest link.
"""
from __future__ import annotations

from pathlib import Path
from typing import Protocol


class TTSBackend(Protocol):
    async def synthesize(self, text: str, *, language: str, voice: str, out_path: Path) -> Path: ...


class BlockedTTSBackend:
    name = "blocked-no-local-tts"

    async def synthesize(self, text, *, language, voice, out_path):
        raise NotImplementedError(
            f"No LOCAL TTS is installed (language={language!r}); cloud disabled. "
            "Install open-source CosyVoice2 / GPT-SoVITS (Cantonese-capable) / "
            "Piper / espeak-ng and implement TTSBackend.synthesize. "
            "Cantonese local voiceover quality is a known gap. "
            "No audio was created; nothing was faked."
        )
