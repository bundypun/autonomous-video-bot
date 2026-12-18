"""Language + character-face rules.

User requirement (verbatim intent):
  * 3 versions: Chinese Mandarin, English, Cantonese.
  * English version            -> Western-face character.
  * Chinese Mandarin version   -> Chinese-face character.
  * Cantonese version          -> Chinese-face character.

These create *synthetic* characters. We never clone a real, identifiable
person's face or voice from the uploaded photo without explicit consent.
"""
from __future__ import annotations

from typing import Dict

# key -> metadata
VERSIONS: Dict[str, Dict[str, str]] = {
    "mandarin": {
        "key": "mandarin",
        "language": "Mandarin Chinese",
        "native_name": "中文（普通话）",
        "script": "Simplified Chinese",
        "locale": "zh-CN",
        "spoken": "Mandarin (Putonghua)",
        "face": "Chinese-face synthetic character",
        "subtitle_lang": "zh-Hans",
    },
    "english": {
        "key": "english",
        "language": "English",
        "native_name": "English",
        "script": "English",
        "locale": "en",
        "spoken": "English",
        "face": "Western-face synthetic character",
        "subtitle_lang": "en",
    },
    "cantonese": {
        "key": "cantonese",
        "language": "Cantonese",
        "native_name": "粵語 / 廣東話",
        "script": "Traditional Chinese with Cantonese colloquialisms (written Cantonese)",
        "locale": "zh-HK",
        "spoken": "Cantonese (Yue)",
        "face": "Chinese-face synthetic character",
        "subtitle_lang": "zh-Hant",
    },
}

VERSION_KEYS = list(VERSIONS.keys())

# Face assignment derived from spoken language.
FACE_BY_LANGUAGE = {
    "english": "Western-face synthetic character",
    "mandarin": "Chinese-face synthetic character",
    "cantonese": "Chinese-face synthetic character",
}


# Natural-language appearance hints used inside visual prompts (future plans).
# They keep face-by-language casting while pushing the renderer toward real
# human faces instead of stylised "synthetic" wording.
FACE_LOOK_HINT = {
    "english": "natural Western/European features",
    "mandarin": "natural Chinese/East Asian features",
    "cantonese": "natural Chinese/East Asian features",
}


def face_for(version_key: str) -> str:
    return FACE_BY_LANGUAGE.get(version_key, "synthetic character")


def face_look_hint(lang_key: str) -> str:
    key = str(lang_key or "").strip().lower()
    if key in FACE_LOOK_HINT:
        return FACE_LOOK_HINT[key]
    # plan language keys ("zh", "en", "yue") -> version keys
    alias = {"zh": "mandarin", "en": "english", "yue": "cantonese"}.get(key)
    return FACE_LOOK_HINT.get(alias or "", "natural human facial features")
