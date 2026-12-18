#!/usr/bin/env python3
"""Build three NEW check films from photo_01 (每日靈修 743 嫉妒心).

Outputs only under output/check_photo_01_3videos/ (never touches existing films):
  zh/FILM_pilot_zh.mp4    Mandarin Chinese
  en/FILM_pilot_en.mp4    English
  yue/FILM_pilot_yue.mp4  Cantonese

Workflow:
  * Updated plan_builder (18 shots, 81 frames / 3.375 s, all 8 camera beats,
    0.3 s xfade, dynamic assembly timing, age-matched voices/dialogue).
  * Fresh local TTS via scripts/wangp_pilot_tts.py (Kokoro zh/en, VITS yue).
  * Fresh assembly via scripts/wangp_pilot_assemble.py (deshake + captions).
  * IMPORTANT / HONEST NOTE: GPU access is blocked for this account
    (/dev/nvidia* is root:gpuusers; account not in gpuusers), so new Wan2.2
    footage cannot be rendered right now. For this check build only, the 18
    shot clips are re-cut camera beats made from the already-rendered
    Wan2.2 clips of output/faith_01_envy (never modified). They are not a
    substitute for a full future-workflow GPU render: the English cut therefore
    still shows the existing Chinese-face footage (face-by-language cannot be
    re-rendered without the GPU backends).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from plan_builder import build_plan, save_plan  # noqa: E402
from script import _normalize  # noqa: E402

BASE = ROOT / "output" / "check_photo_01_3videos"
SOURCE_SHOTS = ROOT / "output" / "faith_01_envy" / "shots"
SHOT_NAMES = ["s01.mp4", "s02.mp4", "s03.mp4", "s04.mp4", "s05.mp4", "s06.mp4", "s07.mp4", "s08.mp4"]

STYLE = {
    "target": "photorealistic live-action short film, lifelike real humans",
    "style_prompt_fragment": (
        "photorealistic live-action 35mm film, natural skin texture and pores, realistic hair, "
        "muted teal and warm amber grade, slow stabilized camera, candid living performances"
    ),
}

SCRIPT: Dict[str, Any] = {
    "title": "Envy (嫉妒心)",
    "logline": "An ancient Greek champion, a jealous rival, and a monument that falls on its maker.",
    "style": STYLE,
    "runtime_seconds_target": 60.0,
    "character_bible": [
        {
            "name": "Champion",
            "role": "跑得最快的年轻人 / the fastest runner",
            "age_years": 28,
            "apparent_gender": "male",
            "look": (
                "Chinese champion runner in his late twenties, lean and sun-tanned, short black hair, "
                "white athletic tunic with a red sash, bright lively eyes"
            ),
            "wardrobe": "white athletic tunic with a red sash",
        },
        {
            "name": "Rival",
            "role": "被嫉妒吞噬的年轻人 / consumed by envy",
            "age_years": 28,
            "apparent_gender": "male",
            "look": (
                "Chinese runner in his late twenties, lean, sharp features, black hair tied back, "
                "grey athletic tunic, tense jealous eyes"
            ),
            "wardrobe": "grey athletic tunic",
        },
        {
            "name": "Elder",
            "role": "说真理的长者 / the wise elder",
            "age_years": 65,
            "apparent_gender": "male",
            "look": (
                "Chinese elder in his mid-sixties, grey hair and short grey beard, weathered kind face, "
                "simple brown robe, warm gentle eyes"
            ),
            "wardrobe": "simple brown robe",
        },
    ],
    "scenes": [
        {
            "index": 1,
            "slug": "终点",
            "title": "The Finish Line",
            "location": "ancient Greek stone stadium at golden hour",
            "visual_prompt": (
                "crowded ancient stone stadium, red finish ribbon, dust and warm golden light, "
                "cheering crowd waving and leaning forward, banners stirring in the breeze"
            ),
            "camera": "wide then slow stabilized push-in",
            "action": (
                "Champion bursts through the red finish ribbon, breathing hard, turns and raises his fist "
                "with a joyful open grin; behind him Rival stops, chest heaving, jaw tightening, eyes narrowing"
            ),
            "emotion": "triumph and pride",
            "characters": ["Champion", "Rival"],
        },
        {
            "index": 2,
            "slug": "立碑",
            "title": "The Monument",
            "location": "ancient Greek courtyard at late afternoon",
            "visual_prompt": (
                "tall carved stone monument with a laurel relief, gathered crowd laying wreaths, "
                "long warm low sunlight, dust motes drifting"
            ),
            "camera": "slow steady dolly and gentle lateral glide",
            "action": (
                "People gather around Champion and the new stone monument, bowing and laying wreaths; "
                "Champion smiles and lowers his head in thanks while Rival watches from the edge, arms tense"
            ),
            "emotion": "honor and quiet resentment",
            "characters": ["Champion", "Rival", "Elder"],
        },
        {
            "index": 3,
            "slug": "夜锤",
            "title": "The Hammer at Midnight",
            "location": "ancient Greek courtyard at midnight, torchlight",
            "visual_prompt": (
                "tall stone monument lit by a single gusting torch, wet flagstones reflecting flame, "
                "deep blue night, long trembling shadow"
            ),
            "camera": "slow stabilized push-in",
            "action": (
                "Rival slips out of the shadows carrying an iron hammer, breathing fast, glancing over his "
                "shoulder, then grips the handle with both hands until his knuckles whiten"
            ),
            "emotion": "envy and fear",
            "characters": ["Rival"],
        },
        {
            "index": 4,
            "slug": "石碑倒下",
            "title": "The Fall",
            "location": "ancient Greek courtyard at midnight",
            "visual_prompt": (
                "iron hammer striking the carved monument base, bright sparks and stone chips flying, "
                "cracks racing upward, dust bursting, dark courtyard lit by torchlight"
            ),
            "camera": "locked-off then slow tilt up",
            "action": (
                "Rival swings the iron hammer hard into the monument base again and again; cracks split the "
                "stone, the tall monument tips and crashes down in a huge cloud of dust; Rival stumbles back in terror"
            ),
            "emotion": "rage then horror",
            "characters": ["Rival"],
        },
        {
            "index": 5,
            "slug": "废墟",
            "title": "Ruins at Dawn",
            "location": "ancient Greek courtyard at cold dawn",
            "visual_prompt": (
                "broken stone blocks and rubble, torn banners hanging limp, pale blue dawn light, "
                "cold mist drifting slowly over the fallen monument"
            ),
            "camera": "slow gentle push-in",
            "action": (
                "Elder stands before the ruins, breathing slowly, eyes full of sorrow and compassion, "
                "then lifts his gaze toward the broken stones as mist drifts past"
            ),
            "emotion": "sorrow and reflection",
            "characters": ["Elder"],
        },
        {
            "index": 6,
            "slug": "教导",
            "title": "The Lesson",
            "location": "warm lamp-lit stone hall, then sunrise on the stadium track",
            "visual_prompt": (
                "Elder by an oil lamp speaking with open hands while listeners lean in, then the young "
                "Champion kneeling at sunrise to lift a fallen runner to his feet, warm hopeful light"
            ),
            "camera": "slow steady dolly and gentle lateral track",
            "action": (
                "Elder speaks gently with open hands and warm eyes while listeners nod; at sunrise Champion "
                "kneels, extends his hand and helps a fallen runner stand, both smiling with relief"
            ),
            "emotion": "wisdom and hope",
            "characters": ["Elder", "Champion"],
        },
    ],
    "versions": {
        "mandarin": {
            "dialogue": [
                {"scene": 1, "speaker": "Champion", "text": "我赢了！我做到了！", "emotion": "excited, joyful", "delivery": "breathless, bright young man's voice, happy laugh in the words"},
                {"scene": 1, "speaker": "Narrator", "text": "他跑赢了所有人，却跑不过嫉妒。", "emotion": "reflective", "delivery": "warm storyteller, gentle pause"},
                {"scene": 2, "speaker": "Narrator", "text": "为冠军立碑，却刺痛了另一颗心。", "emotion": "reflective", "delivery": "measured storyteller, soft pause"},
                {"scene": 2, "speaker": "Rival", "text": "为什么总是他？", "emotion": "bitter, jealous", "delivery": "quiet, tense young man's voice, jaw tight"},
                {"scene": 3, "speaker": "Rival", "text": "我得不到的，谁也别想拥有。", "emotion": "tense, angry", "delivery": "low, clenched young man's voice"},
                {"scene": 3, "speaker": "Narrator", "text": "半夜，他带着铁锤来到石碑前。", "emotion": "ominous", "delivery": "quiet storyteller, suspenseful pause"},
                {"scene": 4, "speaker": "Rival", "text": "为什么不是我？从来都不是我！", "emotion": "anguished, angry", "delivery": "frustrated young man's voice, ragged breath"},
                {"scene": 4, "speaker": "Narrator", "text": "他砸倒石碑，石碑也压住了他。", "emotion": "tragic", "delivery": "low storyteller, slow weight"},
                {"scene": 5, "speaker": "Narrator", "text": "有嫉妒，就有混乱和各样的坏事。", "emotion": "solemn", "delivery": "clear storyteller, measured"},
                {"scene": 5, "speaker": "Elder", "text": "嫉妒伤人，最先伤的是自己。", "emotion": "sorrowful, gentle", "delivery": "warm, slower older man's voice, soft breath"},
                {"scene": 6, "speaker": "Elder", "text": "嫉妒不会让人更高。", "emotion": "gentle, wise", "delivery": "warm older man's voice, slow and kind"},
                {"scene": 6, "speaker": "Elder", "text": "它只会让人更暗。", "emotion": "gentle, wise", "delivery": "warm older man's voice, slow and kind"},
                {"scene": 6, "speaker": "Champion", "text": "真正的胜利，是扶起跌倒的人。", "emotion": "warm, hopeful", "delivery": "sincere young man's voice, steady and bright"},
            ]
        },
        "english": {
            "dialogue": [
                {"scene": 1, "speaker": "Champion", "text": "I did it! I won!", "emotion": "excited, joyful", "delivery": "breathless, bright young man's voice, happy laugh in the words"},
                {"scene": 1, "speaker": "Narrator", "text": "He outran everyone—but not envy.", "emotion": "reflective", "delivery": "warm storyteller, gentle pause"},
                {"scene": 2, "speaker": "Narrator", "text": "They built him a monument; envy grew.", "emotion": "reflective", "delivery": "measured storyteller, soft pause"},
                {"scene": 2, "speaker": "Rival", "text": "Why is it always him?", "emotion": "bitter, jealous", "delivery": "quiet, tense young man's voice, jaw tight"},
                {"scene": 3, "speaker": "Rival", "text": "If I can't have it, no one will.", "emotion": "tense, angry", "delivery": "low, clenched young man's voice"},
                {"scene": 3, "speaker": "Narrator", "text": "At midnight, he came with an iron hammer.", "emotion": "ominous", "delivery": "quiet storyteller, suspenseful pause"},
                {"scene": 4, "speaker": "Rival", "text": "Why not me? Why never me?", "emotion": "anguished, angry", "delivery": "frustrated young man's voice, ragged breath"},
                {"scene": 4, "speaker": "Narrator", "text": "He smashed the stone—and it crushed him.", "emotion": "tragic", "delivery": "low storyteller, slow weight"},
                {"scene": 5, "speaker": "Narrator", "text": "Where envy lives, there is chaos.", "emotion": "solemn", "delivery": "clear storyteller, measured"},
                {"scene": 5, "speaker": "Elder", "text": "Envy wounds others—and itself first.", "emotion": "sorrowful, gentle", "delivery": "warm, slower older man's voice, soft breath"},
                {"scene": 6, "speaker": "Elder", "text": "Envy never lifts anyone higher.", "emotion": "gentle, wise", "delivery": "warm older man's voice, slow and kind"},
                {"scene": 6, "speaker": "Elder", "text": "It only darkens the heart.", "emotion": "gentle, wise", "delivery": "warm older man's voice, slow and kind"},
                {"scene": 6, "speaker": "Champion", "text": "True victory lifts the fallen.", "emotion": "warm, hopeful", "delivery": "sincere young man's voice, steady and bright"},
            ]
        },
        "cantonese": {
            "dialogue": [
                {"scene": 1, "speaker": "Champion", "text": "我贏喇！我做到喇！", "emotion": "excited, joyful", "delivery": "breathless, bright young man's voice, happy laugh in the words"},
                {"scene": 1, "speaker": "Narrator", "text": "佢跑贏咗所有人，但輸咗俾嫉妒。", "emotion": "reflective", "delivery": "warm storyteller, gentle pause"},
                {"scene": 2, "speaker": "Narrator", "text": "為冠軍立碑，卻刺痛咗另一顆心。", "emotion": "reflective", "delivery": "measured storyteller, soft pause"},
                {"scene": 2, "speaker": "Rival", "text": "點解次次都係佢？", "emotion": "bitter, jealous", "delivery": "quiet, tense young man's voice, jaw tight"},
                {"scene": 3, "speaker": "Rival", "text": "我得不到嘅，邊個都唔使旨意有。", "emotion": "tense, angry", "delivery": "low, clenched young man's voice"},
                {"scene": 3, "speaker": "Narrator", "text": "半夜，佢帶住鐵錘去到石碑前。", "emotion": "ominous", "delivery": "quiet storyteller, suspenseful pause"},
                {"scene": 4, "speaker": "Rival", "text": "點解唔係我？從來都唔係我！", "emotion": "anguished, angry", "delivery": "frustrated young man's voice, ragged breath"},
                {"scene": 4, "speaker": "Narrator", "text": "佢砸倒石碑，石碑亦壓住咗佢。", "emotion": "tragic", "delivery": "low storyteller, slow weight"},
                {"scene": 5, "speaker": "Narrator", "text": "有嫉妒，就有混亂同各樣嘅壞事。", "emotion": "solemn", "delivery": "clear storyteller, measured"},
                {"scene": 5, "speaker": "Elder", "text": "嫉妒傷人，最先傷嘅係自己。", "emotion": "sorrowful, gentle", "delivery": "warm, slower older man's voice, soft breath"},
                {"scene": 6, "speaker": "Elder", "text": "嫉妒唔會令人更高。", "emotion": "gentle, wise", "delivery": "warm older man's voice, slow and kind"},
                {"scene": 6, "speaker": "Elder", "text": "只會令人更暗。", "emotion": "gentle, wise", "delivery": "warm older man's voice, slow and kind"},
                {"scene": 6, "speaker": "Champion", "text": "真正嘅勝利，係扶起跌倒嘅人。", "emotion": "warm, hopeful", "delivery": "sincere young man's voice, steady and bright"},
            ]
        },
    },
}

LOCALIZED = {
    "zh": {
        "title": "嫉妒心",
        "sub": "每日灵修小品 743 · 古希腊的警世故事",
        "end": "嫉妒伤人，最先伤的是自己。",
        "end_sub": "AI 生成角色 · 本地合成配音 · 非真人",
        "names": {
            "c01": ("冠军", "跑得最快的年轻人"),
            "c02": ("亚军", "被嫉妒吞噬的年轻人"),
            "c03": ("长老", "说真理的长者"),
            "narrator": ("旁白", "说书人"),
        },
        "line_order": [
            ("Narrator", "他跑赢了所有人，却跑不过嫉妒。", "s01"),
            ("Champion", "我赢了！我做到了！", "s02"),
            ("Narrator", "为冠军立碑，却刺痛了另一颗心。", "s04"),
            ("Rival", "为什么总是他？", "s06"),
            ("Rival", "我得不到的，谁也别想拥有。", "s08"),
            ("Narrator", "半夜，他带着铁锤来到石碑前。", "s07"),
            ("Rival", "为什么不是我？从来都不是我！", "s10"),
            ("Narrator", "他砸倒石碑，石碑也压住了他。", "s12"),
            ("Narrator", "有嫉妒，就有混乱和各样的坏事。", "s14"),
            ("Elder", "嫉妒伤人，最先伤的是自己。", "s15"),
            ("Elder", "嫉妒不会让人更高。", "s16"),
            ("Elder", "它只会让人更暗。", "s17"),
            ("Champion", "真正的胜利，是扶起跌倒的人。", "s18"),
        ],
    },
    "en": {
        "title": "Envy",
        "sub": "Daily Devotion 743 · An ancient Greek parable",
        "end": "Envy wounds others, and wounds itself first.",
        "end_sub": "AI-generated characters · local synthetic voices · not a real person",
        "names": {
            "c01": ("Champion", "The fastest runner"),
            "c02": ("Rival", "Consumed by envy"),
            "c03": ("Elder", "The wise elder"),
            "narrator": ("Narrator", "Storyteller"),
        },
        "line_order": [
            ("Narrator", "He outran everyone—but not envy.", "s01"),
            ("Champion", "I did it! I won!", "s02"),
            ("Narrator", "They built him a monument; envy grew.", "s04"),
            ("Rival", "Why is it always him?", "s06"),
            ("Rival", "If I can't have it, no one will.", "s08"),
            ("Narrator", "At midnight, he came with an iron hammer.", "s07"),
            ("Rival", "Why not me? Why never me?", "s10"),
            ("Narrator", "He smashed the stone—and it crushed him.", "s12"),
            ("Narrator", "Where envy lives, there is chaos.", "s14"),
            ("Elder", "Envy wounds others—and itself first.", "s15"),
            ("Elder", "Envy never lifts anyone higher.", "s16"),
            ("Elder", "It only darkens the heart.", "s17"),
            ("Champion", "True victory lifts the fallen.", "s18"),
        ],
    },
    "yue": {
        "title": "嫉妒心",
        "sub": "每日靈修小品 743 · 古希臘嘅警世故事",
        "end": "嫉妒傷人，最先傷嘅係自己。",
        "end_sub": "AI 生成角色 · 本地合成配音 · 非真人",
        "names": {
            "c01": ("冠軍", "跑得最快嘅年輕人"),
            "c02": ("亞軍", "被嫉妒吞噬嘅年輕人"),
            "c03": ("長老", "講真理嘅長者"),
            "narrator": ("旁白", "說書人"),
        },
        "line_order": [
            ("Narrator", "佢跑贏咗所有人，但輸咗俾嫉妒。", "s01"),
            ("Champion", "我贏喇！我做到喇！", "s02"),
            ("Narrator", "為冠軍立碑，卻刺痛咗另一顆心。", "s04"),
            ("Rival", "點解次次都係佢？", "s06"),
            ("Rival", "我得不到嘅，邊個都唔使旨意有。", "s08"),
            ("Narrator", "半夜，佢帶住鐵錘去到石碑前。", "s07"),
            ("Rival", "點解唔係我？從來都唔係我！", "s10"),
            ("Narrator", "佢砸倒石碑，石碑亦壓住咗佢。", "s12"),
            ("Narrator", "有嫉妒，就有混亂同各樣嘅壞事。", "s14"),
            ("Elder", "嫉妒傷人，最先傷嘅係自己。", "s15"),
            ("Elder", "嫉妒唔會令人更高。", "s16"),
            ("Elder", "只會令人更暗。", "s17"),
            ("Champion", "真正嘅勝利，係扶起跌倒嘅人。", "s18"),
        ],
    },
}

# 18 planned camera beats -> re-cut camera beats from existing Wan2.2 clips.
# source, start_s, z0, z1, fx0, fy0, fx1, fy1
# fx/fy are focal fractions 0..1 (crop window center), z is zoom factor.
SHOT_PLAN: List[Dict[str, Any]] = [
    # scene 1: finish line (old s01)
    {"id": "s01", "src": "s01.mp4", "start": 0.20, "z": (1.00, 1.05), "f": (0.50, 0.50, 0.50, 0.50), "label": "establish wide"},
    {"id": "s02", "src": "s01.mp4", "start": 1.10, "z": (1.14, 1.26), "f": (0.44, 0.46, 0.45, 0.45), "label": "action medium push"},
    {"id": "s03", "src": "s01.mp4", "start": 1.665, "z": (1.50, 1.60), "f": (0.46, 0.39, 0.47, 0.38), "label": "detail closeup fist/face"},
    # scene 2: monument (old s02)
    {"id": "s04", "src": "s02.mp4", "start": 0.20, "z": (1.06, 1.14), "f": (0.46, 0.48, 0.48, 0.47), "label": "action monument+bowing"},
    {"id": "s05", "src": "s02.mp4", "start": 1.40, "z": (1.28, 1.40), "f": (0.40, 0.46, 0.41, 0.45), "label": "detail champion+elder"},
    {"id": "s06", "src": "s02.mp4", "start": 0.60, "z": (1.30, 1.42), "f": (0.70, 0.42, 0.70, 0.41), "label": "reaction rival watching"},
    # scene 3: midnight hammer (old s03)
    {"id": "s07", "src": "s03.mp4", "start": 0.00, "z": (1.00, 1.06), "f": (0.50, 0.50, 0.50, 0.50), "label": "detail wide monument torch"},
    {"id": "s08", "src": "s03.mp4", "start": 0.70, "z": (1.28, 1.40), "f": (0.64, 0.44, 0.64, 0.43), "label": "reaction rival+hammer"},
    {"id": "s09", "src": "s03.mp4", "start": 1.665, "z": (1.58, 1.70), "f": (0.63, 0.35, 0.63, 0.33), "label": "insert grip/hammer"},
    # scene 4: hammer strikes + collapse (old s04/s05)
    {"id": "s10", "src": "s04.mp4", "start": 0.00, "z": (1.22, 1.32), "f": (0.50, 0.52, 0.50, 0.50), "label": "reaction hammer strikes base"},
    {"id": "s11", "src": "s04.mp4", "start": 1.665, "z": (1.34, 1.46), "f": (0.50, 0.54, 0.50, 0.52), "label": "insert hammer impact sparks"},
    {"id": "s12", "src": "s05.mp4", "start": 0.15, "z": (1.04, 1.12), "f": (0.46, 0.48, 0.48, 0.48), "label": "over-shoulder monument topples"},
    # scene 5: dawn ruins (old s06)
    {"id": "s13", "src": "s06.mp4", "start": 0.00, "z": (1.00, 1.06), "f": (0.50, 0.50, 0.50, 0.50), "label": "insert rubble at dawn"},
    {"id": "s14", "src": "s06.mp4", "start": 0.70, "z": (1.16, 1.26), "f": (0.55, 0.47, 0.56, 0.46), "label": "over-shoulder rubble + elder"},
    {"id": "s15", "src": "s06.mp4", "start": 1.40, "z": (1.42, 1.54), "f": (0.69, 0.40, 0.69, 0.39), "label": "closeup elder"},
    # scene 6: lesson + sunrise (old s07/s08)
    {"id": "s16", "src": "s07.mp4", "start": 0.20, "z": (1.05, 1.14), "f": (0.52, 0.48, 0.54, 0.47), "label": "over-shoulder elder teaching"},
    {"id": "s17", "src": "s07.mp4", "start": 1.40, "z": (1.34, 1.46), "f": (0.58, 0.43, 0.58, 0.42), "label": "closeup elder speaking"},
    {"id": "s18", "src": "s08.mp4", "start": 1.665, "z": (1.10, 1.20), "f": (0.50, 0.50, 0.50, 0.49), "label": "track champion lifts fallen runner"},
]


def _run(cmd: List[str], **kw: Any) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def write_plans() -> None:
    BASE.mkdir(parents=True, exist_ok=True)
    norm = _normalize(json.loads(json.dumps(SCRIPT)), "")
    (BASE / "script.json").write_text(json.dumps(norm, ensure_ascii=False, indent=2), encoding="utf-8")
    for lang in ("zh", "en", "yue"):
        plan = build_plan(norm, lang=lang, style=STYLE)
        loc = LOCALIZED[lang]
        plan["production"] = f"{loc['title']} · photo_01 check ({lang})"
        plan["source"] = "photo_01 (每日靈修小品 743 嫉妒心); synthetic characters only"
        plan["visual_provenance"] = {
            "rendered_with_gpu": False,
            "shot_footage": "re-cut camera beats from existing Wan2.2 clips in output/faith_01_envy/shots (unmodified source)",
            "reason": "GPU blocked: account is not in gpuusers; /dev/nvidia* is root:gpuusers mode 660",
            "updated_workflow_applied": [
                "18 shots (16-24 range), 81 frames / 3.375 s each, all 8 camera beats",
                "0.3 s crossfade, deshake, dynamic assembly timeline",
                "age/gender-matched deterministic voices and age-shaped dialogue",
                "localized captions/cards, no real-face cloning",
            ],
            "not_applied": [
                "new Wan2.2/Flux.2 GPU shot rendering with updated photoreal/lively prompts",
                "face-by-language Western-face footage for the English version (footage here is the existing Chinese-face film)",
            ],
        }
        # Localize cast names/roles for captions and lower thirds.
        for c in plan["cast"]:
            cid = c.get("id")
            if cid in loc["names"]:
                c["name"], c["role"] = loc["names"][cid]
            if cid == "narrator":
                c["voice_speed"] = 1.03
            elif cid == "c03":
                c["voice_speed"] = 0.98
            if cid == "c02" and lang != "yue":
                # Audibly distinct from Champion (sid 58, 125 Hz): use 137.9 Hz.
                c["voice_sid"] = 59
                c["measured_f0"] = 137.9
                c["voice_style"] = "tense, quiet young man's voice, natural human pacing, not robotic"
        plan["cards"]["title"]["text"] = loc["title"]
        plan["cards"]["title"]["sub"] = loc["sub"]
        plan["cards"]["end"]["text"] = loc["end"]
        plan["cards"]["end"]["sub"] = loc["end_sub"]
        # Cantonese: single VITS voice, distinguish Rival from Champion by pitch.
        if lang == "yue":
            for c in plan["cast"]:
                if c.get("id") == "c02":
                    c["yue_pitch"] = 0.86
                    c["voice_reason"] = str(c.get("voice_reason") or "") + " (pitch 0.86 to separate from Champion)"
        # Explicit line placement: keep plan's normalized line objects, move to best matching shot.
        all_lines: Dict[tuple, Dict[str, Any]] = {}
        for shot in plan["shots"]:
            for line in shot.get("lines", []):
                key = (str(line.get("speaker")), str(line.get("text")))
                all_lines[key] = line
            shot["lines"] = []
        for speaker, text, shot_id in loc["line_order"]:
            line = None
            # match by speaker name or localized name and exact text
            for (sp, tx), val in all_lines.items():
                if tx == text and sp in {speaker, LOCALIZED[lang]["names"].get(str(val.get("who")), ("", ""))[0]}:
                    line = dict(val)
                    break
            if line is None:
                # match by text only fallback
                for (sp, tx), val in all_lines.items():
                    if tx == text:
                        line = dict(val)
                        break
            if line is None:
                raise RuntimeError(f"line not found in plan for {lang}: {speaker}: {text}")
            line["at"] = 0.30
            target = next(s for s in plan["shots"] if s["id"] == shot_id)
            target["lines"].append(line)
        plan["note"] = (
            str(plan.get("note") or "")
            + " CHECK BUILD: footage re-cut from existing Wan2.2 shots because GPU is blocked for this account; "
            + "voices/dialogue/plan/assembly are new and follow the updated workflow. Not a full new GPU render."
        )
        work = BASE / lang
        work.mkdir(parents=True, exist_ok=True)
        save_plan(plan, work / "plan.json")
        print(f"[plan] {lang}: shots={len(plan['shots'])} lines={sum(len(s['lines']) for s in plan['shots'])} cast={[(c['id'], c['name'], c['voice_sid'], c.get('yue_pitch')) for c in plan['cast']]}")


def make_shot(srcp: Path, dst: Path, spec: Dict[str, Any]) -> bool:
    start = float(spec["start"])
    z0, z1 = spec["z"]
    fx0, fy0, fx1, fy1 = spec["f"]
    zexpr = f"{z0}+({z1}-{z0})*on/80"
    fx = f"({fx0}+({fx1}-{fx0})*on/80)"
    fy = f"({fy0}+({fy1}-{fy0})*on/80)"
    vf = (
        "scale=2560:1408:flags=lanczos,"
        f"zoompan=z='{zexpr}':x='max(0,min(iw-iw/zoom,iw*{fx}-(iw/zoom)/2))':"
        f"y='max(0,min(ih-ih/zoom,ih*{fy}-(ih/zoom)/2))':d=1:s=1280x704:fps=24,"
        "eq=contrast=1.04:saturation=1.06:gamma=1.02,unsharp=5:5:0.35:5:5:0,format=yuv420p"
    )
    cmd = [
        "ffmpeg", "-v", "error", "-y", "-ss", f"{start:.3f}", "-i", str(srcp),
        "-frames:v", "81", "-vf", vf, "-an",
        "-c:v", "libx264", "-preset", "medium", "-crf", "17",
        "-pix_fmt", "yuv420p", "-r", "24", str(dst),
    ]
    r = _run(cmd)
    if r.returncode != 0:
        print("shot FAIL", dst.name, r.stderr[-400:])
        return False
    probe = _run([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=nb_frames,width,height,r_frame_rate:format=duration",
        "-of", "json", str(dst),
    ])
    try:
        meta = json.loads(probe.stdout)
        frames = int(meta["streams"][0]["nb_frames"])
        dur = float(meta["format"]["duration"])
    except Exception:
        return False
    if frames != 81 or abs(dur - 3.375) > 0.01:
        print("shot BAD SPEC", dst.name, frames, dur)
        return False
    return True


def build_visuals(force: bool = False) -> None:
    vdir = BASE / "visuals" / "shots"
    vdir.mkdir(parents=True, exist_ok=True)
    meta_out = BASE / "visuals" / "shots.json"
    meta: List[Dict[str, Any]] = []
    for spec in SHOT_PLAN:
        dst = vdir / f"{spec['id']}.mp4"
        srcp = SOURCE_SHOTS / str(spec["src"])
        if not srcp.is_file():
            raise RuntimeError(f"missing source shot: {srcp}")
        if force or not dst.exists() or dst.stat().st_size < 100_000:
            ok = make_shot(srcp, dst, spec)
            if not ok:
                raise RuntimeError(f"failed to make shot {spec['id']}")
            print(f"[visual] {spec['id']} <- {spec['src']} @ {spec['start']:.2f}s ({spec['label']})")
        else:
            print(f"[visual] {spec['id']} exists, skip")
        meta.append({**spec, "out": str(dst.relative_to(BASE))})
    meta_out.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # Link shared visual shots into each language work dir.
    for lang in ("zh", "en", "yue"):
        work = BASE / lang
        sdir = work / "shots"
        sdir.mkdir(parents=True, exist_ok=True)
        for spec in SHOT_PLAN:
            src = vdir / f"{spec['id']}.mp4"
            dst = sdir / f"{spec['id']}.mp4"
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
    # Save a contact sheet for quick QA.
    make_contact_sheet(vdir, BASE / "visuals" / "shots_contact.jpg")


def make_contact_sheet(vdir: Path, dst: Path) -> None:
    try:
        from PIL import Image, ImageDraw
    except Exception:
        return
    tmp = BASE / "visuals" / "_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    thumbs = []
    for spec in SHOT_PLAN:
        imgs = []
        for t in (0.15, 2.8):
            p = tmp / f"{spec['id']}_{t}.jpg"
            _run(["ffmpeg", "-v", "error", "-y", "-ss", str(t), "-i", str(vdir / f"{spec['id']}.mp4"),
                  "-frames:v", "1", "-vf", "scale=320:176", str(p)])
            if p.exists():
                im = Image.open(p).convert("RGB")
                d = ImageDraw.Draw(im)
                d.text((4, 4), f"{spec['id']} t={t}", fill=(255, 255, 0))
                imgs.append(im)
        if len(imgs) == 2:
            row = Image.new("RGB", (640, 176))
            row.paste(imgs[0], (0, 0))
            row.paste(imgs[1], (320, 0))
            thumbs.append(row)
    if not thumbs:
        return
    sheet = Image.new("RGB", (640 * 2, 176 * ((len(thumbs) + 1) // 2)), "black")
    for i, row in enumerate(thumbs):
        sheet.paste(row, ((i % 2) * 640, (i // 2) * 176))
    sheet.save(dst, quality=90)


def run_stage(lang: str, script: str, extra_env: Dict[str, str] | None = None) -> int:
    work = BASE / lang
    env = dict(os.environ)
    env["PILOT_WORK"] = str(work)
    if extra_env:
        env.update(extra_env)
    log = work / f"{Path(script).stem}.log"
    with log.open("w", encoding="utf-8") as fh:
        p = subprocess.run([sys.executable, str(ROOT / "scripts" / script)], cwd=str(ROOT), env=env,
                           stdout=fh, stderr=subprocess.STDOUT, text=True)
    tail = "\n".join(log.read_text(encoding="utf-8", errors="ignore").splitlines()[-8:])
    print(f"[{lang}] {script} rc={p.returncode}\n{tail}")
    return p.returncode


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plans-only", action="store_true")
    ap.add_argument("--visuals-only", action="store_true")
    ap.add_argument("--force-visuals", action="store_true")
    ap.add_argument("--tts-only", action="store_true")
    ap.add_argument("--assemble-only", action="store_true")
    ap.add_argument("--langs", default="zh,en,yue")
    args = ap.parse_args()
    langs = [x.strip() for x in args.langs.split(",") if x.strip()]

    if args.plans_only:
        write_plans()
        return 0
    if args.visuals_only:
        build_visuals(force=args.force_visuals)
        return 0
    if args.tts_only:
        rc = 0
        for lang in langs:
            rc |= run_stage(lang, "wangp_pilot_tts.py")
        return rc
    if args.assemble_only:
        rc = 0
        for lang in langs:
            rc |= run_stage(lang, "wangp_pilot_assemble.py")
        return rc

    write_plans()
    build_visuals(force=args.force_visuals)
    rc = 0
    for lang in langs:
        rc |= run_stage(lang, "wangp_pilot_tts.py")
        rc |= run_stage(lang, "wangp_pilot_assemble.py")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
