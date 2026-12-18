"""Data-driven voice casting for realistic synthetic characters.

Voices are chosen from the measured Kokoro-82M-v1.1-zh speaker F0 table that is
already in this project. The mapping is deterministic, local-only, and based on
each character's apparent age / gender / role — not on any real person's voice.
Nothing here clones a real identifiable person.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

DEFAULT_F0_TABLE = Path(__file__).resolve().parent / "voice_casting" / "f0_table.json"

# Curated fallbacks from the verified pilot (sid, measured F0, target class).
FALLBACK: List[Dict[str, Any]] = [
    {"sid": 68, "f0": 103.0, "rms": 0.112, "class": "older_male"},
    {"sid": 58, "f0": 125.0, "rms": 0.054, "class": "young_male"},
    {"sid": 13, "f0": 180.5, "rms": 0.059, "class": "adult_female"},
    {"sid": 25, "f0": 200.0, "rms": 0.071, "class": "young_female"},
    {"sid": 41, "f0": 342.9, "rms": 0.052, "class": "child_female"},
    {"sid": 99, "f0": 162.2, "rms": 0.063, "class": "older_female"},
]

PALETTE = ["#E8C07A", "#8FD3C7", "#F2A6B8", "#F0A15E", "#C7B6E6", "#D9D9D9"]

_AGE_WORDS: Sequence[Tuple[re.Pattern[str], int]] = (
    (re.compile(r"\b(?:newborn|infant|baby)\b", re.I), 1),
    (re.compile(r"\b(?:toddler)\b", re.I), 3),
    (re.compile(r"\b(?:child|kid|girl|boy)\b", re.I), 10),
    (re.compile(r"\b(?:teen|teenager|adolescent)\b", re.I), 16),
    (re.compile(r"\bearly twenties\b", re.I), 22),
    (re.compile(r"\bmid twenties\b", re.I), 25),
    (re.compile(r"\blate twenties\b", re.I), 28),
    (re.compile(r"\bearly thirties\b", re.I), 32),
    (re.compile(r"\bmid thirties\b", re.I), 35),
    (re.compile(r"\blate thirties\b", re.I), 38),
    (re.compile(r"\bearly forties\b", re.I), 42),
    (re.compile(r"\bmid forties\b", re.I), 45),
    (re.compile(r"\blate forties\b", re.I), 48),
    (re.compile(r"\bearly fifties\b", re.I), 52),
    (re.compile(r"\bmid fifties\b", re.I), 55),
    (re.compile(r"\blate fifties\b", re.I), 58),
    (re.compile(r"\bearly sixties\b", re.I), 62),
    (re.compile(r"\bmid sixties\b", re.I), 65),
    (re.compile(r"\blate sixties\b", re.I), 68),
    (re.compile(r"\b(?:seventies|septuagenarian)\b", re.I), 75),
    (re.compile(r"\b(?:eighties|octogenarian)\b", re.I), 85),
    (re.compile(r"\b(?:elderly|senior|old man|old woman|grandparent|grandmother|grandfather)\b", re.I), 72),
    (re.compile(r"\b(?:middle[- ]aged|middle aged)\b", re.I), 50),
    (re.compile(r"\byoung\b", re.I), 28),
    (re.compile(r"\badults? only\b", re.I), 40),
)
_CN_AGE_WORDS: Sequence[Tuple[re.Pattern[str], int]] = (
    (re.compile(r"(?:婴儿|寶寶|宝宝|新生兒|新生儿)"), 1),
    (re.compile(r"(?:幼童|幼兒|幼儿|小童)"), 4),
    (re.compile(r"(?:小女孩|小男孩|女孩子|男孩子|女孩|男孩|小孩|孩子|兒童|儿童)"), 9),
    (re.compile(r"(?:少女|少年|青少年)"), 15),
    (re.compile(r"(?:小伙子|小夥子|姑娘|青年|年輕人|年轻人)"), 24),
    (re.compile(r"(?:中年人|中年)"), 45),
    (re.compile(r"(?:老太太|老先生|老奶奶|老爺爺|老爷爷|老伯伯|老婆婆|阿婆|阿公|爺爺|爷爷|奶奶|外婆|外公|老人|長者|长者)"), 72),
)
_CN_DIGITS = {
    "零": 0, "一": 1, "二": 2, "两": 2, "兩": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}
_NUM_AGE = re.compile(
    r"\b(\d{1,3})\s*(?:[- ]?year[- ]?old|years? old|yo|y\.?o\.?|yrs?)\b", re.I
)
_NUM_AGE_CN = re.compile(r"(?<!\d)(\d{1,3})\s*(多|幾|几)?\s*(?:岁|歲)")
_AGED = re.compile(r"\baged?\s+(\d{1,3})\b", re.I)
_CN_AGE = re.compile(r"([零一二两兩三四五六七八九十百]+)\s*(多|幾|几)?\s*(?:岁|歲)")
_CN_AHEAD = re.compile(r"([零一二两兩三四五六七八九十百]+)\s*(?:出头|出頭)")
_EN_SOMETHING = re.compile(
    r"\b(twenty|thirty|forty|fifty|sixty|seventy|eighty)[- ]something\b", re.I
)
_EN_WORD_NUM = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80,
}
_DECADE = re.compile(r"\b(\d{1,3})0s\b", re.I)
_MALE = re.compile(
    r"\b(?:man|men|male|boy|father|dad|husband|grandfather|grandpa|uncle|"
    r"young man|old man|gentleman|brother|son)\b", re.I
)
_FEMALE = re.compile(
    r"\b(?:woman|women|female|girl|mother|mum|mom|wife|grandmother|grandma|"
    r"aunt|young woman|old woman|lady|sister|daughter)\b", re.I
)
_MALE_CN = (
    "男人", "男性", "男子", "男孩", "男童", "少年", "父亲", "父親", "爸爸",
    "丈夫", "先生", "叔叔", "伯伯", "爷爷", "爺爺", "外公", "阿公", "老头",
    "老頭", "老先生", "小伙子", "小夥子", "兄弟", "哥哥", "弟弟", "儿子",
    "兒子", "男记者", "男記者", "男老师", "男老師", "男医生", "男醫生",
)
_FEMALE_CN = (
    "女人", "女性", "女子", "女孩", "女童", "少女", "母亲", "母親", "妈妈",
    "媽媽", "太太", "女士", "小姐", "姐姐", "妹妹", "阿姨", "阿婆", "婆婆",
    "奶奶", "外婆", "姑娘", "女记者", "女記者", "女老师", "女老師",
    "女医生", "女醫生", "女儿", "女兒", "妻子",
)


def _cn_to_int(text: str) -> Optional[int]:
    """Parse simple Chinese numerals such as 十八 / 二十五 / 七十."""
    if not text:
        return None
    total = 0
    current = 0
    for ch in text:
        if ch in _CN_DIGITS:
            current = _CN_DIGITS[ch]
        elif ch == "十":
            if current == 0:
                current = 1
            total += current * 10
            current = 0
        elif ch == "百":
            if current == 0:
                current = 1
            total += current * 100
            current = 0
        else:
            return None
    value = total + current
    return value if 1 <= value <= 110 else None


def load_f0_table(path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Load measured Kokoro F0 samples, or use the verified curated fallback."""
    p = Path(path) if path else DEFAULT_F0_TABLE
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        rows = []
        for row in data:
            sid = int(row["sid"])
            f0 = float(row["f0"])
            rms = float(row.get("rms", 0.05))
            if f0 <= 0:
                continue
            rows.append({"sid": sid, "f0": f0, "rms": rms})
        if rows:
            return rows
    except Exception:
        pass
    return [dict(x) for x in FALLBACK]


def parse_age(*values: Any) -> Optional[int]:
    """Parse age hints such as 'late twenties', '58', '58岁', '六十多岁' into years."""
    for v in values:
        if isinstance(v, bool):
            continue
        if isinstance(v, (int, float)) and 1 <= float(v) <= 110:
            return int(round(float(v)))
        if isinstance(v, str) and re.fullmatch(r"\s*\d{1,3}\s*", v):
            age = int(v)
            if 1 <= age <= 110:
                return age
    text = " ".join(str(v) for v in values if v is not None)
    if not text:
        return None

    m = _NUM_AGE_CN.search(text)
    if m:
        age = int(m.group(1)) + (3 if m.group(2) else 0)
        return age if 1 <= age <= 110 else None
    m = _NUM_AGE.search(text)
    if m:
        age = int(m.group(1))
        return age if 1 <= age <= 110 else None
    m = _AGED.search(text)
    if m:
        age = int(m.group(1))
        return age if 1 <= age <= 110 else None

    for pattern, age in _AGE_WORDS:
        if pattern.search(text):
            return age

    m = _CN_AGE.search(text)
    if m:
        base = _cn_to_int(m.group(1))
        if base is not None:
            age = base + (3 if m.group(2) else 0)
            return age if 1 <= age <= 110 else None
    m = _CN_AHEAD.search(text)
    if m:
        base = _cn_to_int(m.group(1))
        if base is not None:
            return base + 2

    for pattern, age in _CN_AGE_WORDS:
        if pattern.search(text):
            return age

    m = _EN_SOMETHING.search(text)
    if m:
        base = _EN_WORD_NUM.get(m.group(1).lower())
        if base:
            return base + 2

    m = _DECADE.search(text)
    if m:
        base = int(m.group(1))
        if 1 <= base <= 9:
            return base * 10 + 5
    return None


def infer_gender(character: Dict[str, Any]) -> str:
    explicit = str(character.get("apparent_gender") or character.get("gender") or "").strip().lower()
    if explicit in {"female", "woman", "f", "女", "女性"}:
        return "female"
    if explicit in {"male", "man", "m", "男", "男性"}:
        return "male"
    text = " ".join(
        str(character.get(k) or "")
        for k in ("name", "role", "appearance", "look", "notes", "wardrobe")
    )
    female_hits = len(_FEMALE.findall(text)) + sum(text.count(w) for w in _FEMALE_CN)
    male_hits = len(_MALE.findall(text)) + sum(text.count(w) for w in _MALE_CN)
    if female_hits > male_hits:
        return "female"
    if male_hits > female_hits:
        return "male"
    return "unknown"


def _age_class(age: Optional[int], gender: str) -> str:
    if age is None:
        return "adult_female" if gender == "female" else "adult_male" if gender == "male" else "adult_neutral"
    if age < 13:
        return "child_female" if gender == "female" else "child_male"
    if age < 20:
        return "teen_female" if gender == "female" else "teen_male"
    if age < 35:
        return "young_female" if gender == "female" else "young_male"
    if age < 60:
        return "adult_female" if gender == "female" else "adult_male"
    return "older_female" if gender == "female" else "older_male"


def target_f0(age: Optional[int], gender: str) -> float:
    if age is None:
        return 180.0
    if gender == "female":
        if age < 13:
            return 330.0
        if age < 20:
            return 245.0
        if age < 35:
            return 205.0
        if age < 60:
            return 185.0
        return 165.0
    if gender == "male":
        if age < 13:
            return 250.0
        if age < 20:
            return 155.0
        if age < 35:
            return 125.0
        if age < 60:
            return 112.0
        return 100.0
    return 180.0


def speaking_speed(age: Optional[int]) -> float:
    """Natural speaking rate baseline by apparent age."""
    if age is None:
        return 0.98
    if age < 13:
        return 1.0
    if age < 20:
        return 1.03
    if age < 35:
        return 1.04
    if age < 50:
        return 1.0
    if age < 60:
        return 0.95
    if age < 75:
        return 0.9
    return 0.86


def default_delivery(age: Optional[int], gender: str = "unknown") -> str:
    """Age-appropriate natural speech delivery hint used for dialogue/TTS."""
    g = "woman" if gender == "female" else "man" if gender == "male" else "person"
    if age is None:
        return f"natural conversational {g}'s voice, clear and human, with small natural pauses"
    if age < 13:
        return "natural childlike speech, light and quick, simple wording, with natural pauses"
    if age < 20:
        return "natural youthful speech, slightly quick and expressive, with natural pauses"
    if age < 35:
        return (
            "natural young adult speech, relaxed and conversational, with subtle breath and pauses"
            if gender == "female"
            else "natural young adult speech, relaxed and grounded, with subtle breath and pauses"
        )
    if age < 60:
        return f"steady mature {g}'s speech, warm and natural, with small natural pauses"
    return f"warm older {g}'s speech, slower and gentle, with natural breath and pauses"


def default_voice_profile(age: Optional[int], gender: str = "unknown") -> Dict[str, str]:
    """Human voice profile for the script character_bible."""
    target = _age_class(age, gender)
    if age is None:
        return {"age_class": "adult", "tone": "natural, warm", "pace": "conversational"}
    if age < 13:
        return {"age_class": target, "tone": "bright, light, curious", "pace": "quick"}
    if age < 20:
        return {"age_class": target, "tone": "youthful, clear, expressive", "pace": "slightly quick"}
    if age < 35:
        tone = "clear, lively, natural" if gender == "female" else "relaxed, firm, natural"
        return {"age_class": target, "tone": tone, "pace": "conversational"}
    if age < 60:
        tone = "warm, steady, natural" if gender == "female" else "steady, warm, grounded"
        return {"age_class": target, "tone": tone, "pace": "measured"}
    tone = "warm, gentle, slightly weathered" if gender == "female" else "warm, weathered, gentle"
    return {"age_class": target, "tone": tone, "pace": "slower with natural pauses"}


def voice_style_description(age: Optional[int], gender: str = "unknown", role: str = "") -> str:
    """Short human description of the synthetic voice matched to age/gender/role."""
    g = "woman" if gender == "female" else "man" if gender == "male" else "person"
    if age is None:
        base = "natural conversational adult voice"
    elif age < 13:
        base = "bright, light child's voice"
    elif age < 20:
        base = "light, quick young person's voice"
    elif age < 35:
        base = "clear young woman's voice" if gender == "female" else "relaxed young man's voice"
    elif age < 60:
        base = "warm, steady mature woman's voice" if gender == "female" else "warm, grounded mature man's voice"
    else:
        base = "warm, slower older woman's voice" if gender == "female" else "warm, slightly weathered older man's voice"
    return f"{base}, natural human pacing, not robotic"


def delivery_speed_factor(emotion: Any = "", delivery: Any = "") -> float:
    """Small, safe speed adjustment for a line based on emotion/delivery."""
    text = f"{emotion or ''} {delivery or ''}".lower()
    if not text.strip():
        return 1.0
    if any(
        k in text
        for k in (
            "excited", "happy", "joy", "laugh", "eager", "urgent", "hurry",
            "angry", "argue", "shout", "energetic", "playful", "curious",
            "cheerful", "bright",
            "开心", "開心", "高兴", "高興", "兴奋", "興奮", "激动", "激動",
            "着急", "著急", "生气", "生氣", "笑", "好奇", "急切",
        )
    ):
        return 1.04
    if any(
        k in text
        for k in (
            "sad", "grief", "sorrow", "tired", "weary", "weak", "whisper",
            "solemn", "gentle", "tender", "soft", "calm", "quiet", "peaceful",
            "reflective", "slow", "slower", "frail", "wistful", "wistfully",
            "难过", "難過", "伤心", "傷心", "悲伤", "悲傷", "疲惫", "疲憊",
            "累", "轻", "輕", "温柔", "溫柔", "温和", "溫和", "平静", "平靜",
            "安静", "安靜", "慢", "低沉", "轻语", "輕語",
        )
    ):
        return 0.96
    return 1.0


def yue_pitch(voice_target: str, measured_f0: float) -> float:
    """Pitch factor for the single Cantonese female VITS voice.

    The local yue VITS voice is a young female voice, so we approximate age and
    gender with a conservative pitch shift. This is synthetic, not a clone.
    """
    if voice_target.startswith("child"):
        return 1.25
    if voice_target.startswith("teen") or voice_target.startswith("young_female"):
        return 1.02
    if voice_target.startswith("older_male") or voice_target.startswith("adult_male"):
        return 0.82
    if voice_target.startswith("young_male") or voice_target.startswith("teen_male"):
        return 0.90
    if voice_target.startswith("older_female"):
        return 0.94
    return 0.98


def _candidate_ok(row: Dict[str, Any], gender: str) -> bool:
    f0 = row["f0"]
    if gender == "female":
        return f0 >= 160.0
    if gender == "male":
        return f0 < 160.0
    return True


def _score(row: Dict[str, Any], want: float) -> float:
    # log-distance is perceptually closer than linear Hz distance for voice pitch.
    dist = abs(math.log(row["f0"] / want))
    weak = 0.08 if row.get("rms", 0.05) < 0.045 else 0.0
    return dist + weak


def choose_voice(
    age: Optional[int],
    gender: str,
    *,
    used: Optional[set[int]] = None,
    table: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    used = used if used is not None else set()
    rows = list(table) if table is not None else load_f0_table()
    want = target_f0(age, gender)
    pool = [r for r in rows if r["sid"] not in used and _candidate_ok(r, gender)]
    if not pool:
        pool = [r for r in rows if r["sid"] not in used]
    if not pool:
        pool = rows
    row = min(pool, key=lambda r: _score(r, want))
    used.add(int(row["sid"]))
    return {
        "voice_sid": int(row["sid"]),
        "measured_f0": round(float(row["f0"]), 1),
        "target_f0": want,
        "voice_backend": "kokoro",
    }


def _as_characters(obj: Dict[str, Any]) -> List[Dict[str, Any]]:
    if isinstance(obj.get("characters"), list):
        return [c for c in obj["characters"] if isinstance(c, dict)]
    if isinstance(obj.get("character_bible"), list):
        out = []
        for c in obj["character_bible"]:
            if not isinstance(c, dict):
                continue
            out.append({
                "name": c.get("name"),
                "role": c.get("role"),
                "appearance": c.get("look") or c.get("appearance") or c.get("wardrobe"),
                "age_range": c.get("age_years") or c.get("age_range"),
                "apparent_gender": c.get("apparent_gender"),
                "notes": c.get("notes"),
            })
        return out
    return []


def build_voice_cast(
    story_or_script: Dict[str, Any],
    *,
    table_path: Optional[Path] = None,
    max_characters: int = 8,
) -> List[Dict[str, Any]]:
    """Build a deterministic cast from story/script character descriptions."""
    table = load_f0_table(table_path)
    used: set[int] = set()
    cast: List[Dict[str, Any]] = []

    people = [c for c in _as_characters(story_or_script) if c.get("name")]
    for idx, ch in enumerate(people[:max_characters], 1):
        name = str(ch.get("name") or f"Character {idx}").strip()
        role = str(ch.get("role") or "character").strip()
        appearance = str(ch.get("appearance") or ch.get("look") or "").strip()
        age = parse_age(ch.get("age_years"), ch.get("age_range"), role, appearance, ch.get("notes"))
        gender = infer_gender(ch)
        vc = choose_voice(age, gender, used=used, table=table)
        target = _age_class(age, gender)
        cast.append({
            "id": f"c{idx:02d}",
            "name": name,
            "aliases": [name],
            "role": role,
            "look": appearance,
            "age_years": age,
            "apparent_gender": gender,
            "voice_target": target,
            "voice_sid": vc["voice_sid"],
            "voice_speed": speaking_speed(age),
            "measured_f0": vc["measured_f0"],
            "target_f0": vc["target_f0"],
            "voice_backend": vc["voice_backend"],
            "voice_style": voice_style_description(age, gender, role),
            "voice_delivery": default_delivery(age, gender),
            "voice_reason": (
                f"{role}; apparent age {age if age is not None else 'adult'}, {gender}; "
                f"target {target}; appearance-matched synthetic voice"
            ),
            "color": PALETTE[(idx - 1) % len(PALETTE)],
        })

    narrator = choose_voice(40, "female", used=used, table=table)
    cast.append({
        "id": "narrator",
        "name": "Narrator",
        "aliases": ["narrator", "旁白", "旁白（Narrator）", "Voiceover"],
        "role": "narrator / transition voice",
        "look": "",
        "age_years": 40,
        "apparent_gender": "female",
        "voice_target": "warm_narrator",
        "voice_sid": narrator["voice_sid"],
        "voice_speed": 0.95,
        "measured_f0": narrator["measured_f0"],
        "target_f0": narrator["target_f0"],
        "voice_backend": "kokoro",
        "voice_style": "warm, clear natural storyteller voice, not robotic",
        "voice_delivery": "natural storyteller speech, calm and clear, with gentle pauses",
        "voice_reason": "warm neutral narrator, distinct from character voices",
        "color": "#D9D9D9",
    })
    return cast


def enrich_cast(
    members: Sequence[Dict[str, Any]],
    *,
    table_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Fill/repair voice fields from each member's age, appearance and gender.

    Explicit voice_sid values that exist in the measured F0 table are preserved
    (so custom casting still works), while missing values are derived from the
    character's age/gender/appearance instead of falling back to one voice.
    """
    table = load_f0_table(table_path)
    rows_by_sid = {int(r["sid"]): r for r in table}
    used: set[int] = set()
    staged: List[Dict[str, Any]] = []

    for raw in members:
        if not isinstance(raw, dict):
            continue
        item = dict(raw)
        appearance = str(
            item.get("look") or item.get("appearance") or item.get("wardrobe") or ""
        ).strip()
        age = parse_age(
            item.get("age_years"), item.get("age_range"), item.get("role"),
            appearance, item.get("notes"),
        )
        gender = infer_gender({**item, "appearance": appearance})
        if age is not None:
            item["age_years"] = age
        if gender in {"female", "male"}:
            item["apparent_gender"] = gender
        else:
            item.setdefault("apparent_gender", "unknown")

        sid: Optional[int] = None
        if item.get("voice_sid") is not None:
            try:
                cand = int(item["voice_sid"])
                if cand in rows_by_sid:
                    sid = cand
                    used.add(cand)
            except (TypeError, ValueError):
                sid = None
        staged.append({"_item": item, "_sid": sid, "_age": age, "_gender": gender})

    out: List[Dict[str, Any]] = []
    for entry in staged:
        item = entry["_item"]
        sid = entry["_sid"]
        age = entry["_age"]
        gender = entry["_gender"]
        if sid is None:
            vc = choose_voice(age, gender, used=used, table=table)
            sid = int(vc["voice_sid"])
            item["measured_f0"] = vc["measured_f0"]
            item["target_f0"] = vc["target_f0"]
            item.setdefault("voice_backend", vc["voice_backend"])
        else:
            row = rows_by_sid[sid]
            item.setdefault("measured_f0", round(float(row["f0"]), 1))
            item.setdefault("target_f0", target_f0(age, gender))
            item.setdefault("voice_backend", "kokoro")
        item["voice_sid"] = sid
        if item.get("voice_speed") in (None, "", 0):
            item["voice_speed"] = speaking_speed(age)
        if not item.get("voice_target"):
            item["voice_target"] = _age_class(age, gender)
        if not item.get("voice_style"):
            item["voice_style"] = voice_style_description(age, gender, str(item.get("role") or ""))
        if not item.get("voice_delivery"):
            item["voice_delivery"] = default_delivery(age, gender)
        if not item.get("voice_reason"):
            item["voice_reason"] = (
                f"{item.get('role') or 'character'}; apparent age "
                f"{age if age is not None else 'adult'}, {gender}; "
                f"target {item['voice_target']}; appearance-matched synthetic voice"
            )
        item.setdefault("color", "#D9D9D9")
        if not item.get("aliases") and item.get("name"):
            item["aliases"] = [str(item["name"])]
        out.append(item)
    return out


def find_cast_member(cast: Iterable[Dict[str, Any]], speaker: Any) -> Dict[str, Any]:
    """Resolve a script speaker name to a cast entry, with sane fallbacks."""
    items = list(cast)
    if not items:
        return {}
    s = str(speaker or "").strip()
    if s:
        for c in items:
            if s == str(c.get("name")) or s in (c.get("aliases") or []):
                return c
        low = s.lower()
        for c in items:
            if any(low == str(a).lower() for a in (c.get("aliases") or [])):
                return c
    characters = [c for c in items if c.get("id") != "narrator"]
    if len(characters) == 1:
        return characters[0]
    for c in items:
        if c.get("id") == "narrator":
            return c
    return items[0]
