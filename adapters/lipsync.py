"""Lip-sync backend adapter.

HONEST STATUS: no LOCAL lip-sync model is installed; no cloud fallback.
Clearly-marked extension point. NEVER fabricates output.

Open-source local backends (download permitted; see README):
  * MuseTalk     https://github.com/TMElyralab/MuseTalk
  * LatentSync   https://github.com/bytedance/LatentSync
  * Wav2Lip      https://github.com/Rudrabha/Wav2Lip
  * SadTalker    https://github.com/OpenTalker/SadTalker
"""
from __future__ import annotations

from pathlib import Path
from typing import Protocol


class LipSyncBackend(Protocol):
    async def sync(self, video: Path, audio: Path, *, out_path: Path) -> Path: ...


class BlockedLipSyncBackend:
    name = "blocked-no-local-lipsync"

    async def sync(self, video, audio, *, out_path):
        raise NotImplementedError(
            "No LOCAL lip-sync model is installed; cloud disabled. Install "
            "open-source MuseTalk / LatentSync / Wav2Lip / SadTalker and "
            "implement LipSyncBackend.sync. No file was created; nothing was faked."
        )
