"""Video-generation backend adapter.

HONEST STATUS: no LOCAL video-generation model is installed on this machine,
and we do NOT fall back to cloud (user requires local-only). This adapter is a
clearly-marked extension point. It NEVER fabricates a video file.

Open-source local backends you can install (see README; download permitted):
  * ComfyUI + Wan2.2 (img2video/txt2video, photoreal)   https://github.com/comfyanonymous/ComfyUI
  * HunyuanVideo                                        https://github.com/Tencent-Hunyuan/HunyuanVideo
  * LTX-Video                                           https://github.com/Lightricks/LTX-Video
  * CogVideoX                                           https://github.com/THUDM/CogVideo
  * Stable Video Diffusion (SVD)                        https://github.com/Stability-AI/generative-models
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Protocol


class VideoBackend(Protocol):
    async def render_scene(
        self,
        scene: Dict[str, Any],
        *,
        face_directive: str,
        style_fragment: str,
        out_path: Path,
        start_image: Optional[Path] = None,
    ) -> Path: ...


class BlockedVideoBackend:
    """Raises honestly instead of producing fake output."""

    name = "blocked-no-local-video-model"

    async def render_scene(self, scene, *, face_directive, style_fragment, out_path, start_image=None):
        raise NotImplementedError(
            "No LOCAL video-generation model is installed; cloud is disabled by "
            "policy. Install e.g. ComfyUI + Wan2.2 / HunyuanVideo / LTX-Video "
            "(open source) and implement VideoBackend.render_scene. "
            f"Would render scene {scene.get('index')!r} -> {out_path}. "
            "No file was created; nothing was faked."
        )
