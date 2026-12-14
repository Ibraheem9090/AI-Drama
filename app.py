import contextlib
import io
import json
import os
import re
import subprocess
import tempfile
import urllib.parse
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests
import streamlit as st
from gtts import gTTS
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

NVIDIA_CHAT_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
DEFAULT_NVIDIA_MODEL = "nvidia/nemotron-3-ultra-550b-a55b"
VOICESTUDIO_REPO_URL = "https://github.com/debpalash/voicestudio"
DEFAULT_VOICESTUDIO_URL = "http://127.0.0.1:3900"
STICKMAN_REPO_URL = "https://github.com/kaomei/stickman-video-director.git"

VISUAL_STYLE_PRESETS: Dict[str, str] = {
    "3D Pixar-Style Cartoon (Viral Shorts)": (
        "3d animated cartoon film style, expressive character with big emotive eyes, "
        "vibrant studio lighting, rich textures, smooth depth of field, dynamic storytelling pose"
    ),
    "2D Expressive Story Illustration": (
        "2d hand-drawn animated story illustration, clean outlines, expressive character acting, "
        "warm color palette, lively motion energy, crisp background storytelling"
    ),
    "B1 Minimal Line Art (Stickman)": (
        "stickman animation, near-white paper texture, expressive black line-art character "
        "with clear facial expressions and dynamic body poses, clean 2d animation"
    ),
    "B2 Colorful Hand-Drawn (Stickman)": (
        "stickman animation, warm paper texture, soft hand-drawn colors, expressive stick character "
        "with clear dynamic actions and emotive staging"
    ),
    "A4 Cozy Storytelling (Stickman)": (
        "stickman animation, expressive round white-headed stick character in warm everyday "
        "2d environments, soft lighting, smooth transitions"
    ),
    "A6 Amber Noir": (
        "stylized animated character in warm golden light and deep dramatic shadows, "
        "high contrast, cinematic short-film mood, expressive story beats"
    ),
    "A1 Classic Minimalist (Light)": (
        "minimalist animated character on clean light canvas, bold lines, up to 3 accent colors, "
        "crisp motion beats"
    ),
    "A1 Classic Minimalist (Dark)": (
        "minimalist animated character on dark background, clean line art, high contrast, "
        "crisp motion beats"
    ),
}

REEL_FORMATS: Dict[str, str] = {
    "Kids Cartoon Moral Story": (
        "Wholesome, colorful, easy-to-follow story with a clear moral and expressive character reactions."
    ),
    "Viral Twist / Emotional Short": (
        "Fast hook in first 3 seconds, relatable or emotional buildup, and a memorable punchline or twist at the end."
    ),
    "Funny / Relatable Micro-Story": (
        "Snappy comedic pacing, exaggerated expressive reactions, and a quick funny payoff."
    ),
    "Fact / Mystery Mini-Story": (
        "Curiosity hook, escalating visual beats, and a satisfying reveal."
    ),
}

BLOCKED_HARMFUL_TERMS = [
    "gore", "bloodbath", "dismember", "non-consensual", "self-harm", "suicide"
]


# ==============================================================================
# DATA MODELS
# ==============================================================================

@dataclass
class Scene:
    id: int
    narration: str
    visual_prompt: str
    beat_0_3s: str = "character enters with a strong hook expression and reacts"
    beat_3_7s: str = "character performs main dynamic action or gesture"
    beat_7_10s: str = "character reacts to outcome and transitions smoothly"
    duration_sec: float = 6.0
    image_paths: List[str] = field(default_factory=list)
    image_path: Optional[str] = None
    audio_path: Optional[str] = None


@dataclass
class ProjectState:
    project_id: str = "reel_story_01"
    director_mode: str = "Autopilot Style (Local Render)"
    audience_mode: str = "Kids & Family"
    reel_format: str = "Viral Twist / Emotional Short"
    prompt: str = ""
    language: str = "Hindi"
    stickman_style: str = "3D Pixar-Style Cartoon (Viral Shorts)"
    character_lock: str = (
        "Consistent main animated character with identical face/head design, outfit, "
        "and signature color across every scene"
    )
    aspect_ratio: str = "9:16"
    target_scenes: int = 4
    frames_per_scene: int = 2
    burn_captions: bool = True
    tts_engine: str = "VoiceStudio Local (with gTTS fallback)"
    voicestudio_url: str = DEFAULT_VOICESTUDIO_URL
    voicestudio_voice: str = ""
    voicestudio_model: str = ""
    reel_title: str = ""
    reel_caption: str = ""
    story_text: str = ""
    scenes: List[Scene] = field(default_factory=list)
    output_video_path: Optional[str] = None
    output_gif_path: Optional[str] = None
    output_srt_path: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


# ==============================================================================
# GUARDRAILS & PROMPT COMPOSER
# ==============================================================================

def sanitize_text(text: str, audience_mode: str, fallback: str) -> str:
    cleaned = (text or "").strip()
    for term in BLOCKED_HARMFUL_TERMS:
        cleaned = re.sub(rf"\b{re.escape(term)}\b", "", cleaned, flags=re.IGNORECASE)
    if audience_mode == "Kids & Family":
        for term in ["horror", "scary", "nightmare", "violent", "weapon", "gun", "knife"]:
            cleaned = re.sub(rf"\b{re.escape(term)}\b", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,.-")
    return cleaned if cleaned else fallback


def compose_scene_prompt(
    state: ProjectState,
    scene: Scene,
    beat_index: int = 0,
    total_beats: int = 2,
) -> str:
    style_desc = VISUAL_STYLE_PRESETS.get(
        state.stickman_style,
        VISUAL_STYLE_PRESETS["3D Pixar-Style Cartoon (Viral Shorts)"],
    )
    safe_char = sanitize_text(
        state.character_lock,
        state.audience_mode,
        "consistent recurring animated character",
    )
    safe_visual = sanitize_text(
        scene.visual_prompt,
        state.audience_mode,
        "animated character acting out the story beat",
    )

    if total_beats <= 1:
        active_phase = (
            f"Action progression: {scene.beat_0_3s}, then {scene.beat_3_7s}, "
            f"ending with {scene.beat_7_10s}."
        )
    elif beat_index == 0:
        active_phase = f"Opening motion frame [0-3s]: {scene.beat_0_3s}."
    elif beat_index == 1:
        active_phase = f"Mid-action motion frame [3-7s]: {scene.beat_3_7s}."
    else:
        active_phase = f"Follow-through / payoff frame [7-10s]: {scene.beat_7_10s}."

    return (
        f"{style_desc}. "
        f"Character continuity lock: {safe_char}. "
        f"Scene & setting: {safe_visual}. "
        f"{active_phase} "
        f"Dynamic character pose and clear motion, no static pose, no text overlays."
    )


# ==============================================================================
# STATELESS NVIDIA NIM CLIENT (FRESH CONTEXT PER STEP)
# ==============================================================================

class StatelessNvidiaClient:
    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_NVIDIA_MODEL,
        enable_thinking: bool = False,
    ) -> None:
        self.api_key = api_key.strip()
        self.model = model.strip() or DEFAULT_NVIDIA_MODEL
        self.enable_thinking = enable_thinking

    def chat_stateless(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 1200,
        temperature: float = 0.7,
    ) -> str:
        if not self.api_key:
            raise ValueError("Missing NVIDIA_API_KEY. Add it in Streamlit Secrets or the sidebar.")

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt.strip()},
                {"role": "user", "content": user_prompt.strip()},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "chat_template_kwargs": {
                "enable_thinking": self.enable_thinking,
            },
        }

        resp = requests.post(NVIDIA_CHAT_URL, headers=headers, json=payload, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        message = data["choices"][0]["message"]
        return (message.get("content") or "").strip()


# ==============================================================================
# VOICESTUDIO (debpalash/voicestudio) CLIENT + FALLBACK TTS
# ==============================================================================

def map_language_code(language: str) -> str:
    lang_clean = (language or "").strip().lower()
    lang_map = {
        "hindi": "hi",
        "hinglish": "hi",
        "english": "en",
        "marathi": "mr",
        "spanish": "es",
        "french": "fr",
        "german": "de",
        "japanese": "ja",
        "korean": "ko",
        "arabic": "ar",
        "portuguese": "pt",
    }
    return lang_map.get(lang_clean, "hi" if lang_clean.startswith("hin") else "en")


class VoiceStudioClient:
    """
    Connects to a locally running debpalash/VoiceStudio instance (default http://127.0.0.1:3900)
    and normalizes output audio to a 24 kHz mono WAV file via ffmpeg.
    """

    def __init__(
        self,
        base_url: str = DEFAULT_VOICESTUDIO_URL,
        api_key: str = "",
        voice: str = "",
        model: str = "",
        ref_audio_path: Optional[Path] = None,
    ) -> None:
        self.base_url = (base_url or DEFAULT_VOICESTUDIO_URL).strip().rstrip("/")
        self.api_key = (api_key or "").strip()
        self.voice = (voice or "").strip()
        self.model = (model or "").strip()
        self.ref_audio_path