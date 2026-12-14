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
        self.ref_audio_path = ref_audio_path

    def _headers(self) -> Dict[str, str]:
        headers: Dict[str, str] = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
            headers["X-API-Key"] = self.api_key
        return headers

    def check_health(self) -> Tuple[bool, str]:
        for path in ["/health", "/api/health", "/v1/health", "/models", "/api/models", "/"]:
            try:
                resp = requests.get(f"{self.base_url}{path}", headers=self._headers(), timeout=4)
                if resp.status_code < 500:
                    return True, f"Connected via {path} (HTTP {resp.status_code})"
            except Exception:
                continue
        return False, f"Unreachable at {self.base_url}"

    def _convert_bytes_to_wav(self, audio_bytes: bytes, out_wav: Path, ext_hint: str = ".wav") -> bool:
        raw_temp = out_wav.with_name(f"{out_wav.stem}_vs_raw{ext_hint}")
        try:
            raw_temp.write_bytes(audio_bytes)
            cmd = [
                "ffmpeg",
                "-y",
                "-i",
                str(raw_temp),
                "-ar",
                "24000",
                "-ac",
                "1",
                str(out_wav),
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return out_wav.exists() and out_wav.stat().st_size > 44
        except Exception:
            return False
        finally:
            if raw_temp.exists():
                with contextlib.suppress(OSError):
                    raw_temp.unlink()

    def _extract_audio_bytes(self, resp: requests.Response) -> Optional[Tuple[bytes, str]]:
        content_type = (resp.headers.get("Content-Type") or "").lower()
        if "audio/" in content_type or "application/octet-stream" in content_type:
            ext = ".mp3" if "mpeg" in content_type or "mp3" in content_type else ".wav"
            return resp.content, ext

        if "application/json" in content_type:
            try:
                data: Any = resp.json()
            except Exception:
                return None
            if isinstance(data, dict):
                # Check common URL / file path fields
                for key in ["audio_url", "url", "output_url", "file_url", "path", "audio_path", "output_path"]:
                    val = data.get(key)
                    if isinstance(val, str) and val.strip():
                        if val.startswith("http://") or val.startswith("https://"):
                            r2 = requests.get(val, headers=self._headers(), timeout=60)
                            if r2.ok and r2.content:
                                return r2.content, ".wav"
                        elif val.startswith("/"):
                            r2 = requests.get(f"{self.base_url}{val}", headers=self._headers(), timeout=60)
                            if r2.ok and r2.content:
                                return r2.content, ".wav"
                        else:
                            local_p = Path(val)
                            if local_p.exists() and local_p.is_file():
                                return local_p.read_bytes(), local_p.suffix or ".wav"
                # Check base64 audio fields
                import base64
                for key in ["audio_base64", "audio", "b64_audio", "data"]:
                    val = data.get(key)
                    if isinstance(val, str) and len(val) > 100:
                        b64_str = val.split(",", 1)[-1]
                        with contextlib.suppress(Exception):
                            decoded = base64.b64decode(b64_str)
                            if len(decoded) > 100:
                                return decoded, ".wav"
        return None

    def synthesize(self, text: str, language: str, out_path: Path) -> bool:
        clean_text = (text or "").strip()
        if not clean_text:
            return False

        lang_code = map_language_code(language)
        endpoints = [
            "/api/tts",
            "/tts",
            "/api/generate",
            "/generate",
            "/api/speech",
            "/v1/audio/speech",
        ]

        payload: Dict[str, Any] = {
            "text": clean_text,
            "input": clean_text,
            "language": lang_code,
            "lang": lang_code,
        }
        if self.voice:
            payload["voice"] = self.voice
            payload["voice_id"] = self.voice
            payload["speaker"] = self.voice
        if self.model:
            payload["model"] = self.model
            payload["repo_id"] = self.model

        for ep in endpoints:
            url = f"{self.base_url}{ep}"
            try:
                if self.ref_audio_path and self.ref_audio_path.exists() and self.ref_audio_path.is_file():
                    with open(self.ref_audio_path, "rb") as ref_f:
                        files = {
                            "reference_audio": (self.ref_audio_path.name, ref_f, "audio/wav"),
                            "audio": (self.ref_audio_path.name, ref_f, "audio/wav"),
                        }
                        # Re-seek before second file entry
                        ref_f.seek(0)
                        form_data = {k: str(v) for k, v in payload.items()}
                        resp = requests.post(
                            url,
                            headers=self._headers(),
                            data=form_data,
                            files={"reference_audio": (self.ref_audio_path.name, ref_f, "audio/wav")},
                            timeout=90,
                        )
                else:
                    req_headers = {**self._headers(), "Content-Type": "application/json"}
                    resp = requests.post(url, headers=req_headers, json=payload, timeout=90)

                if resp.status_code == 404:
                    continue
                if not resp.ok:
                    continue

                extracted = self._extract_audio_bytes(resp)
                if extracted:
                    audio_bytes, ext_hint = extracted
                    if self._convert_bytes_to_wav(audio_bytes, out_path, ext_hint=ext_hint):
                        return True
            except Exception:
                continue

        return False


# ==============================================================================
# PIPELINE HELPERS + REEL / STICKMAN RENDER BRIDGE
# ==============================================================================

def get_workspace_dir() -> Path:
    base = Path(tempfile.gettempdir()) / "reel_story_studio"
    base.mkdir(parents=True, exist_ok=True)
    return base


def get_dimensions(aspect_ratio: str) -> Tuple[int, int]:
    return (720, 1280) if aspect_ratio == "9:16" else (1280, 720)


def parse_scenes_json(
    raw_text: str,
    story_text: str,
    target_scenes: int,
    audience_mode: str,
) -> List[Scene]:
    cleaned = re.sub(r"```(?:json)?|```", "", raw_text or "").strip()
    match = re.search(r"\[.*\]", cleaned, re.DOTALL)
    if not match:
        sentences = [s.strip() for s in re.split(r"[.!?।]+", story_text) if s.strip()]
        if not sentences:
            sentences = [story_text.strip() or "Ek chhoti si dilchasp kahani shuru hoti hai."]
        built: List[Scene] = []
        for i in range(target_scenes):
            sent = sentences[i % len(sentences)]
            built.append(
                Scene(
                    id=i + 1,
                    narration=sanitize_text(sent, audience_mode, "Let's continue the story."),
                    visual_prompt=f"Animated character scene {i + 1} with clear action and expressive staging",
                    duration_sec=6.0,
                )
            )
        return built

    items = json.loads(match.group(0))
    scenes: List[Scene] = []
    for idx, item in enumerate(items[:target_scenes], start=1):
        scenes.append(
            Scene(
                id=int(item.get("id", idx)),
                narration=sanitize_text(
                    str(item.get("narration", "")),
                    audience_mode,
                    "Let's continue the story.",
                ),
                visual_prompt=sanitize_text(
                    str(item.get("visual_prompt", "")),
                    audience_mode,
                    "Animated character acting out the scene",
                ),
                beat_0_3s=str(item.get("beat_0_3s", "character starts motion and reacts")).strip(),
                beat_3_7s=str(item.get("beat_3_7s", "main action or gesture unfolds")).strip(),
                beat_7_10s=str(item.get("beat_7_10s", "transition toward next clip")).strip(),
                duration_sec=max(3.0, min(15.0, float(item.get("duration_sec", 6.0)))),
            )
        )
    return scenes


def default_placeholder_image(prompt: str, aspect_ratio: str, out_path: Path) -> Path:
    width, height = get_dimensions(aspect_ratio)
    img = Image.new("RGB", (width, height), color=(245, 245, 242))
    draw = ImageDraw.Draw(img)
    draw.rectangle([24, 24, width - 24, height - 24], outline=(30, 30, 30), width=3)
    wrapped = "\n".join(prompt[i : i + 44] for i in range(0, min(len(prompt), 264), 44))
    draw.text((48, 56), wrapped, fill=(20, 20, 20))
    img.save(out_path)
    return out_path


def generate_scene_image(prompt: str, aspect_ratio: str, out_path: Path, seed_offset: int = 0) -> Path:
    width, height = get_dimensions(aspect_ratio)
    encoded_prompt = urllib.parse.quote(prompt[:500])
    seed_param = f"&seed={1000 + seed_offset}" if seed_offset else ""
    url = f"https://image.pollinations.ai/prompt/{encoded_prompt}?width={width}&height={height}&nologo=true{seed_param}"
    try:
        resp = requests.get(url, timeout=90)
        resp.raise_for_status()
        img = Image.open(io.BytesIO(resp.content)).convert("RGB")
        img = img.resize((width, height), Image.Resampling.LANCZOS)
        if seed_offset % 2 == 1:
            img = ImageEnhance.Contrast(img).enhance(1.04)
        img.save(out_path)
        return out_path
    except Exception:
        return default_placeholder_image(prompt, aspect_ratio, out_path)


def create_motion_variant_from_base(base_img_path: Path, out_path: Path, variant_idx: int) -> Path:
    """
    Creates a subtle dynamic camera/framing variation from an existing scene image
    so multi-frame motion works even without extra network calls.
    """
    img = Image.open(base_img_path).convert("RGB")
    w, h = img.size
    if variant_idx % 2 == 1:
        crop_w = int(w * 0.92)
        crop_h = int(h * 0.92)
        left = int((w - crop_w) * 0.5)
        top = int((h - crop_h) * 0.35)
        cropped = img.crop((left, top, left + crop_w, top + crop_h))
        img = cropped.resize((w, h), Image.Resampling.LANCZOS)
        img = ImageEnhance.Brightness(img).enhance(1.03)
    else:
        img = img.filter(ImageFilter.SMOOTH_MORE)
    img.save(out_path)
    return out_path


def default_silent_audio(text: str, out_path: Path) -> Path:
    sr = 24000
    duration = max(2.0, min(10.0, len(text) * 0.06))
    num_frames = int(sr * duration)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(b"\x00\x00" * num_frames)
    return out_path


def synthesize_with_gtts(text: str, language: str, out_path: Path) -> Path:
    lang_code = map_language_code(language)
    mp3_temp = out_path.with_suffix(".mp3")
    try:
        tts = gTTS(text=text, lang=lang_code, slow=False)
        tts.save(str(mp3_temp))
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(mp3_temp),
            "-ar",
            "24000",
            "-ac",
            "1",
            str(out_path),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if mp3_temp.exists() and out_path.exists():
            mp3_temp.unlink()
        return out_path
    except Exception:
        if mp3_temp.exists():
            with contextlib.suppress(OSError):
                mp3_temp.unlink()
        return default_silent_audio(text, out_path)


def synthesize_narration_audio(
    text: str,
    language: str,
    out_path: Path,
    voicestudio_client: Optional[VoiceStudioClient] = None,
    prefer_voicestudio: bool = True,
) -> Path:
    clean_text = (text or "").strip()
    if not clean_text:
        return default_silent_audio("scene", out_path)

    if prefer_voicestudio and voicestudio_client is not None:
        if voicestudio_client.synthesize(clean_text, language, out_path):
            return out_path

    return synthesize_with_gtts(clean_text, language, out_path)


def get_audio_duration(wav_path: Path) -> float:
    with contextlib.closing(wave.open(str(wav_path), "rb")) as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        if rate <= 0:
            return 3.0
        return float(frames / rate)


def format_srt_timestamp(seconds: float) -> str:
    ms = int(round((seconds - int(seconds)) * 1000))
    total_sec = int(seconds)
    hrs = total_sec // 3600
    mins = (total_sec % 3600) // 60
    secs = total_sec % 60
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def build_srt_subtitles(scenes: List[Scene], clip_durations: List[float], srt_path: Path) -> Path:
    lines: List[str] = []
    cursor = 0.0
    for idx, (scene, dur) in enumerate(zip(scenes, clip_durations), start=1):
        start_ts = format_srt_timestamp(cursor)
        end_ts = format_srt_timestamp(cursor + dur)
        caption_text = re.sub(r"\s+", " ", (scene.narration or "").strip())
        if caption_text:
            lines.append(str(idx))
            lines.append(f"{start_ts} --> {end_ts}")
            lines.append(caption_text)
            lines.append("")
        cursor += dur
    srt_path.write_text("\n".join(lines), encoding="utf-8")
    return srt_path


def try_run_autopilot_mjs(repo_dir: Path, project_json: Path, out_dir: Path) -> Optional[Path]:
    """
    Attempts to invoke scripts/autopilot.mjs if kaomei/stickman-video-director
    is cloned locally with Node 20+ installed.
    """
    script_path = repo_dir / "scripts" / "autopilot.mjs"
    if not script_path.exists():
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = ["node", str(script_path.resolve()), "--input", str(project_json.resolve()), "--out", str(out_dir.resolve())]
    try:
        subprocess.run(cmd, cwd=str(repo_dir), check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        mp4s = sorted(out_dir.glob("*.mp4"))
        return mp4s[0] if mp4s else None
    except Exception:
        return None


def export_animated_gif(mp4_path: Path, gif_path: Path, width: int = 480) -> Path:
    vf_filter = (
        f"fps=12,scale={width}:-1:flags=lanczos,"
        f"split[s0][s1];[s0]palettegen=stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=3"
    )
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(mp4_path),
        "-vf",
        vf_filter,
        "-loop",
        "0",
        str(gif_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return gif_path


def render_frame_clip(
    img_path: Path,
    audio_path: Optional[Path],
    out_mp4: Path,
    duration_sec: float,
    width: int,
    height: int,
    fps: int,
    motion_phase: int = 0,
) -> Path:
    total_frames = max(1, int(duration_sec * fps))
    if motion_phase % 2 == 0:
        zoom_expr = f"1.02+0.05*on/max(1,{total_frames})"
        x_expr = "(iw-iw/zoom)/2 + (iw*0.02)*sin(on*0.25)"
        y_expr = f"(ih-ih/zoom)/2 - (ih*0.015)*on/max(1,{total_frames})"
    else:
        zoom_expr = f"1.07-0.05*on/max(1,{total_frames})"
        x_expr = "(iw-iw/zoom)/2 - (iw*0.02)*sin(on*0.25)"
        y_expr = f"(ih-ih/zoom)/2 + (ih*0.015)*on/max(1,{total_frames})"

    vf_filter = (
        f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black,"
        f"zoompan=z='{zoom_expr}':x='{x_expr}':y='{y_expr}':"
        f"d={total_frames}:s={width}x{height}:fps={fps},"
        f"format=yuv420p"
    )
    cmd = ["ffmpeg", "-y", "-loop", "1", "-i", str(img_path)]
    if audio_path and audio_path.exists():
        cmd.extend(["-i", str(audio_path)])
    cmd.extend([
        "-vf",
        vf_filter,
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-t",
        f"{duration_sec:.2f}",
    ])
    if audio_path and audio_path.exists():
        cmd.extend(["-c:a", "aac", "-b:a", "128k", "-shortest"])
    cmd.append(str(out_mp4))
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return out_mp4


def render_stickman_media(
    state: ProjectState,
    image_fn: Callable[..., Path] = generate_scene_image,
    tts_fn: Callable[[str, str, Path], Path] = synthesize_narration_audio,
    fps: int = 24,
    create_gif: bool = True,
    stickman_repo_dir: Optional[Path] = None,
) -> Path:
    proj_dir = get_workspace_dir() / state.project_id
    assets_dir = proj_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    brief_path = proj_dir / "director_brief.json"
    brief_path.write_text(json.dumps(state.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    if stickman_repo_dir and stickman_repo_dir.exists():
        external_mp4 = try_run_autopilot_mjs(stickman_repo_dir, brief_path, assets_dir / "autopilot_out")
        if external_mp4 and external_mp4.exists():
            final_video = proj_dir / "final_story.mp4"
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(external_mp4), "-c", "copy", str(final_video)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            state.output_video_path = str(final_video)
            if create_gif:
                gif_out = proj_dir / "final_story.gif"
                export_animated_gif(final_video, gif_out, width=480 if state.aspect_ratio == "9:16" else 640)
                state.output_gif_path = str(gif_out)
            return final_video

    width, height = get_dimensions(state.aspect_ratio)
    scene_video_paths: List[Path] = []
    actual_durations: List[float] = []
    num_frames = max(1, min(3, int(state.frames_per_scene)))

    for scene in state.scenes:
        audio_file = (
            Path(scene.audio_path)
            if scene.audio_path
            else (assets_dir / f"scene_{scene.id:02d}.wav")
        )
        if not audio_file.exists():
            audio_file = tts_fn(scene.narration, state.language, audio_file)
            scene.audio_path = str(audio_file)

        audio_dur = get_audio_duration(audio_file)
        clip_dur = max(scene.duration_sec, audio_dur + 0.35)
        actual_durations.append(clip_dur)

        existing_frames = [Path(p) for p in scene.image_paths if Path(p).exists()]
        if len(existing_frames) < num_frames:
            generated_frames: List[Path] = []
            primary_img = (
                Path(scene.image_path)
                if (scene.image_path and Path(scene.image_path).exists())
                else (assets_dir / f"scene_{scene.id:02d}_f1.png")
            )
            if not primary_img.exists():
                prompt_0 = compose_scene_prompt(state, scene, beat_index=0, total_beats=num_frames)
                primary_img = image_fn(prompt_0, state.aspect_ratio, primary_img, scene.id * 10 + 1)
            generated_frames.append(primary_img)

            for f_idx in range(1, num_frames):
                sub_img = assets_dir / f"scene_{scene.id:02d}_f{f_idx + 1}.png"
                if not sub_img.exists():
                    sub_img = create_motion_variant_from_base(primary_img, sub_img, f_idx)
                generated_frames.append(sub_img)

            scene.image_paths = [str(p) for p in generated_frames]
            scene.image_path = str(generated_frames[0])
            existing_frames = generated_frames
        else:
            scene.image_path = str(existing_frames[0])

        sub_dur = clip_dur / len(existing_frames)
        sub_clips: List[Path] = []
        for f_idx, frame_path in enumerate(existing_frames):
            sub_mp4 = assets_dir / f"sub_{scene.id:02d}_{f_idx + 1}.mp4"
            render_frame_clip(
                img_path=frame_path,
                audio_path=None,
                out_mp4=sub_mp4,
                duration_sec=sub_dur,
                width=width,
                height=height,
                fps=fps,
                motion_phase=f_idx,
            )
            sub_clips.append(sub_mp4)

        sub_list = assets_dir / f"sublist_{scene.id:02d}.txt"
        with open(sub_list, "w", encoding="utf-8") as f:
            for sc in sub_clips:
                f.write(f"file '{sc.resolve()}'\n")

        silent_scene_mp4 = assets_dir / f"silent_scene_{scene.id:02d}.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(sub_list),
                "-c",
                "copy",
                str(silent_scene_mp4),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        scene_clip = assets_dir / f"clip_{scene.id:02d}.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(silent_scene_mp4),
                "-i",
                str(audio_file),
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-t",
                f"{clip_dur:.2f}",
                "-shortest",
                str(scene_clip),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        scene_video_paths.append(scene_clip)

    srt_file = build_srt_subtitles(state.scenes, actual_durations, proj_dir / "captions.srt")
    state.output_srt_path = str(srt_file)

    concat_list = assets_dir / "clips.txt"
    with open(concat_list, "w", encoding="utf-8") as f:
        for c in scene_video_paths:
            f.write(f"file '{c.resolve()}'\n")

    merged_raw = assets_dir / "merged_raw.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-c",
            "copy",
            str(merged_raw),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    final_video = proj_dir / "final_story.mp4"
    if state.burn_captions and srt_file.exists():
        escaped_srt = str(srt_file.resolve()).replace("\\", "/").replace(":", "\\:")
        sub_filter = (
            f"subtitles='{escaped_srt}':force_style="
            "'FontSize=18,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BorderStyle=3,Outline=2,Shadow=1,MarginV=70'"
        )
        try:
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(merged_raw),
                    "-vf",
                    sub_filter,
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-c:a",
                    "copy",
                    str(final_video),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except subprocess.CalledProcessError:
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(merged_raw), "-c", "copy", str(final_video)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
    else:
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(merged_raw), "-c", "copy", str(final_video)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    state.output_video_path = str(final_video)

    if create_gif:
        gif_out = proj_dir / "final_story.gif"
        export_animated_gif(final_video, gif_out, width=480 if state.aspect_ratio == "9:16" else 640)
        state.output_gif_path = str(gif_out)

    return final_video


# ==============================================================================
# STREAMLIT APP
# ==============================================================================

st.set_page_config(page_title="Viral Reel & Story Director Studio", layout="wide")

if "project_state" not in st.session_state:
    st.session_state.project_state = ProjectState()

state: ProjectState = st.session_state.project_state

with st.sidebar:
    st.header("Configuration")
    secret_key = st.secrets.get("NVIDIA_API_KEY", "") if hasattr(st, "secrets") else ""
    env_key = os.environ.get("NVIDIA_API_KEY", "")
    default_key = secret_key or env_key

    api_key = st.text_input(
        "NVIDIA API Key",
        value=default_key,
        type="password",
        help="Loaded from st.secrets['NVIDIA_API_KEY'] or NVIDIA_API_KEY env var.",
    )
    model_name = st.text_input("NVIDIA Model ID", value=DEFAULT_NVIDIA_MODEL)
    state.project_id = st.text_input("Project ID", value=state.project_id)

    st.divider()
    st.subheader("VoiceStudio (Local Voice AI)")
    st.caption(f"Repo: [{VOICESTUDIO_REPO_URL}]({VOICESTUDIO_REPO_URL})")

    tts_mode_options = [
        "VoiceStudio Local (with gTTS fallback)",
        "VoiceStudio Local Only",
        "gTTS Only",
    ]
    state.tts_engine = st.selectbox(
        "Narration Engine",
        options=tts_mode_options,
        index=tts_mode_options.index(state.tts_engine) if state.tts_engine in tts_mode_options else 0,
    )
    state.voicestudio_url = st.text_input(
        "VoiceStudio Server URL",
        value=state.voicestudio_url,
        help="Default local VoiceStudio port is http://127.0.0.1:3900.",
    )
    vs_api_key = st.text_input(
        "VoiceStudio API Key (optional)",
        value=os.environ.get("OMNIVOICE_API_KEY", ""),
        type="password",
        help="Optional bearer/API key if your local VoiceStudio server requires authentication.",
    )
    state.voicestudio_voice = st.text_input(
        "VoiceStudio Voice / Speaker ID (optional)",
        value=state.voicestudio_voice,
    )
    state.voicestudio_model = st.text_input(
        "VoiceStudio Model ID (optional)",
        value=state.voicestudio_model,
        placeholder="e.g., k2-fsa/OmniVoice",
    )
    ref_audio_upload = st.file_uploader(
        "Reference Audio for Voice Cloning (optional WAV/MP3)",
        type=["wav", "mp3", "m4a", "ogg"],
    )

    ref_audio_path: Optional[Path] = None
    if ref_audio_upload is not None:
        ref_dir = get_workspace_dir() / state.project_id / "ref_audio"
        ref_dir.mkdir(parents=True, exist_ok=True)
        ref_audio_path = ref_dir / ref_audio_upload.name
        ref_audio_path.write_bytes(ref_audio_upload.getvalue())

    if st.button("Test VoiceStudio Connection"):
        probe_client = VoiceStudioClient(
            base_url=state.voicestudio_url,
            api_key=vs_api_key,
            voice=state.voicestudio_voice,
            model=state.voicestudio_model,
            ref_audio_path=ref_audio_path,
        )
        ok, status_msg = probe_client.check_health()
        if ok:
            st.success(status_msg)
        else:
            st.warning(status_msg)

    st.divider()
    repo_path_str = st.text_input(
        "stickman-video-director Path (optional)",
        value="./stickman-video-director",
        help=f"Optional local clone of {STICKMAN_REPO_URL} to check scripts/autopilot.mjs.",
    )

client = StatelessNvidiaClient(api_key=api_key, model=model_name, enable_thinking=False)
voicestudio_client = VoiceStudioClient(
    base_url=state.voicestudio_url,
    api_key=vs_api_key,
    voice=state.voicestudio_voice,
    model=state.voicestudio_model,
    ref_audio_path=ref_audio_path,
)
stickman_repo_dir = Path(repo_path_str).expanduser() if repo_path_str.strip() else None


def active_tts_fn(text: str, language: str, out_path: Path) -> Path:
    if state.tts_engine == "gTTS Only":
        return synthesize_with_gtts(text, language, out_path)
    if state.tts_engine == "VoiceStudio Local Only":
        if voicestudio_client.synthesize(text, language, out_path):
            return out_path
        return default_silent_audio(text, out_path)
    return synthesize_narration_audio(
        text=text,
        language=language,
        out_path=out_path,
        voicestudio_client=voicestudio_client,
        prefer_voicestudio=True,
    )


st.title("Viral Reel & Animated Story Director")
st.caption(
    "Short stories for Instagram Reels & Shorts • Kids cartoons & viral narratives • "
    "VoiceStudio local narration & gTTS • Dynamic multi-frame character motion • Auto captions, MP4 & GIF export"
)

tabs = st.tabs([
    "1. Director Setup",
    "2. Script & Beats",
    "3. Clip Storyboard",
    "4. Character Visuals",
    "5. Render MP4 & GIF",
])

# --- STEP 1: DIRECTOR SETUP ---
with tabs[0]:
    st.subheader("Step 1 — Format, Audience, Language & Character Style")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        state.director_mode = st.selectbox(
            "Director Mode",
            options=["Autopilot Style (Local Render)", "Director Mode (Storyboard & Clip Beats)"],
            index=0 if state.director_mode.startswith("Autopilot") else 1,
        )
    with col2:
        state.audience_mode = st.selectbox(
            "Storyline Mode",
            options=["Kids & Family", "Adult Detailed Story"],
            index=0 if state.audience_mode == "Kids & Family" else 1,
        )
    with col3:
        lang_options = ["Hindi", "English", "Other"]
        lang_idx = 0 if state.language == "Hindi" else (1 if state.language == "English" else 2)
        selected_lang = st.selectbox("Narration & Script Language", options=lang_options, index=lang_idx)
        if selected_lang == "Other":
            state.language = st.text_input("Specify Language (e.g., Hinglish, Marathi, Spanish)", value=state.language)
        else:
            state.language = selected_lang
    with col4:
        state.aspect_ratio = st.selectbox(
            "Aspect Ratio (Reels/Shorts = 9:16)",
            options=["9:16", "16:9"],
            index=0 if state.aspect_ratio == "9:16" else 1,
        )

    c_fmt, c_style, c_scenes, c_frames = st.columns([2, 2, 1, 1])
    with c_fmt:
        state.reel_format = st.selectbox(
            "Reel / Story Format",
            options=list(REEL_FORMATS.keys()),
            index=list(REEL_FORMATS.keys()).index(state.reel_format) if state.reel_format in REEL_FORMATS else 0,
        )
    with c_style:
        style_keys = list(VISUAL_STYLE_PRESETS.keys())
        state.stickman_style = st.selectbox(
            "Character & Visual Style",
            options=style_keys,
            index=style_keys.index(state.stickman_style) if state.stickman_style in VISUAL_STYLE_PRESETS else 0,
        )
    with c_scenes:
        state.target_scenes = st.slider("Clips", min_value=2, max_value=8, value=state.target_scenes)
    with c_frames:
        state.frames_per_scene = st.slider("Motion Frames / Clip", min_value=1, max_value=3, value=state.frames_per_scene)

    state.burn_captions = st.checkbox("Burn subtitles/captions onto final Reel/Short video", value=state.burn_captions)
    state.character_lock = st.text_input(
        "Recurring Character Continuity Lock (Keep face, outfit & look consistent)",
        value=state.character_lock,
    )
    state.prompt = st.text_area(
        "Story Idea, Content, or Prompt (Kids cartoon, emotional reel, funny short story, etc.)",
        value=state.prompt,
        height=120,
        placeholder="Example: Ek chhota sa teddy aur shararti kutta barish mein khazana dhundhte hain, end mein funny twist...",
    )

# --- STEP 2: SCRIPT & BEATS ---
with tabs[1]:
    st.subheader(f"Step 2 — Short Story Script in {state.language} ({state.reel_format})")
    default_cap = 140 if state.audience_mode == "Kids & Family" else 240
    max_words = st.slider(
        "Target Script Word Count (Reels ideal: 80–220 words)",
        min_value=50,
        max_value=500,
        value=default_cap,
        step=10,
    )

    col_btn1, col_btn2 = st.columns([1, 1])
    with col_btn1:
        gen_script_clicked = st.button("Generate / Regenerate Story Script", type="primary")
    with col_btn2:
        gen_beats_clicked = st.button("Break Script into Scene Beats")

    if gen_script_clicked:
        if not state.prompt.strip():
            st.warning("Enter a story idea or prompt in Step 1 first.")
        else:
            with st.spinner("Writing engaging short-form story script..."):
                safe_prompt = sanitize_text(state.prompt, state.audience_mode, "an animated short story")
                fmt_rule = REEL_FORMATS.get(state.reel_format, REEL_FORMATS["Viral Twist / Emotional Short"])
                sys_prompt = (
                    f"You are a viral short-form video scriptwriter for {state.audience_mode}. "
                    f"Write a cohesive story script in {state.language} under roughly {max_words} words. "
                    f"Format rule: {fmt_rule} "
                    f"Keep character details aligned with: {state.character_lock}. "
                    "Return ONLY the spoken narration story text without stage directions or markdown headers."
                )
                usr_prompt = f"Story prompt: {safe_prompt}"
                try:
                    raw_story = client.chat_stateless(sys_prompt, usr_prompt, max_tokens=1000, temperature=0.75)
                    state.story_text = sanitize_text(raw_story, state.audience_mode, safe_prompt)
                    title_raw = client.chat_stateless(
                        f"Create a punchy short Reel/Short title in {state.language} (max 8 words, no quotes).",
                        state.story_text,
                        max_tokens=40,
                        temperature=0.7,
                    )
                    state.reel_title = title_raw.strip().strip('"')
                    cap_raw = client.chat_stateless(
                        f"Write a concise social media caption + 4 relevant hashtags in {state.language}/English.",
                        state.story_text,
                        max_tokens=120,
                        temperature=0.7,
                    )
                    state.reel_caption = cap_raw.strip()
                except Exception as exc:
                    st.error(f"Script generation failed: {exc}")

    state.reel_title = st.text_input("Reel / Short Title", value=state.reel_title)
    state.story_text = st.text_area("Story Script", value=state.story_text, height=200)
    state.reel_caption = st.text_area("Social Caption & Hashtags", value=state.reel_caption, height=80)

    if gen_beats_clicked:
        if not state.story_text.strip() and not state.prompt.strip():
            st.warning("Write or generate a story script first.")
        else:
            source_story = state.story_text.strip() or state.prompt.strip()
            with st.spinner(f"Splitting script into {state.target_scenes} animated clip beats..."):
                sys_prompt = (
                    "You are an animation storyboard director. Split the story into "
                    f"{state.target_scenes} sequential scenes for a {state.audience_mode} video. "
                    f"Keep 'narration' in {state.language}. Keep 'visual_prompt' and motion beats in clear English. "
                    "Respond ONLY with a valid JSON array of objects with keys: "
                    'id, narration, visual_prompt, beat_0_3s, beat_3_7s, beat_7_10s, duration_sec.'
                )
                usr_prompt = (
                    f"Character lock: {state.character_lock}\n"
                    f"Visual style: {state.stickman_style}\n"
                    f"Story:\n{source_story}"
                )
                try:
                    raw_json = client.chat_stateless(sys_prompt, usr_prompt, max_tokens=1600, temperature=0.6)
                    state.scenes = parse_scenes_json(
                        raw_json,
                        source_story,
                        state.target_scenes,
                        state.audience_mode,
                    )
                except Exception as exc:
                    state.scenes = parse_scenes_json(
                        "",
                        source_story,
                        state.target_scenes,
                        state.audience_mode,
                    )
                    st.info(f"Used fallback sentence split for scene beats ({exc}).")

    if state.scenes:
        st.markdown(f"**Current Scene Beats ({len(state.scenes)} clips):**")
        for sc in state.scenes:
            st.markdown(
                f"- **Clip {sc.id} ({sc.duration_sec:.1f}s):** {sc.narration}  \n"
                f"  *Beats:* `[0–3s] {sc.beat_0_3s}` • `[3–7s] {sc.beat_3_7s}` • `[7–10s] {sc.beat_7_10s}`"
            )

# --- STEP 3: CLIP STORYBOARD ---
with tabs[2]:
    st.subheader("Step 3 — Edit Clip Narration, Motion Beats & Preview VoiceStudio / TTS Audio")
    if not state.scenes:
        st.info("No scene beats yet. Generate beats in Step 2 or click below to create starter clips.")
        if st.button("Create Starter Clips from Script"):
            base_txt = state.story_text.strip() or state.prompt.strip() or "Ek chhoti si kahani."
            state.scenes = parse_scenes_json("", base_txt, state.target_scenes, state.audience_mode)
            st.rerun()
    else:
        for idx, sc in enumerate(state.scenes):
            with st.expander(f"Clip {sc.id} — {sc.duration_sec:.1f}s", expanded=(idx == 0)):
                c1, c2 = st.columns([2, 1])
                with c1:
                    sc.narration = st.text_area(
                        f"Narration ({state.language})",
                        value=sc.narration,
                        key=f"narr_{sc.id}",
                        height=75,
                    )
                    sc.visual_prompt = st.text_area(
                        "Visual Prompt (English)",
                        value=sc.visual_prompt,
                        key=f"vis_{sc.id}",
                        height=75,
                    )
                with c2:
                    sc.duration_sec = st.number_input(
                        "Clip Duration (sec)",
                        min_value=3.0,
                        max_value=15.0,
                        value=float(sc.duration_sec),
                        step=0.5,
                        key=f"dur_{sc.id}",
                    )
                    sc.beat_0_3s = st.text_input("Beat [0–3s]", value=sc.beat_0_3s, key=f"b1_{sc.id}")
                    sc.beat_3_7s = st.text_input("Beat [3–7s]", value=sc.beat_3_7s, key=f"b2_{sc.id}")
                    sc.beat_7_10s = st.text_input("Beat [7–10s]", value=sc.beat_7_10s, key=f"b3_{sc.id}")

                if st.button("Synthesize / Refresh Clip Audio", key=f"aud_btn_{sc.id}"):
                    aud_out = get_workspace_dir() / state.project_id / "assets" / f"scene_{sc.id:02d}.wav"
                    aud_out.parent.mkdir(parents=True, exist_ok=True)
                    active_tts_fn(sc.narration, state.language, aud_out)
                    sc.audio_path = str(aud_out)

                if sc.audio_path and Path(sc.audio_path).exists():
                    st.audio(sc.audio_path)

# --- STEP 4: CHARACTER VISUALS ---
with tabs[3]:
    st.subheader("Step 4 — Character Motion Frames & Visual Continuity")
    if not state.scenes:
        st.info("Create scene beats in Step 2 or Step 3 before generating character visuals.")
    else:
        if st.button("Generate Visuals for All Clips", type="primary"):
            assets_dir = get_workspace_dir() / state.project_id / "assets"
            assets_dir.mkdir(parents=True, exist_ok=True)
            num_frames = max(1, min(3, int(state.frames_per_scene)))
            with st.spinner("Generating character motion frames..."):
                for sc in state.scenes:
                    frames: List[Path] = []
                    primary = assets_dir / f"scene_{sc.id:02d}_f1.png"
                    p0 = compose_scene_prompt(state, sc, beat_index=0, total_beats=num_frames)
                    primary = generate_scene_image(p0, state.aspect_ratio, primary, sc.id * 10 + 1)
                    frames.append(primary)
                    for f_i in range(1, num_frames):
                        sub_p = assets_dir / f"scene_{sc.id:02d}_f{f_i + 1}.png"
                        sub_p = create_motion_variant_from_base(primary, sub_p, f_i)
                        frames.append(sub_p)
                    sc.image_paths = [str(p) for p in frames]
                    sc.image_path = str(frames[0])

        for sc in state.scenes:
            st.markdown(f"#### Clip {sc.id}")
            existing = [p for p in sc.image_paths if Path(p).exists()]
            if not existing and sc.image_path and Path(sc.image_path).exists():
                existing = [sc.image_path]

            if existing:
                img_cols = st.columns(len(existing))
                for col_i, img_p in enumerate(existing):
                    with img_cols[col_i]:
                        st.image(img_p, caption=f"Clip {sc.id} — Frame {col_i + 1}", use_container_width=True)
            else:
                st.caption("No frame generated yet for this clip.")

            if st.button(f"Regenerate Clip {sc.id} Frames", key=f"regen_img_{sc.id}"):
                assets_dir = get_workspace_dir() / state.project_id / "assets"
                assets_dir.mkdir(parents=True, exist_ok=True)
                num_frames = max(1, min(3, int(state.frames_per_scene)))
                primary = assets_dir / f"scene_{sc.id:02d}_f1.png"
                p0 = compose_scene_prompt(state, sc, beat_index=0, total_beats=num_frames)
                primary = generate_scene_image(p0, state.aspect_ratio, primary, sc.id * 10 + 2)
                frames = [primary]
                for f_i in range(1, num_frames):
                    sub_p = assets_dir / f"scene_{sc.id:02d}_f{f_i + 1}.png"
                    sub_p = create_motion_variant_from_base(primary, sub_p, f_i)
                    frames.append(sub_p)
                sc.image_paths = [str(p) for p in frames]
                sc.image_path = str(frames[0])
                st.rerun()

# --- STEP 5: RENDER MP4 & GIF ---
with tabs[4]:
    st.subheader("Step 5 — Render Final Reel / Story (MP4, GIF & SRT Subtitles)")
    r_col1, r_col2, r_col3 = st.columns(3)
    with r_col1:
        render_fps = st.selectbox("Output FPS", options=[15, 24, 30], index=1)
    with r_col2:
        make_gif = st.checkbox("Also export animated GIF", value=True)
    with r_col3:
        st.caption(f"Voice engine: **{state.tts_engine}**")

    if st.button("Render Final Video", type="primary"):
        if not state.scenes:
            base_txt = state.story_text.strip() or state.prompt.strip()
            if not base_txt:
                st.warning("Add a story idea or script first.")
                st.stop()
            state.scenes = parse_scenes_json("", base_txt, state.target_scenes, state.audience_mode)

        with st.spinner("Rendering narration audio, motion clips, captions, MP4, and GIF..."):
            try:
                out_mp4 = render_stickman_media(
                    state=state,
                    image_fn=generate_scene_image,
                    tts_fn=active_tts_fn,
                    fps=int(render_fps),
                    create_gif=make_gif,
                    stickman_repo_dir=stickman_repo_dir,
                )
                st.success(f"Rendered video: {out_mp4}")
            except Exception as exc:
                st.error(f"Rendering failed: {exc}")

    if state.output_video_path and Path(state.output_video_path).exists():
        st.markdown("### Final MP4 Preview")
        st.video(state.output_video_path)
        mp4_bytes = Path(state.output_video_path).read_bytes()
        st.download_button(
            label="Download MP4",
            data=mp4_bytes,
            file_name=f"{state.project_id}.mp4",
            mime="video/mp4",
        )

    if state.output_gif_path and Path(state.output_gif_path).exists():
        st.markdown("### Animated GIF Preview")
        st.image(state.output_gif_path)
        gif_bytes = Path(state.output_gif_path).read_bytes()
        st.download_button(
            label="Download GIF",
            data=gif_bytes,
            file_name=f"{state.project_id}.gif",
            mime="image/gif",
        )

    if state.output_srt_path and Path(state.output_srt_path).exists():
        st.markdown("### Captions (SRT)")
        srt_text = Path(state.output_srt_path).read_text(encoding="utf-8")
        st.download_button(
            label="Download SRT Subtitles",
            data=srt_text.encode("utf-8"),
            file_name=f"{state.project_id}.srt",
            mime="text/plain",
        )