import contextlib
import csv
import io
import json
import math
import os
import re
import subprocess
import tempfile
import urllib.parse
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import requests
import streamlit as st
from gtts import gTTS
from PIL import Image, ImageDraw

NVIDIA_CHAT_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
DEFAULT_NVIDIA_MODEL = "nvidia/nemotron-3-ultra-550b-a55b"
SYNCTOON_REPO_URL = "https://github.com/Automate-Animation/synctoon.git"

EXPRESSIVE_CARTOON_ANCHOR = (
    "stylized 3D and illustrated cartoon character style with large expressive eyes, "
    "smooth rounded proportions, warm soft lighting, clean expressive facial features, "
    "and lively animated character appeal"
)

BLOCKED_HARMFUL_TERMS = [
    "gore", "bloodbath", "dismember", "non-consensual", "self-harm", "suicide"
]

STYLE_ANCHORS: Dict[str, str] = {
    "Expressive 3D Cartoon": "stylized 3D cartoon animation, large expressive eyes, smooth rounded shapes, warm soft studio lighting",
    "Illustrated Storybook Cartoon": "expressive illustrated cartoon art, big expressive eyes, smooth rounded characters, warm soft shading",
    "Rural Cartoon": "warm hand-painted Indian rural cartoon animation, expressive characters, golden hour sunlight, mud cottages, lush fields",
    "Anime Cartoon": "expressive family-friendly anime cartoon style, large expressive eyes, warm sky lighting, clean cel shading",
}

VISEMES = ["closed", "A_E", "O", "M_B_P", "F_V", "L_TH"]


# ==============================================================================
# DATA MODELS
# ==============================================================================

@dataclass
class Scene:
    id: int
    narration: str
    visual_prompt: str
    motion_cue: str = "expressive lip sync while speaking, head tilt, and gentle gesture"
    emotion: str = "happy"
    gesture: str = "explain"
    zoom: str = "medium"
    duration_sec: float = 5.0
    image_path: Optional[str] = None
    audio_path: Optional[str] = None
    frames_csv_path: Optional[str] = None


@dataclass
class ProjectState:
    project_id: str = "cartoon_story_01"
    audience_mode: str = "Kids & Family"
    prompt: str = ""
    language: str = "Hindi"
    style_template: str = "Expressive 3D Cartoon"
    character_sheet: str = (
        "Expressive cartoon character with large eyes, rounded features, consistent outfit, "
        "clear mouth expressions for lip sync, and warm soft lighting"
    )
    aspect_ratio: str = "9:16"
    target_scenes: int = 4
    story_text: str = ""
    scenes: List[Scene] = field(default_factory=list)
    output_video_path: Optional[str] = None
    output_gif_path: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


# ==============================================================================
# CARTOON STYLE & CHARACTER GUARDRAILS
# ==============================================================================

def sanitize_story_text(text: str, audience_mode: str, fallback: str) -> str:
    cleaned = (text or "").strip()
    for term in BLOCKED_HARMFUL_TERMS:
        cleaned = re.sub(rf"\b{re.escape(term)}\b", "", cleaned, flags=re.IGNORECASE)
    if audience_mode == "Kids & Family":
        for term in ["horror", "scary", "nightmare", "violent", "weapon", "gun", "knife"]:
            cleaned = re.sub(rf"\b{re.escape(term)}\b", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,.-")
    return cleaned if cleaned else fallback


def build_locked_character_prompt(character_sheet: str) -> str:
    safe_char = sanitize_story_text(
        character_sheet,
        audience_mode="Kids & Family",
        fallback="expressive cartoon character with large eyes, rounded features, and consistent outfit",
    )
    return f"LOCKED CARTOON CHARACTER (exact same character design across every scene): {safe_char}"


def compose_scene_prompt(state: ProjectState, scene: Scene) -> str:
    anchor = STYLE_ANCHORS.get(state.style_template, EXPRESSIVE_CARTOON_ANCHOR)
    locked_char = build_locked_character_prompt(state.character_sheet)
    safe_scene = sanitize_story_text(
        scene.visual_prompt,
        audience_mode=state.audience_mode,
        fallback="cartoon character speaking expressively in a well-lit scene",
    )
    motion_note = sanitize_story_text(
        scene.motion_cue,
        audience_mode=state.audience_mode,
        fallback="expressive lip sync, lively character motion, and warm shading",
    )
    tone_note = (
        "whimsical kids-friendly cartoon tone"
        if state.audience_mode == "Kids & Family"
        else "rich dramatic and emotional storytelling rendered in the same expressive cartoon character style"
    )
    return (
        f"{EXPRESSIVE_CARTOON_ANCHOR}. "
        f"{anchor}. "
        f"{tone_note}. "
        f"{locked_char}. "
        f"Scene action: {safe_scene}. "
        f"Emotion: {scene.emotion}. Gesture: {scene.gesture}. "
        f"Animation & lip-sync cue: {motion_note}. "
        f"Keep character face, eyes, hair, and outfit 100% consistent."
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
# PIPELINE HELPERS + SYNCTOON INTEGRATION
# ==============================================================================

def get_workspace_dir() -> Path:
    base = Path(tempfile.gettempdir()) / "animated_story_studio"
    base.mkdir(parents=True, exist_ok=True)
    return base


def parse_scenes_json(
    raw_text: str,
    story_text: str,
    target_scenes: int,
    audience_mode: str,
) -> List[Scene]:
    cleaned = re.sub(r"```(?:json)?|```", "", raw_text).strip()
    match = re.search(r"\[.*\]", cleaned, re.DOTALL)
    if not match:
        sentences = [s.strip() for s in re.split(r"[.!?।]+", story_text) if s.strip()]
        return [
            Scene(
                id=i,
                narration=sanitize_story_text(sent, audience_mode, "Let's continue the story."),
                visual_prompt=f"Expressive cartoon character in scene {i}, warm soft lighting",
                motion_cue="expressive lip sync while speaking, gentle head and arm motion",
                duration_sec=5.0,
            )
            for i, sent in enumerate(sentences[:target_scenes], start=1)
        ]

    items = json.loads(match.group(0))
    scenes: List[Scene] = []
    for idx, item in enumerate(items[:target_scenes], start=1):
        scenes.append(
            Scene(
                id=int(item.get("id", idx)),
                narration=sanitize_story_text(
                    str(item.get("narration", "")),
                    audience_mode,
                    "Let's continue the story.",
                ),
                visual_prompt=sanitize_story_text(
                    str(item.get("visual_prompt", "")),
                    audience_mode,
                    "Expressive cartoon character in a detailed animated scene",
                ),
                motion_cue=sanitize_story_text(
                    str(item.get("motion_cue", "")),
                    audience_mode,
                    "expressive lip sync while speaking, natural body and facial animation",
                ),
                emotion=str(item.get("emotion", "happy")).strip() or "happy",
                gesture=str(item.get("gesture", "explain")).strip() or "explain",
                zoom=str(item.get("zoom", "medium")).strip() or "medium",
                duration_sec=max(2.0, min(15.0, float(item.get("duration_sec", 5.0)))),
            )
        )
    return scenes


def default_placeholder_image(prompt: str, aspect_ratio: str, out_path: Path) -> Path:
    width, height = (720, 1280) if aspect_ratio == "9:16" else (1280, 720)
    img = Image.new("RGB", (width, height), color=(28, 37, 62))
    draw = ImageDraw.Draw(img)
    draw.rectangle([24, 24, width - 24, height - 24], outline=(120, 160, 255), width=3)
    wrapped = "\n".join(prompt[i : i + 42] for i in range(0, min(len(prompt), 252), 42))
    draw.text((48, 56), wrapped, fill=(242, 245, 255))
    img.save(out_path)
    return out_path


def generate_scene_image(prompt: str, aspect_ratio: str, out_path: Path) -> Path:
    width, height = (720, 1280) if aspect_ratio == "9:16" else (1280, 720)
    encoded_prompt = urllib.parse.quote(prompt[:500])
    url = f"https://image.pollinations.ai/prompt/{encoded_prompt}?width={width}&height={height}&nologo=true"

    try:
        resp = requests.get(url, timeout=90)
        resp.raise_for_status()
        img = Image.open(io.BytesIO(resp.content)).convert("RGB")
        img = img.resize((width, height), Image.Resampling.LANCZOS)
        img.save(out_path)
        return out_path
    except Exception:
        return default_placeholder_image(prompt, aspect_ratio, out_path)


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


def synthesize_narration_audio(text: str, language: str, out_path: Path) -> Path:
    clean_text = (text or "").strip()
    if not clean_text:
        return default_silent_audio("scene", out_path)

    lang_code = "hi" if language.strip().lower().startswith("hin") else "en"
    mp3_temp = out_path.with_suffix(".mp3")

    try:
        tts = gTTS(text=clean_text, lang=lang_code, slow=False)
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
        if mp3_temp.exists():
            mp3_temp.unlink()
        return out_path
    except Exception:
        if mp3_temp.exists():
            mp3_temp.unlink()
        return default_silent_audio(clean_text, out_path)


def get_audio_duration(wav_path: Path) -> float:
    with contextlib.closing(wave.open(str(wav_path), "rb")) as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        if rate <= 0:
            return 3.0
        return float(frames / rate)


def build_synctoon_frame_plan(scene: Scene, fps: int = 24) -> Path:
    """
    Writes a synctoon-style per-frame animation table (video_frames_info.csv)
    mapping frames to emotion, gesture, zoom, and mouth viseme cues.
    """
    out_csv = Path(scene.image_path).with_name(f"scene_{scene.id:02d}_frames.csv") if scene.image_path else (
        get_workspace_dir() / f"scene_{scene.id:02d}_frames.csv"
    )
    total_frames = max(1, int(scene.duration_sec * fps))
    words = [w for w in re.split(r"\s+", scene.narration.strip()) if w]

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "time_sec", "emotion", "gesture", "zoom", "viseme", "word"])
        for frame_idx in range(total_frames):
            t_sec = round(frame_idx / fps, 3)
            if words:
                w_idx = min(len(words) - 1, int((frame_idx / total_frames) * len(words)))
                word = words[w_idx]
                viseme = VISEMES[(frame_idx // 3) % len(VISEMES)]
            else:
                word = ""
                viseme = "closed"
            writer.writerow([frame_idx, t_sec, scene.emotion, scene.gesture, scene.zoom, viseme, word])

    scene.frames_csv_path = str(out_csv)
    return out_csv


def try_run_synctoon_cli(
    synctoon_dir: Path,
    script_file: Path,
    audio_file: Path,
    out_dir: Path,
    fps: int = 24,
) -> Optional[Path]:
    """
    Runs Automate-Animation/synctoon's create_animation.py from core/ if present.
    Returns the rendered video path if successful, or None to fall back.
    """
    core_dir = synctoon_dir / "core"
    entry = core_dir / "create_animation.py"
    if not entry.exists():
        return None

    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "python",
        "create_animation.py",
        "--script",
        str(script_file.resolve()),
        "--audio",
        str(audio_file.resolve()),
        "--out-dir",
        str(out_dir.resolve()),
        "--fps",
        str(fps),
    ]
    try:
        subprocess.run(cmd, cwd=str(core_dir), check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        mp4_candidates = sorted(out_dir.glob("*.mp4"))
        return mp4_candidates[0] if mp4_candidates else None
    except subprocess.CalledProcessError:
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


def render_video_ffmpeg(
    state: ProjectState,
    image_fn: Callable[[str, str, Path], Path] = generate_scene_image,
    tts_fn: Callable[[str, str, Path], Path] = synthesize_narration_audio,
    fps: int = 24,
    create_gif: bool = True,
    synctoon_dir: Optional[Path] = None,
) -> Path:
    proj_dir = get_workspace_dir() / state.project_id
    assets_dir = proj_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    width, height = (720, 1280) if state.aspect_ratio == "9:16" else (1280, 720)
    clip_paths: List[Path] = []

    for scene in state.scenes:
        img_file = (
            Path(scene.image_path)
            if scene.image_path
            else (assets_dir / f"scene_{scene.id:02d}.png")
        )
        if not img_file.exists():
            composed = compose_scene_prompt(state, scene)
            img_file = image_fn(composed, state.aspect_ratio, img_file)
            scene.image_path = str(img_file)

        audio_file = (
            Path(scene.audio_path)
            if scene.audio_path
            else (assets_dir / f"scene_{scene.id:02d}.wav")
        )
        if not audio_file.exists():
            audio_file = tts_fn(scene.narration, state.language, audio_file)
            scene.audio_path = str(audio_file)

        audio_dur = get_audio_duration(audio_file)
        clip_dur = max(scene.duration_sec, audio_dur + 0.3)
        scene.duration_sec = clip_dur
        build_synctoon_frame_plan(scene, fps=fps)

        clip_file = assets_dir / f"clip_{scene.id:02d}.mp4"
        synctoon_clip: Optional[Path] = None

        if synctoon_dir and synctoon_dir.exists():
            script_txt = assets_dir / f"scene_{scene.id:02d}_script.txt"
            script_txt.write_text(scene.narration, encoding="utf-8")
            synctoon_clip = try_run_synctoon_cli(
                synctoon_dir=synctoon_dir,
                script_file=script_txt,
                audio_file=audio_file,
                out_dir=assets_dir / f"synctoon_scene_{scene.id:02d}",
                fps=fps,
            )

        if synctoon_clip and synctoon_clip.exists():
            clip_file = synctoon_clip
        else:
            total_frames = max(1, int(clip_dur * fps))
            # Speech-cadence motion & gentle zoom/pan driven by scene cues
            amp_z = 0.06 if scene.zoom in ("in", "close") else 0.04
            vf_filter = (
                f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
                f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black,"
                f"zoompan=z='1.04+{amp_z}*abs(sin(on*0.22))':"
                f"x='(iw-iw/zoom)/2 + (iw*0.015)*sin(on*0.28)':"
                f"y='(ih-ih/zoom)/2 + (ih*0.012)*abs(sin(on*0.35))':"
                f"d={total_frames}:s={width}x{height}:fps={fps},"
                f"format=yuv420p"
            )
            cmd = [
                "ffmpeg",
                "-y",
                "-loop",
                "1",
                "-i",
                str(img_file),
                "-i",
                str(audio_file),
                "-vf",
                vf_filter,
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-t",
                f"{clip_dur:.2f}",
                "-shortest",
                str(clip_file),
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        clip_paths.append(clip_file)

    concat_list = assets_dir / "clips.txt"
    with open(concat_list, "w", encoding="utf-8") as f:
        for c in clip_paths:
            f.write(f"file '{c.resolve()}'\n")

    final_video = proj_dir / "final_story.mp4"
    concat_cmd = [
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
        str(final_video),
    ]
    subprocess.run(concat_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    state.output_video_path = str(final_video)

    if create_gif:
        gif_out = proj_dir / "final_story.gif"
        export_animated_gif(final_video, gif_out, width=480 if state.aspect_ratio == "9:16" else 640)
        state.output_gif_path = str(gif_out)

    return final_video


# ==============================================================================
# STREAMLIT APP
# ==============================================================================

st.set_page_config(page_title="Expressive Cartoon Story Studio", layout="wide")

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
    synctoon_path_str = st.text_input(
        "synctoon Repo Path (optional)",
        value="./synctoon",
        help=f"Clone {SYNCTOON_REPO_URL} here to invoke create_animation.py directly.",
    )

client = StatelessNvidiaClient(api_key=api_key, model=model_name, enable_thinking=False)
synctoon_dir = Path(synctoon_path_str).expanduser() if synctoon_path_str.strip() else None

st.title("5-Step Expressive Cartoon Story Studio")
st.caption(
    "Context-isolated pipeline • Expressive cartoon characters (Kids & Adult stories) • "
    "synctoon frame/viseme cues, voiceover, MP4 & animated GIF"
)

tabs = st.tabs([
    "1. Prompt & Setup",
    "2. Story Draft",
    "3. Scene Editor",
    "4. Scene Images & Cues",
    "5. Video & GIF Render",
])

# --- STEP 1: PROMPT & SETUP ---
with tabs[0]:
    st.subheader("Step 1 — Storyline Mode, Language, Cartoon Style & Character Lock")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        state.audience_mode = st.selectbox(
            "Storyline Depth",
            options=["Kids & Family", "Adult Detailed Story"],
            index=0 if state.audience_mode == "Kids & Family" else 1,
        )
    with col2:
        state.language = st.selectbox(
            "Story & Narration Language",
            options=["Hindi", "English", "Other"],
            index=0 if state.language == "Hindi" else (1 if state.language == "English" else 2),
        )
        if state.language == "Other":
            state.language = st.text_input("Specify Language", value="Hindi")
    with col3:
        state.style_template = st.selectbox(
            "Cartoon Visual Template",
            options=list(STYLE_ANCHORS.keys()),
            index=(
                list(STYLE_ANCHORS.keys()).index(state.style_template)
                if state.style_template in STYLE_ANCHORS
                else 0
            ),
        )
    with col4:
        state.aspect_ratio = st.selectbox(
            "Aspect Ratio",
            options=["9:16", "16:9"],
            index=0 if state.aspect_ratio == "9:16" else 1,
        )

    state.target_scenes = st.slider("Number of Scenes", min_value=2, max_value=8, value=state.target_scenes)
    state.character_sheet = st.text_input(
        "Locked Cartoon Character Bible (consistent across every scene)",
        value=state.character_sheet,
    )
    state.prompt = st.text_area(
        "Enter your story prompt (kids or detailed adult storyline, in any language)",
        value=state.prompt,
        height=120,
    )

# --- STEP 2: STORY IN TARGET LANGUAGE ---
with tabs[1]:
    st.subheader(f"Step 2 — Story in {state.language} ({state.audience_mode})")
    default_cap = 160 if state.audience_mode == "Kids & Family" else 320
    max_words = st.slider("Target Story Word Count Cap", min_value=80, max_value=500, value=default_cap, step=20)

    if st.button("Generate / Regenerate Story", type="primary"):
        if not state.prompt.strip():
            st.warning("Please enter a story prompt in Step 1 first.")
        else:
            with st.spinner("Generating cartoon story with stateless context..."):
                safe_prompt = sanitize_story_text(state.prompt, state.audience_mode, "an expressive cartoon adventure")
                locked_char = build_locked_character_prompt(state.character_sheet)
                depth_rule = (
                    "Write a short, wholesome, child-friendly story with a clear beginning, middle, and ending."
                    if state.audience_mode == "Kids & Family"
                    else "Write a rich, detailed, character-driven storyline with clear emotional beats, dialogue/narration flow, and a strong resolution, while keeping it in a stylized cartoon character world."
                )
                sys_prompt = (
                    f"You are a cartoon scriptwriter. {depth_rule} "
                    f"Write strictly in {state.language} and keep it under {max_words} words. "
                    "Output ONLY the story text."
                )
                story_out = client.chat_stateless(
                    system_prompt=sys_prompt,
                    user_prompt=f"{locked_char}\nPrompt: {safe_prompt}",
                    max_tokens=1400,
                    temperature=0.7,
                )
                state.story_text = sanitize_story_text(story_out, state.audience_mode, story_out)

    state.story_text = st.text_area(
        "Edit Story Before Scene Breakdown",
        value=state.story_text,
        height=240,
    )

# --- STEP 3: SCENE BREAKDOWN & SCENE EDITOR ---
with tabs[2]:
    st.subheader("Step 3 — Scene Breakdown, Emotion/Gesture & Lip-Sync Cues")

    if st.button("Build / Rebuild Scenes from Story", type="primary"):
        if not state.story_text.strip():
            st.warning("Generate or write a story in Step 2 first.")
        else:
            with st.spinner("Splitting story into animated cartoon scenes..."):
                trimmed_story = state.story_text.strip()[:2500]
                locked_char = build_locked_character_prompt(state.character_sheet)
                sys_prompt = (
                    "Convert the story into a JSON array of animated cartoon scenes. "
                    "Each scene object must have: "
                    '"id" (integer starting at 1), '
                    f'"narration" (spoken dialogue/narration line in {state.language} for lip sync and voiceover), '
                    '"visual_prompt" (concise visual scene description in English using expressive large-eyed cartoon characters), '
                    '"motion_cue" (character movement and mouth lip-sync cue in English), '
                    '"emotion" (one of happy, curious, excited, thoughtful, surprised), '
                    '"gesture" (one of explain, wave, point, nod, celebrate), '
                    '"zoom" (one of medium, in, wide), '
                    '"duration_sec" (number between 3 and 8). '
                    "Return ONLY valid JSON."
                )
                raw_json = client.chat_stateless(
                    system_prompt=sys_prompt,
                    user_prompt=f"{locked_char}\nCreate {state.target_scenes} scenes:\n{trimmed_story}",
                    max_tokens=1500,
                    temperature=0.4,
                )
                state.scenes = parse_scenes_json(raw_json, trimmed_story, state.target_scenes, state.audience_mode)

    if not state.scenes:
        st.info("No scenes yet. Click **Build / Rebuild Scenes from Story** above.")
    else:
        for idx, scene in enumerate(state.scenes):
            with st.expander(f"Scene {scene.id} ({scene.duration_sec:.1f}s • {scene.emotion})", expanded=True):
                c1, c2 = st.columns([2, 2])
                with c1:
                    new_narration = st.text_area(
                        f"Narration / Dialogue for Lip Sync ({state.language})",
                        value=scene.narration,
                        key=f"narration_{scene.id}_{idx}",
                        height=80,
                    )
                    new_motion = st.text_input(
                        "Movement & Lip-Sync Cue (English)",
                        value=scene.motion_cue,
                        key=f"motion_{scene.id}_{idx}",
                    )
                with c2:
                    new_visual = st.text_area(
                        "Visual Prompt (English)",
                        value=scene.visual_prompt,
                        key=f"visual_{scene.id}_{idx}",
                        height=80,
                    )
                    m1, m2, m3 = st.columns(3)
                    with m1:
                        new_emotion = st.text_input("Emotion", value=scene.emotion, key=f"emo_{scene.id}_{idx}")
                    with m2:
                        new_gesture = st.text_input("Gesture", value=scene.gesture, key=f"ges_{scene.id}_{idx}")
                    with m3:
                        new_dur = st.number_input(
                            "Duration (s)",
                            min_value=2.0,
                            max_value=15.0,
                            value=float(scene.duration_sec),
                            step=0.5,
                            key=f"dur_{scene.id}_{idx}",
                        )

                if new_narration != scene.narration:
                    scene.narration = new_narration
                    scene.audio_path = None
                if (
                    new_visual != scene.visual_prompt
                    or new_motion != scene.motion_cue
                    or new_emotion != scene.emotion
                    or new_gesture != scene.gesture
                ):
                    scene.visual_prompt = new_visual
                    scene.motion_cue = new_motion
                    scene.emotion = new_emotion
                    scene.gesture = new_gesture
                    scene.image_path = None
                scene.duration_sec = float(new_dur)

# --- STEP 4: PER-SCENE IMAGES & SYNCTOON FRAME CUES ---
with tabs[3]:
    st.subheader("Step 4 — Scene Images & synctoon Frame/Viseme Cues")
    st.caption(
        "Generates expressive cartoon character visuals and builds per-frame animation/viseme schedules."
    )

    if not state.scenes:
        st.info("Create scenes in Step 3 first.")
    else:
        if st.button("Generate All Scene Images & Frame Plans", type="primary"):
            assets_dir = get_workspace_dir() / state.project_id / "assets"
            assets_dir.mkdir(parents=True, exist_ok=True)
            with st.spinner("Generating scene images and synctoon frame tables..."):
                for scene in state.scenes:
                    composed = compose_scene_prompt(state, scene)
                    out_img = assets_dir / f"scene_{scene.id:02d}.png"
                    scene.image_path = str(generate_scene_image(composed, state.aspect_ratio, out_img))
                    build_synctoon_frame_plan(scene, fps=24)

        img_cols = st.columns(2)
        for i, scene in enumerate(state.scenes):
            with img_cols[i % 2]:
                st.markdown(f"**Scene {scene.id}**")
                if scene.image_path and Path(scene.image_path).exists():
                    st.image(scene.image_path, use_container_width=True)
                else:
                    st.caption("Image not generated yet.")

                if scene.frames_csv_path and Path(scene.frames_csv_path).exists():
                    st.caption(f"Frame/viseme plan ready: `{Path(scene.frames_csv_path).name}`")

                if st.button(f"Regenerate Scene {scene.id} Image", key=f"regen_img_{scene.id}"):
                    assets_dir = get_workspace_dir() / state.project_id / "assets"
                    assets_dir.mkdir(parents=True, exist_ok=True)
                    with st.spinner(f"Regenerating Scene {scene.id} image..."):
                        composed = compose_scene_prompt(state, scene)
                        out_img = assets_dir / f"scene_{scene.id:02d}.png"
                        scene.image_path = str(generate_scene_image(composed, state.aspect_ratio, out_img))
                        build_synctoon_frame_plan(scene, fps=24)
                    st.rerun()

# --- STEP 5: VIDEO & ANIMATED GIF RENDER ---
with tabs[4]:
    st.subheader("Step 5 — Render Moving Cartoon MP4 & Looping GIF (synctoon + FFmpeg)")
    st.caption(
        "Uses `Automate-Animation/synctoon` when available at the configured repo path, "
        "and pairs Hindi/English voiceover with motion & GIF export."
    )

    make_gif = st.checkbox("Also generate looping animated GIF (.gif)", value=True)

    if not state.scenes:
        st.info("Create and review scenes in Step 3 first.")
    else:
        if st.button("Render Cartoon Video & GIF", type="primary"):
            try:
                with st.spinner("Generating narration audio, animating scenes, and rendering MP4/GIF..."):
                    render_video_ffmpeg(state, create_gif=make_gif, synctoon_dir=synctoon_dir)
                st.success("Cartoon animation rendered successfully.")
            except subprocess.CalledProcessError:
                st.error(
                    "FFmpeg failed while rendering. Confirm `ffmpeg` is installed "
                    "(via `packages.txt` on Streamlit Cloud)."
                )

        if state.output_video_path and Path(state.output_video_path).exists():
            st.markdown("### Rendered MP4 Video")
            st.video(state.output_video_path)
            with open(state.output_video_path, "rb") as vf:
                st.download_button(
                    label="Download Final MP4",
                    data=vf.read(),
                    file_name=f"{state.project_id}.mp4",
                    mime="video/mp4",
                )

        if state.output_gif_path and Path(state.output_gif_path).exists():
            st.markdown("### Animated GIF")
            st.image(state.output_gif_path, use_container_width=True)
            with open(state.output_gif_path, "rb") as gf:
                st.download_button(
                    label="Download Animated GIF",
                    data=gf.read(),
                    file_name=f"{state.project_id}.gif",
                    mime="image/gif",
                )