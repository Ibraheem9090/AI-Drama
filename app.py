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
from typing import Callable, Dict, List, Optional

import requests
import streamlit as st
from gtts import gTTS
from PIL import Image, ImageDraw

NVIDIA_CHAT_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
DEFAULT_NVIDIA_MODEL = "nvidia/nemotron-3-ultra-550b-a55b"
STICKMAN_REPO_URL = "https://github.com/kaomei/stickman-video-director.git"

STICKMAN_STYLE_PRESETS: Dict[str, str] = {
    "A1 Classic Minimalist (Light)": "stickman animation, hollow-head minimalist stick figure on clean white canvas, bold black lines, up to 3 accent colors, crisp motion beats",
    "A1 Classic Minimalist (Dark)": "stickman animation, minimalist white stick figure on dark background, clean line art, high contrast, crisp motion beats",
    "A4 Cozy Storytelling": "stickman animation, expressive round white-headed stick character in warm everyday 2D environments, soft lighting, smooth transitions",
    "A6 Amber Noir": "stickman animation, hooded stick character in warm golden light and deep plum shadows, dramatic contrast, expressive story beats",
    "B1 Minimal Line Art": "stickman animation, near-white paper texture, expressive black line-art character with clear facial expressions, clean 2D animation",
    "B2 Colorful Hand-Drawn": "stickman animation, warm paper texture, soft hand-drawn colors, expressive stick character with clear actions",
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
    beat_0_3s: str = "character enters and reacts to the setup"
    beat_3_7s: str = "character performs main action or gesture"
    beat_7_10s: str = "character transitions toward next beat"
    duration_sec: float = 10.0
    image_path: Optional[str] = None
    audio_path: Optional[str] = None


@dataclass
class ProjectState:
    project_id: str = "stickman_story_01"
    director_mode: str = "Autopilot Style (Local Render)"
    audience_mode: str = "Kids & Family"
    prompt: str = ""
    language: str = "Hindi"
    stickman_style: str = "B1 Minimal Line Art"
    character_lock: str = "Recurring stickman main character with consistent head/outfit/accent color across every clip"
    aspect_ratio: str = "9:16"
    target_scenes: int = 3
    story_text: str = ""
    scenes: List[Scene] = field(default_factory=list)
    output_video_path: Optional[str] = None
    output_gif_path: Optional[str] = None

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


def compose_stickman_scene_prompt(state: ProjectState, scene: Scene) -> str:
    style_desc = STICKMAN_STYLE_PRESETS.get(
        state.stickman_style,
        STICKMAN_STYLE_PRESETS["B1 Minimal Line Art"],
    )
    safe_char = sanitize_text(
        state.character_lock,
        state.audience_mode,
        "consistent recurring stickman character",
    )
    safe_visual = sanitize_text(
        scene.visual_prompt,
        state.audience_mode,
        "stickman character in an expressive scene",
    )
    return (
        f"{style_desc}. "
        f"Character continuity lock: {safe_char}. "
        f"Scene setting & action: {safe_visual}. "
        f"Beat [0-3s]: {scene.beat_0_3s}. "
        f"Beat [3-7s]: {scene.beat_3_7s}. "
        f"Beat [7-10s]: {scene.beat_7_10s}. "
        f"Concrete character movement, no idle static pose."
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
# PIPELINE HELPERS + STICKMAN DIRECTOR BRIDGE
# ==============================================================================

def get_workspace_dir() -> Path:
    base = Path(tempfile.gettempdir()) / "stickman_story_studio"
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
                narration=sanitize_text(sent, audience_mode, "Let's continue."),
                visual_prompt=f"Stickman clip {i} with clear action and staging",
                duration_sec=10.0,
            )
            for i, sent in enumerate(sentences[:target_scenes], start=1)
        ]

    items = json.loads(match.group(0))
    scenes: List[Scene] = []
    for idx, item in enumerate(items[:target_scenes], start=1):
        scenes.append(
            Scene(
                id=int(item.get("id", idx)),
                narration=sanitize_text(
                    str(item.get("narration", "")),
                    audience_mode,
                    "Let's continue.",
                ),
                visual_prompt=sanitize_text(
                    str(item.get("visual_prompt", "")),
                    audience_mode,
                    "Stickman character acting out the scene",
                ),
                beat_0_3s=str(item.get("beat_0_3s", "character starts motion and reacts")).strip(),
                beat_3_7s=str(item.get("beat_3_7s", "main action or gesture unfolds")).strip(),
                beat_7_10s=str(item.get("beat_7_10s", "transition toward next clip")).strip(),
                duration_sec=max(3.0, min(15.0, float(item.get("duration_sec", 10.0)))),
            )
        )
    return scenes


def default_placeholder_image(prompt: str, aspect_ratio: str, out_path: Path) -> Path:
    width, height = (720, 1280) if aspect_ratio == "9:16" else (1280, 720)
    img = Image.new("RGB", (width, height), color=(245, 245, 242))
    draw = ImageDraw.Draw(img)
    draw.rectangle([24, 24, width - 24, height - 24], outline=(30, 30, 30), width=3)
    wrapped = "\n".join(prompt[i : i + 44] for i in range(0, min(len(prompt), 264), 44))
    draw.text((48, 56), wrapped, fill=(20, 20, 20))
    img.save(out_path)
    return out_path


def generate_stickman_image(prompt: str, aspect_ratio: str, out_path: Path) -> Path:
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


def render_stickman_media(
    state: ProjectState,
    image_fn: Callable[[str, str, Path], Path] = generate_stickman_image,
    tts_fn: Callable[[str, str, Path], Path] = synthesize_narration_audio,
    fps: int = 24,
    create_gif: bool = True,
    stickman_repo_dir: Optional[Path] = None,
) -> Path:
    proj_dir = get_workspace_dir() / state.project_id
    assets_dir = proj_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    # Save director brief JSON compatible with stickman-video-director workflows
    brief_path = proj_dir / "director_brief.json"
    brief_path.write_text(json.dumps(state.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    if stickman_repo_dir and stickman_repo_dir.exists():
        external_mp4 = try_run_autopilot_mjs(stickman_repo_dir, brief_path, assets_dir / "autopilot_out")
        if external_mp4 and external_mp4.exists():
            final_video = proj_dir / "final_story.mp4"
            subprocess.run(["ffmpeg", "-y", "-i", str(external_mp4), "-c", "copy", str(final_video)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            state.output_video_path = str(final_video)
            if create_gif:
                gif_out = proj_dir / "final_story.gif"
                export_animated_gif(final_video, gif_out, width=480 if state.aspect_ratio == "9:16" else 640)
                state.output_gif_path = str(gif_out)
            return final_video

    width, height = (720, 1280) if state.aspect_ratio == "9:16" else (1280, 720)
    clip_paths: List[Path] = []

    for scene in state.scenes:
        img_file = (
            Path(scene.image_path)
            if scene.image_path
            else (assets_dir / f"scene_{scene.id:02d}.png")
        )
        if not img_file.exists():
            composed = compose_stickman_scene_prompt(state, scene)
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
        total_frames = max(1, int(clip_dur * fps))
        clip_file = assets_dir / f"clip_{scene.id:02d}.mp4"

        vf_filter = (
            f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black,"
            f"zoompan=z='1.03+0.05*abs(sin(on*0.24))':"
            f"x='(iw-iw/zoom)/2 + (iw*0.02)*sin(on*0.30)':"
            f"y='(ih-ih/zoom)/2 + (ih*0.015)*abs(sin(on*0.38))':"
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

st.set_page_config(page_title="Stickman Video Director Studio", layout="wide")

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
    repo_path_str = st.text_input(
        "stickman-video-director Path (optional)",
        value="./stickman-video-director",
        help=f"Optional local clone of {STICKMAN_REPO_URL} to check scripts/autopilot.mjs.",
    )

client = StatelessNvidiaClient(api_key=api_key, model=model_name, enable_thinking=False)
stickman_repo_dir = Path(repo_path_str).expanduser() if repo_path_str.strip() else None

st.title("5-Step Stickman Video Director")
st.caption(
    "Context-isolated pipeline • Stickman style presets & [0–3s]/[3–7s]/[7–10s] beats • "
    "Hindi & English voiceover, MP4 & GIF export"
)

tabs = st.tabs([
    "1. Director Setup",
    "2. Script & Beats",
    "3. Clip Storyboard",
    "4. Stickman Visuals",
    "5. Render MP4 & GIF",
])

# --- STEP 1: DIRECTOR SETUP ---
with tabs[0]:
    st.subheader("Step 1 — Mode, Audience, Language & Stickman Style")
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
        state.language = st.selectbox(
            "Narration & Script Language",
            options=["Hindi", "English", "Other"],
            index=0 if state.language == "Hindi" else (1 if state.language == "English" else 2),
        )
        if state.language == "Other":
            state.language = st.text_input("Specify Language", value="Hindi")
    with col4:
        state.aspect_ratio = st.selectbox(
            "Aspect Ratio",
            options=["9:16", "16:9"],
            index=0 if state.aspect_ratio == "9:16" else 1,
        )

    c_style, c_scenes = st.columns([3, 1])
    with c_style:
        state.stickman_style = st.selectbox(
            "Stickman Style Preset",
            options=list(STICKMAN_STYLE_PRESETS.keys()),
            index=(
                list(STICKMAN_STYLE_PRESETS.keys()).index(state.stickman_style)
                if state.stickman_style in STICKMAN_STYLE_PRESETS
                else 0
            ),
        )
    with c_scenes:
        state.target_scenes = st.slider("Number of Clips", min_value=2, max_value=8, value=state.target_scenes)

    state.character_lock = st.text_input(
        "Recurring Stickman Character Lock",
        value=state.character_lock,
    )
    state.prompt = st.text_area(
        "Topic or Story Prompt (kids or detailed adult storyline)",
        value=state.prompt,
        height=120,
    )

# --- STEP 2: SCRIPT ---
with tabs[1]:
    st.subheader(f"Step 2 — Script in {state.language} ({state.audience_mode})")
    default_cap = 160 if state.audience_mode == "Kids & Family" else 320
    max_words = st.slider("Target Script Word Count", min_value=80, max_value=500, value=default_cap, step=20)

    if st.button("Generate / Regenerate Script", type="primary"):
        if not state.prompt.strip():
            st.warning("Enter a topic or prompt in Step 1 first.")
        else:
            with st.spinner("Writing stickman script with stateless context..."):
                safe_prompt = sanitize_text(state.prompt, state.audience_mode, "a stickman story")
                depth_rule = (
                    "Write a clear, wholesome, kid-friendly story script."
                    if state.audience_mode == "Kids & Family"
                    else "Write a detailed, engaging adult narrative script with a strong hook, turning points, and payoff."
                )
                sys_prompt = (
                    f"You are a stickman video scriptwriter. {depth_rule} "
                    f"Write strictly in {state.language} under {max_words} words. "
                    "Output ONLY the script text."
                )
                out = client.chat_stateless(
                    system_prompt=sys_prompt,
                    user_prompt=f"Character Lock: {state.character_lock}\nTopic: {safe_prompt}",
                    max_tokens=1400,
                    temperature=0.7,
                )
                state.story_text = sanitize_text(out, state.audience_mode, out)

    state.story_text = st.text_area("Edit Script", value=state.story_text, height=230)

# --- STEP 3: CLIP STORYBOARD & BEATS ---
with tabs[2]:
    st.subheader("Step 3 — Clip Storyboard & [0–3s] / [3–7s] / [7–10s] Beats")

    if st.button("Build / Rebuild Clips from Script", type="primary"):
        if not state.story_text.strip():
            st.warning("Generate or write a script in Step 2 first.")
        else:
            with st.spinner("Building stickman clip storyboard..."):
                trimmed = state.story_text.strip()[:2500]
                sys_prompt = (
                    "Convert the script into a JSON array of stickman video clips. "
                    "Each object must have: "
                    '"id" (int starting at 1), '
                    f'"narration" (spoken narration in {state.language}), '
                    '"visual_prompt" (concise stickman scene & staging in English), '
                    '"beat_0_3s" (concrete action in first 0-3s in English), '
                    '"beat_3_7s" (concrete action in 3-7s in English), '
                    '"beat_7_10s" (concrete action or transition in 7-10s in English), '
                    '"duration_sec" (number between 5 and 12). '
                    "Return ONLY valid JSON."
                )
                raw = client.chat_stateless(
                    system_prompt=sys_prompt,
                    user_prompt=f"Style: {state.stickman_style}\nCharacter: {state.character_lock}\nClips: {state.target_scenes}\nScript:\n{trimmed}",
                    max_tokens=1600,
                    temperature=0.4,
                )
                state.scenes = parse_scenes_json(raw, trimmed, state.target_scenes, state.audience_mode)

    if not state.scenes:
        st.info("No clips yet. Click **Build / Rebuild Clips from Script** above.")
    else:
        for idx, scene in enumerate(state.scenes):
            with st.expander(f"Clip {scene.id} ({scene.duration_sec:.1f}s)", expanded=True):
                c1, c2 = st.columns(2)
                with c1:
                    new_narration = st.text_area(
                        f"Narration ({state.language})",
                        value=scene.narration,
                        key=f"nar_{scene.id}_{idx}",
                        height=80,
                    )
                    new_b0 = st.text_input("Beat [0–3s] (English)", value=scene.beat_0_3s, key=f"b0_{scene.id}_{idx}")
                    new_b1 = st.text_input("Beat [3–7s] (English)", value=scene.beat_3_7s, key=f"b1_{scene.id}_{idx}")
                with c2:
                    new_visual = st.text_area(
                        "Visual Prompt (English)",
                        value=scene.visual_prompt,
                        key=f"vis_{scene.id}_{idx}",
                        height=80,
                    )
                    new_b2 = st.text_input("Beat [7–10s] (English)", value=scene.beat_7_10s, key=f"b2_{scene.id}_{idx}")
                    new_dur = st.number_input(
                        "Duration (sec)",
                        min_value=3.0,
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
                    or new_b0 != scene.beat_0_3s
                    or new_b1 != scene.beat_3_7s
                    or new_b2 != scene.beat_7_10s
                ):
                    scene.visual_prompt = new_visual
                    scene.beat_0_3s = new_b0
                    scene.beat_3_7s = new_b1
                    scene.beat_7_10s = new_b2
                    scene.image_path = None
                scene.duration_sec = float(new_dur)

# --- STEP 4: STICKMAN VISUALS ---
with tabs[3]:
    st.subheader("Step 4 — Stickman Clip Visuals")
    st.caption("Generates stickman frames using your selected style preset, character lock, and timed action beats.")

    if not state.scenes:
        st.info("Create clips in Step 3 first.")
    else:
        if st.button("Generate All Stickman Visuals", type="primary"):
            assets_dir = get_workspace_dir() / state.project_id / "assets"
            assets_dir.mkdir(parents=True, exist_ok=True)
            with st.spinner("Generating stickman visuals..."):
                for scene in state.scenes:
                    composed = compose_stickman_scene_prompt(state, scene)
                    out_img = assets_dir / f"scene_{scene.id:02d}.png"
                    scene.image_path = str(generate_stickman_image(composed, state.aspect_ratio, out_img))

        cols = st.columns(2)
        for i, scene in enumerate(state.scenes):
            with cols[i % 2]:
                st.markdown(f"**Clip {scene.id}**")
                if scene.image_path and Path(scene.image_path).exists():
                    st.image(scene.image_path, use_container_width=True)
                else:
                    st.caption("Visual not generated yet.")

                if st.button(f"Regenerate Clip {scene.id} Visual", key=f"regen_vis_{scene.id}"):
                    assets_dir = get_workspace_dir() / state.project_id / "assets"
                    assets_dir.mkdir(parents=True, exist_ok=True)
                    with st.spinner(f"Regenerating Clip {scene.id} visual..."):
                        composed = compose_stickman_scene_prompt(state, scene)
                        out_img = assets_dir / f"scene_{scene.id:02d}.png"
                        scene.image_path = str(generate_stickman_image(composed, state.aspect_ratio, out_img))
                    st.rerun()

# --- STEP 5: RENDER MP4 & GIF ---
with tabs[4]:
    st.subheader("Step 5 — Render Stickman MP4 & Animated GIF")
    st.caption("Synthesizes Hindi/English voiceover, builds `director_brief.json`, and exports MP4 + looping GIF.")

    make_gif = st.checkbox("Also generate looping animated GIF (.gif)", value=True)

    if not state.scenes:
        st.info("Create clips in Step 3 first.")
    else:
        if st.button("Render Stickman Video & GIF", type="primary"):
            try:
                with st.spinner("Rendering stickman video and GIF..."):
                    render_stickman_media(state, create_gif=make_gif, stickman_repo_dir=stickman_repo_dir)
                st.success("Stickman media rendered successfully.")
            except subprocess.CalledProcessError:
                st.error("FFmpeg failed while rendering. Ensure `ffmpeg` is installed via `packages.txt`.")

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