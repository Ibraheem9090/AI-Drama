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

KIDS_STYLE_GUARDRAIL = (
    "child-friendly kids animated show style, cute expressive character, big friendly eyes, "
    "smooth rounded shapes, bright warm storybook colors, soft lighting, wholesome family animation"
)

BLOCKED_KIDS_TERMS = [
    "horror", "scary", "terrifying", "nightmare", "blood", "gore",
    "violence", "violent", "weapon", "gun", "knife", "kill", "murder", "ghost", "creepy"
]

STYLE_ANCHORS: Dict[str, str] = {
    "3D Kids": "cute stylized 3D kids animation, soft global illumination, rounded shapes, vibrant colors",
    "Rural": "warm hand-painted Indian rural kids animation, golden hour sunlight, mud cottages, lush fields",
    "Anime": "vibrant family-friendly anime kids art, big expressive eyes, warm sky lighting, clean cel shading",
    "Dream Style": "ethereal painterly kids storybook illustration, soft glow, rich warm colors",
}


# ==============================================================================
# DATA MODELS
# ==============================================================================

@dataclass
class Scene:
    id: int
    narration: str
    visual_prompt: str
    duration_sec: float = 5.0
    image_path: Optional[str] = None
    audio_path: Optional[str] = None


@dataclass
class ProjectState:
    project_id: str = "kids_story_01"
    prompt: str = ""
    language: str = "Hindi"
    style_template: str = "3D Kids"
    character_sheet: str = "Cute young animated kid character with big friendly eyes, cheerful smile, and colorful outfit"
    aspect_ratio: str = "9:16"
    target_scenes: int = 4
    story_text: str = ""
    scenes: List[Scene] = field(default_factory=list)
    output_video_path: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


# ==============================================================================
# KIDS CHARACTER & ANIMATION GUARDRAILS
# ==============================================================================

def sanitize_kids_text(
    text: str,
    fallback: str = "cute friendly kids animated character in a bright sunny playroom",
) -> str:
    cleaned = (text or "").strip()
    for term in BLOCKED_KIDS_TERMS:
        cleaned = re.sub(rf"\b{re.escape(term)}\b", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,.-")
    return cleaned if cleaned else fallback


def build_locked_character_prompt(character_sheet: str) -> str:
    safe_char = sanitize_kids_text(
        character_sheet,
        fallback="cute young animated character with big expressive eyes, cheerful smile, and colorful outfit",
    )
    return f"LOCKED CHARACTER (exact same character in every scene): {safe_char}"


def compose_scene_prompt(state: ProjectState, scene: Scene) -> str:
    anchor = STYLE_ANCHORS.get(
        state.style_template,
        "cute stylized 3D kids animation, soft global illumination, rounded shapes, vibrant colors",
    )
    locked_char = build_locked_character_prompt(state.character_sheet)
    safe_scene = sanitize_kids_text(
        scene.visual_prompt,
        fallback="kids character smiling and exploring a colorful sunny garden",
    )
    return (
        f"{KIDS_STYLE_GUARDRAIL}. "
        f"{anchor}. "
        f"{locked_char}. "
        f"Scene action: {safe_scene}. "
        f"Keep character design, face, hair, and outfit 100% consistent."
    )


# ==============================================================================
# STATELESS NVIDIA NIM CLIENT (FRESH CONTEXT PER STEP)
# ==============================================================================

class StatelessNvidiaClient:
    """
    Sends single-turn requests to NVIDIA NIM with bounded context so each
    step stays isolated and never accumulates prior turns or raw drafts.
    """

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
        max_tokens: int = 1024,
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
# PIPELINE HELPERS (IMAGES + HINDI/ENGLISH VOICE + FFMPEG VIDEO)
# ==============================================================================

def get_workspace_dir() -> Path:
    base = Path(tempfile.gettempdir()) / "animated_story_studio"
    base.mkdir(parents=True, exist_ok=True)
    return base


def parse_scenes_json(raw_text: str, story_text: str, target_scenes: int) -> List[Scene]:
    cleaned = re.sub(r"```(?:json)?|```", "", raw_text).strip()
    match = re.search(r"\[.*\]", cleaned, re.DOTALL)
    if not match:
        sentences = [s.strip() for s in re.split(r"[.!?।]+", story_text) if s.strip()]
        return [
            Scene(
                id=i,
                narration=sanitize_kids_text(sent, fallback="Let's go on a fun adventure!"),
                visual_prompt=f"Cute kids animated character in scene {i}, bright colorful background",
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
                narration=sanitize_kids_text(
                    str(item.get("narration", "")),
                    fallback="Let's go on a fun adventure!",
                ),
                visual_prompt=sanitize_kids_text(
                    str(item.get("visual_prompt", "")),
                    fallback="Cute kids animated character smiling in a bright colorful scene",
                ),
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


def render_video_ffmpeg(
    state: ProjectState,
    image_fn: Callable[[str, str, Path], Path] = generate_scene_image,
    tts_fn: Callable[[str, str, Path], Path] = synthesize_narration_audio,
    fps: int = 24,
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
        total_frames = max(1, int(clip_dur * fps))
        clip_file = assets_dir / f"clip_{scene.id:02d}.mp4"

        vf_filter = (
            f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black,"
            f"zoompan=z='min(zoom+0.0008,1.12)':d={total_frames}:s={width}x{height}:fps={fps},"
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
    return final_video


# ==============================================================================
# STREAMLIT APP
# ==============================================================================

st.set_page_config(page_title="Kids Animated Story Studio", layout="wide")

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

client = StatelessNvidiaClient(api_key=api_key, model=model_name, enable_thinking=False)

st.title("5-Step Kids Animated Story Studio")
st.caption("Context-isolated pipeline • Kids animation & locked character guardrail • Hindi & English ready")

tabs = st.tabs([
    "1. Prompt & Setup",
    "2. Story Draft",
    "3. Scene Editor",
    "4. Scene Images",
    "5. Video Render",
])

# --- STEP 1: PROMPT & SETUP ---
with tabs[0]:
    st.subheader("Step 1 — Kids Story Prompt, Character Lock & Style")
    col1, col2, col3 = st.columns(3)
    with col1:
        state.language = st.selectbox(
            "Story & Narration Language",
            options=["Hindi", "English", "Other"],
            index=0 if state.language == "Hindi" else (1 if state.language == "English" else 2),
        )
        if state.language == "Other":
            state.language = st.text_input("Specify Language", value="Hindi")
    with col2:
        state.style_template = st.selectbox(
            "Kids Visual Template",
            options=list(STYLE_ANCHORS.keys()),
            index=(
                list(STYLE_ANCHORS.keys()).index(state.style_template)
                if state.style_template in STYLE_ANCHORS
                else 0
            ),
        )
    with col3:
        state.aspect_ratio = st.selectbox(
            "Aspect Ratio",
            options=["9:16", "16:9"],
            index=0 if state.aspect_ratio == "9:16" else 1,
        )

    state.target_scenes = st.slider("Number of Scenes", min_value=2, max_value=8, value=state.target_scenes)
    state.character_sheet = st.text_input(
        "Locked Kids Character Bible (kept consistent across all scenes)",
        value=state.character_sheet,
        help="Example: Chiku, a cute 7-year-old boy with curly black hair, big bright eyes, yellow t-shirt, and blue shorts",
    )
    state.prompt = st.text_area(
        "Enter your kids story prompt (in any language)",
        value=state.prompt,
        height=120,
        placeholder="उदाहरण: एक छोटे बच्चे को बगीचे में एक प्यारा सा बोलता हुआ तोता मिलता है...",
    )

# --- STEP 2: STORY IN TARGET LANGUAGE ---
with tabs[1]:
    st.subheader(f"Step 2 — Kids Story in {state.language}")
    max_words = st.slider("Target Story Word Count Cap", min_value=80, max_value=350, value=160, step=20)

    if st.button("Generate / Regenerate Story", type="primary"):
        if not state.prompt.strip():
            st.warning("Please enter a story prompt in Step 1 first.")
        else:
            with st.spinner("Generating child-friendly story..."):
                safe_prompt = sanitize_kids_text(state.prompt, fallback="a happy kids adventure")
                safe_char = build_locked_character_prompt(state.character_sheet)
                sys_prompt = (
                    f"You are a kids animated story writer. Write a short, wholesome, child-friendly story strictly in {state.language}. "
                    f"Keep it under {max_words} words with a clear beginning, middle, and ending. "
                    "Never include scary, violent, or dark themes. Output ONLY the story text."
                )
                story_out = client.chat_stateless(
                    system_prompt=sys_prompt,
                    user_prompt=f"{safe_char}\nPrompt: {safe_prompt}",
                    max_tokens=900,
                    temperature=0.7,
                )
                state.story_text = sanitize_kids_text(story_out, fallback=story_out)

    state.story_text = st.text_area(
        "Edit Story Before Scene Breakdown",
        value=state.story_text,
        height=240,
    )

# --- STEP 3: SCENE BREAKDOWN & SCENE EDITOR ---
with tabs[2]:
    st.subheader("Step 3 — Scene Breakdown & Manual Scene Editor")

    if st.button("Build / Rebuild Scenes from Story", type="primary"):
        if not state.story_text.strip():
            st.warning("Generate or write a story in Step 2 first.")
        else:
            with st.spinner("Splitting story into child-friendly scenes..."):
                trimmed_story = state.story_text.strip()[:2000]
                locked_char = build_locked_character_prompt(state.character_sheet)
                sys_prompt = (
                    "Convert the story into a JSON array of child-friendly kids animation scenes. "
                    "Each scene object must have: "
                    '"id" (integer starting at 1), '
                    f'"narration" (short friendly spoken line in {state.language}), '
                    '"visual_prompt" (concise visual description in English for a kids animated character, keeping the main character identical across scenes), '
                    '"duration_sec" (number between 3 and 8). '
                    "Avoid any scary or violent elements. Return ONLY valid JSON."
                )
                raw_json = client.chat_stateless(
                    system_prompt=sys_prompt,
                    user_prompt=f"{locked_char}\nCreate {state.target_scenes} scenes:\n{trimmed_story}",
                    max_tokens=1200,
                    temperature=0.4,
                )
                state.scenes = parse_scenes_json(raw_json, trimmed_story, state.target_scenes)

    if not state.scenes:
        st.info("No scenes yet. Click **Build / Rebuild Scenes from Story** above.")
    else:
        for idx, scene in enumerate(state.scenes):
            with st.expander(f"Scene {scene.id} ({scene.duration_sec:.1f}s)", expanded=True):
                c1, c2 = st.columns([2, 2])
                with c1:
                    new_narration = st.text_area(
                        f"Narration ({state.language})",
                        value=scene.narration,
                        key=f"narration_{scene.id}_{idx}",
                        height=90,
                    )
                with c2:
                    new_visual = st.text_area(
                        "Visual Prompt (English)",
                        value=scene.visual_prompt,
                        key=f"visual_{scene.id}_{idx}",
                        height=90,
                    )
                new_dur = st.number_input(
                    "Duration (sec)",
                    min_value=2.0,
                    max_value=15.0,
                    value=float(scene.duration_sec),
                    step=0.5,
                    key=f"dur_{scene.id}_{idx}",
                )

                if new_narration != scene.narration:
                    scene.narration = new_narration
                    scene.audio_path = None
                if new_visual != scene.visual_prompt:
                    scene.visual_prompt = new_visual
                    scene.image_path = None
                scene.duration_sec = float(new_dur)

# --- STEP 4: PER-SCENE IMAGES ---
with tabs[3]:
    st.subheader("Step 4 — Scene-by-Scene Kids Character Image Generation")
    st.caption(
        "Enforces Kids Animation Guardrail + Locked Character Bible + Scene Action on every image."
    )

    if not state.scenes:
        st.info("Create scenes in Step 3 first.")
    else:
        if st.button("Generate All Scene Images", type="primary"):
            assets_dir = get_workspace_dir() / state.project_id / "assets"
            assets_dir.mkdir(parents=True, exist_ok=True)
            with st.spinner("Generating kids character scene images..."):
                for scene in state.scenes:
                    composed = compose_scene_prompt(state, scene)
                    out_img = assets_dir / f"scene_{scene.id:02d}.png"
                    scene.image_path = str(generate_scene_image(composed, state.aspect_ratio, out_img))

        img_cols = st.columns(2)
        for i, scene in enumerate(state.scenes):
            with img_cols[i % 2]:
                st.markdown(f"**Scene {scene.id}**")
                if scene.image_path and Path(scene.image_path).exists():
                    st.image(scene.image_path, use_container_width=True)
                else:
                    st.caption("Image not generated yet.")

                if st.button(f"Regenerate Scene {scene.id} Image", key=f"regen_img_{scene.id}"):
                    assets_dir = get_workspace_dir() / state.project_id / "assets"
                    assets_dir.mkdir(parents=True, exist_ok=True)
                    with st.spinner(f"Regenerating Scene {scene.id} image..."):
                        composed = compose_scene_prompt(state, scene)
                        out_img = assets_dir / f"scene_{scene.id:02d}.png"
                        scene.image_path = str(generate_scene_image(composed, state.aspect_ratio, out_img))
                    st.rerun()

# --- STEP 5: SHORT VIDEO RENDER ---
with tabs[4]:
    st.subheader("Step 5 — Render Kids Animated Video with Narration Audio")
    st.caption(
        "Synthesizes Hindi/English narration audio per scene, animates scene images via `ffmpeg`, "
        "and stitches the final MP4 video."
    )

    if not state.scenes:
        st.info("Create and review scenes in Step 3 first.")
    else:
        if st.button("Render MP4 Video", type="primary"):
            try:
                with st.spinner("Generating voiceover audio, rendering scene clips, and stitching MP4..."):
                    video_file = render_video_ffmpeg(state)
                st.success("Kids animated video and narration audio rendered successfully.")
            except subprocess.CalledProcessError:
                st.error(
                    "FFmpeg failed while rendering. Confirm `ffmpeg` is installed "
                    "(via `packages.txt` on Streamlit Cloud)."
                )

        if state.output_video_path and Path(state.output_video_path).exists():
            st.video(state.output_video_path)
            with open(state.output_video_path, "rb") as vf:
                st.download_button(
                    label="Download Final MP4",
                    data=vf.read(),
                    file_name=f"{state.project_id}.mp4",
                    mime="video/mp4",
                )