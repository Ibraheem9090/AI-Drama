def build_subtitle_overlay(width: int, height: int, subtitle_text: str) -> Image.Image:
    """Create a transparent RGBA subtitle bar once per scene."""
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)

    sub_font = get_font(24, bold=True)
    lines = textwrap.wrap(subtitle_text, width=34)[:3]
    line_h = 32
    box_h = len(lines) * line_h + 24
    box_top = height - box_h - 68
    box_bottom = height - 68

    odraw.rounded_rectangle(
        [24, box_top, width - 24, box_bottom],
        radius=14,
        fill=(10, 10, 15, 210),
    )

    y_text = box_top + 12
    for line in lines:
        bbox = odraw.textbbox((0, 0), line, font=sub_font)
        tw = bbox[2] - bbox[0]
        x_text = (width - tw) // 2
        for ox, oy in [(-1, -1), (1, -1), (-1, 1), (1, 1)]:
            odraw.text((x_text + ox, y_text + oy), line, fill=(0, 0, 0, 255), font=sub_font)
        odraw.text((x_text, y_text), line, fill=(255, 255, 255, 255), font=sub_font)
        y_text += line_h

    return overlay


def make_scene_renderer(base_rgb: Image.Image, subtitle_text: str, motion: str, duration: float):
    """Pre-bake subtitle layer and pre-compute zoom/pan crops for fast rendering."""
    w, h = base_rgb.size
    overlay_rgba = build_subtitle_overlay(w, h, subtitle_text)

    # Pre-render 24 smooth animation steps instead of resizing on every single frame
    steps = 24
    baked_frames = []
    for i in range(steps):
        prog = i / max(1, steps - 1)
        if motion == "zoom_out":
            scale = 1.18 - 0.18 * prog
        elif motion == "zoom_in":
            scale = 1.0 + 0.18 * prog
        else:  # pan_right with gentle zoom
            scale = 1.14

        nw, nh = int(w * scale), int(h * scale)
        resized = base_rgb.resize((nw, nh), Image.Resampling.BILINEAR)

        if motion == "pan_right":
            max_dx = max(0, nw - w)
            left = int(max_dx * prog)
            top = max(0, (nh - h) // 2)
        else:
            left = max(0, (nw - w) // 2)
            top = max(0, (nh - h) // 2)

        cropped = resized.crop((left, top, left + w, top + h)).convert("RGBA")
        composed = Image.alpha_composite(cropped, overlay_rgba).convert("RGB")
        baked_frames.append(np.array(composed))

    def get_frame(t: float) -> np.ndarray:
        prog = min(0.999, max(0.0, t / max(0.1, duration)))
        idx = min(steps - 1, int(prog * steps))
        return baked_frames[idx]

    return get_frame