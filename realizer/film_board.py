"""Local model plans the composition. The renderer draws only known primitives."""

import io
import re
from typing import Literal

from .director import complete_chat
from .film_project import Spec


class Layout(Spec):
    location: Literal["room", "street", "mountains", "shore"]
    light: Literal["day", "dusk", "night", "rain"]
    framing: Literal["wide", "medium", "close"]
    focus: Literal["left", "center", "right"]
    pose: Literal["still", "walking", "reaching"]
    prop: Literal["umbrella", "letter", "lamp", "none"]


async def compose(settings, beat, script):
    cast = {k: script.actors[k].model_dump() for k in beat.cast}
    prompt = (
        "Plan one storyboard frame. Pick the nearest available background, time of day, "
        "shot size, position and pose of the main subject. Only include a prop if visible. "
        "Return JSON only.\n"
        f"Scene: {script.scenes[beat.scene].setting}\nCast: {cast}\n"
        f"Action: {beat.action}\nLight: {beat.lighting}\n"
        f"Camera: {beat.lens_mm:g}mm, {beat.movement}"
    )
    result = await complete_chat(
        settings,
        [{"role": "user", "content": prompt}],
        schema=Layout.model_json_schema(),
    )
    layout = Layout.model_validate_json(result)
    # Keep explicit staging cues when a small model guesses a different set.
    place = script.scenes[beat.scene].setting
    if re.search(r"阁楼|室内|房间|工作室|店内|attic|indoors", place, re.IGNORECASE):
        layout.location = "room"
    elif re.search(r"街道|巷|street|alley", place, re.IGNORECASE):
        layout.location = "street"
    if re.search(r"伞|umbrella", beat.action, re.IGNORECASE):
        layout.prop = "umbrella"
    elif re.search(r"纸|信封|地图|letter|paper", beat.action, re.IGNORECASE):
        layout.prop = "letter"
    if re.search(r"夕阳|傍晚|sunset", beat.lighting, re.IGNORECASE):
        layout.light = "dusk"
    if beat.lens_mm >= 65:
        layout.framing = "close"
    elif 35 <= beat.lens_mm < 65 and layout.framing == "wide":
        layout.framing = "medium"
    if len(beat.cast) > 1 and layout.focus == "center":
        layout.focus = "left"
    return layout


def draw_board(layout: Layout, count: int) -> bytes:
    from PIL import Image, ImageDraw

    sky, glow, mid, shade, ink = {
        "day": ("#a8cfd5", "#fff5ce", "#7e9e9b", "#466568", "#1f343f"),
        "dusk": ("#efa676", "#ffe2a2", "#b86953", "#673f4e", "#261f37"),
        "night": ("#34486a", "#ffe8a0", "#243656", "#17243c", "#090f21"),
        "rain": ("#99afb9", "#ffe0a6", "#627d8c", "#384f61", "#192632"),
    }[layout.light]
    image = Image.new("RGB", (1280, 720), sky)
    d = ImageDraw.Draw(image)
    x = {"left": 400, "center": 640, "right": 880}[layout.focus]
    sun = 1000 if x <= 640 else 280
    d.ellipse((sun - 70, 100, sun + 70, 240), glow)
    if layout.location == "room":
        d.rectangle((0, 0, 1280, 720), shade)
        d.rectangle((sun - 204, 70, sun + 204, 472), glow)
        d.line((sun, 70, sun, 472), shade, 14)
        d.line((sun - 204, 260, sun + 204, 260), shade, 14)
        d.rectangle((0, 510, 1280, 720), mid)
        d.polygon(
            [(sun - 204, 510), (sun + 204, 510), (sun + 40, 720), (sun - 460, 720)], sky
        )
    elif layout.location == "street":
        d.rectangle((0, 412, 1280, 720), mid)
        for edge, sign in [(0, 1), (1280, -1)]:
            for offset in range(500, -1, -100):
                a = edge + sign * offset
                b = a + sign * 132
                h = int(590 - offset * 0.35)
                d.polygon(
                    [(a, offset // 2), (b, offset // 2 + 64), (b, h - 52), (a, h)],
                    shade,
                )
                for y in range(offset // 2 + 60, h - 70, 100):
                    d.polygon(
                        [
                            (a + sign * 18, y),
                            (a + sign * 76, y + 14),
                            (a + sign * 76, y + 58),
                            (a + sign * 18, y + 48),
                        ],
                        glow,
                    )
            d.line((edge, 690, 640, 412), sky, 5)
    else:
        d.polygon(
            [
                (0, 290),
                (220, 145),
                (520, 380),
                (850, 280),
                (1280, 370),
                (1280, 720),
                (0, 720),
            ],
            mid,
        )
        d.rectangle((0, 410, 1280, 720), shade)
        if layout.location == "shore":
            for y in range(424, 720, 12):
                a = sun + y * 23 % 94 - 80
                d.line((a, y, a + 50 + y % 84, y), glow, 3)
        else:
            d.polygon([(0, 690), (450, 520), (1280, 440), (1280, 720), (0, 720)], ink)
    if layout.light == "rain":
        for i in range(260):
            a, b = i * 137 % 1280, i * 93 % 720
            d.line((a, b, a - 8, b + 28), sky, 2)

    scale = {"wide": 0.57, "medium": 1.08, "close": 2.45}[layout.framing]
    direction = 1 if x <= 640 else -1
    centers = sorted(range(120, 1240, 150), key=lambda c: -abs(c - x))
    for i in reversed(range(count)):
        cx = centers[i - 1] if i else x
        s = min(scale, 0.61) if i else scale
        y = 564 - int(s * 450) if s < 1 else 124
        color = shade if i else ink

        def point(dx, dy, cx=cx, y=y, s=s):
            return (cx + direction * dx * s, y + dy * s)

        def box(dx, dy, w, h, point=point, s=s):
            a, b = point(dx, dy)
            return a - w * s, b - h * s, a + w * s, b + h * s

        stride = 80 if layout.pose == "walking" else 30
        for side in (-1, 1):
            d.line(
                (point(side * 21, 275), point(side * stride, 475)), color, int(43 * s)
            )
        d.rounded_rectangle(box(0, 176, 70, 127), 38 * s, color)
        d.ellipse(box(0, 0, 52, 65), color)
        d.arc(box(0, 0, 52, 65), 195, 290, glow, max(2, int(4 * s)))
        hand = (
            (171, 90)
            if layout.pose == "reaching" or layout.prop == "umbrella"
            else (82, 252)
        )
        d.line((point(43, 92), point(*hand)), color, int(32 * s))
    px, py = (x + direction * 100, 100) if count else (x, 340)
    if layout.prop == "umbrella":
        d.line((px, py, px, py + 310), ink, 9)
        d.pieslice((px - 230, py - 90, px + 230, py + 166), 180, 360, "#c04435")
    elif layout.prop == "letter":
        a = x + direction * 180 if count else x
        d.rectangle((a - 65, 300, a + 65, 380), glow, ink, 3)
        d.line((a - 65, 300, a, 353, a + 65, 300), mid, 3)
    elif layout.prop == "lamp":
        d.line((sun, 0, sun, 160), ink, 6)
        d.ellipse((sun - 55, 136, sun + 55, 252), glow, ink, 4)
    stream = io.BytesIO()
    image.save(stream, "PNG")
    return stream.getvalue()
