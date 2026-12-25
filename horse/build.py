"""Draws a galloping horse out of characters and writes it as animated SVG files."""

import base64
import io
from dataclasses import dataclass
from pathlib import Path

# cv2 draws the strands of hair as smooth lines.
import cv2
import numpy as np

# fontTools cuts the font down to the few characters used here.
from fontTools import subset
from fontTools.ttLib import TTFont

# Pillow draws each character once, to learn its shape.
from PIL import Image, ImageDraw, ImageFont

import horse_rig as rig

HERE = Path(__file__).parent
FONT_FILE = HERE / "JetBrainsMono-Bold.ttf"

# The picture in SVG units. One unit is one pixel on a desktop README.
CELL_W, CELL_H = 5.5, 10.0
COLS, ROWS = 154, 40
WIDTH, HEIGHT = COLS * CELL_W, ROWS * CELL_H
FONT_SIZE = CELL_W / 0.6
# Every character cell is measured at 6 x 11 points.
SUB_X, SUB_Y = 6, 11

# Where the horse stands: pixels for one unit of the rig, the x of its centre and the y of the ground.
SCALE, CENTRE_X, GROUND_Y = 254.0, 505.0, 385.0

FRAMES = 24
LEVELS = 5
# The picture for people who asked their system for less motion. In this frame the horse is stretched
# out, the tail is high and all four legs can be seen apart.
STILL_FRAME = 10
STRIDE_SECONDS = 0.8
# The colors need this many strides to flow once through the whole palette.
COLOR_STRIDES = 8

# Characters for flat areas, from little ink to much ink.
RAMP = " .:-=+*o#%@"
# Characters for edges and hair, chosen by their shape.
EDGES = "'`,_~^\"!|/\\()<>[]{}?&$"
GLYPHS = RAMP + EDGES


@dataclass(frozen=True)
class Theme:
    name: str
    background: str
    # Colors from head to tail. The first one also closes the loop.
    palette: tuple[tuple[float, str], ...]
    # On a dark page the lit parts are full of ink, on a white page the shadows are.
    ink_is_light: bool
    # How much white (above 0) or black (below 0) is mixed in, from shadow to highlight.
    tints: tuple[float, ...]


DARK = Theme(
    "dark",
    "#0d1117",
    (
        (0.00, "#2e62ff"),
        (0.20, "#19d3ff"),
        (0.40, "#7c5cff"),
        (0.58, "#ff4fc0"),
        (0.76, "#ffc14d"),
        (0.88, "#ff6fa8"),
        (0.95, "#8a55ff"),
    ),
    True,
    (-0.40, -0.20, 0.0, 0.20, 0.58),
)
LIGHT = Theme(
    "light",
    "#ffffff",
    (
        (0.00, "#1237d6"),
        (0.20, "#0091c9"),
        (0.40, "#5a2be0"),
        (0.58, "#d61a93"),
        (0.76, "#d97a00"),
        (0.88, "#d93a7c"),
        (0.95, "#6a2ad0"),
    ),
    False,
    (-0.45, -0.25, -0.08, 0.04, 0.12),
)


# ---------- light and hair ----------


@dataclass
class Picture:
    # How much ink each point wants, 0 to 1, and how brightly it is lit, 0 to 1.
    ink: np.ndarray
    tone: np.ndarray
    # How much of each point is hair, which gets its own colors.
    hair: np.ndarray


XS = ((np.arange(COLS * SUB_X) + 0.5) * CELL_W / SUB_X - CENTRE_X) / SCALE
YS = (GROUND_Y - (np.arange(ROWS * SUB_Y) + 0.5) * CELL_H / SUB_Y) / SCALE


def to_samples(points: np.ndarray) -> np.ndarray:
    x = (points[:, 0] * SCALE + CENTRE_X) * SUB_X / CELL_W
    y = (GROUND_Y - points[:, 1] * SCALE) * SUB_Y / CELL_H
    return np.stack([x, y], axis=1)


def strand(root: np.ndarray, angles: np.ndarray, length: float) -> np.ndarray:
    steps = np.stack([np.cos(np.radians(angles)), np.sin(np.radians(angles))], axis=1) * length / len(angles)
    return np.concatenate([root[None], root + np.cumsum(steps, axis=0)])


@dataclass
class Strand:
    points: np.ndarray
    width: float
    light: float


def hair(pose: rig.Pose, t: float) -> tuple[list[Strand], list[Strand]]:
    random = np.random.default_rng(7)
    s = np.linspace(0, 1, 14)
    mane, tail = [], []
    # The first lock grows just behind the ears.
    along = np.linspace(1.3, len(pose.crest) - 1.8, 34)
    for i, place in enumerate(along):
        low = int(place)
        root = rig.mix(pose.crest[low], pose.crest[low + 1], place - low)
        spread, extra, light = random.uniform(-9, 9), random.uniform(0.75, 1.25), random.uniform(0.55, 1.0)
        swing = 30 * s**0.8 * np.sin(2 * np.pi * (t - 0.85 * s - 0.022 * i) + 0.6)
        angles = 138 + 50 * s**0.7 + swing + spread * s
        mane.append(Strand(strand(root, angles, 0.30 * extra), 3.0, light))
    for _ in range(26):
        spread, extra, light = random.uniform(-1, 1), random.uniform(0.62, 1.05), random.uniform(0.5, 1.0)
        swing = (8 + 20 * s) * np.sin(2 * np.pi * (t - 0.85 * s) + 0.25 * spread + 2.2)
        angles = 132 + pose.dock_direction + 64 * s**0.7 + swing + spread * (8 + 14 * s)
        root = pose.dock + np.array([0.02, 0.022 * spread])
        tail.append(Strand(strand(root, angles, 0.88 * extra), 3.6, light))
    return mane, tail


def draw_hair(strands: list[Strand], shape: tuple[int, int]) -> np.ndarray:
    layer = np.zeros(shape, np.float32)
    for item in strands:
        points = to_samples(item.points)
        for i in range(len(points) - 1):
            fade = 1 - (i / (len(points) - 1)) ** 3 * 0.62
            a, b = (points[i] * 16).astype(int), (points[i + 1] * 16).astype(int)
            width = max(1, round(item.width * (1 - 0.6 * i / len(points))))
            line = np.zeros(shape, np.uint8)
            x0, x1 = sorted((a[0] // 16, b[0] // 16))
            y0, y1 = sorted((a[1] // 16, b[1] // 16))
            box = np.s_[max(y0 - 4, 0) : y1 + 5, max(x0 - 4, 0) : x1 + 5]
            cv2.line(line, a.tolist(), b.tolist(), 255, width, cv2.LINE_AA, 4)
            layer[box] = np.maximum(layer[box], line[box] / 255 * fade * item.light)
    return layer


# Blurs only inside the horse, so the dark background does not leak into its edges.
def blurred_inside(image: np.ndarray, inside: np.ndarray, sigma: float) -> np.ndarray:
    weight = cv2.GaussianBlur(inside.astype(np.float32), (0, 0), sigma)
    total = cv2.GaussianBlur((image * inside).astype(np.float32), (0, 0), sigma)
    return total / np.maximum(weight, 1e-3)


# 1 on the line from a to b, fading to 0 at `reach` away from it.
def near_line(a: np.ndarray, b: np.ndarray, reach: float) -> np.ndarray:
    x, y = np.meshgrid(XS, YS)
    step = b - a
    along = np.clip(((x - a[0]) * step[0] + (y - a[1]) * step[1]) / (step @ step), 0, 1)
    distance = np.hypot(x - a[0] - step[0] * along, y - a[1] - step[1] * along)
    return np.clip(1 - distance / reach, 0, 1) ** 0.5


# Lights the traced horse. The key light comes from above and in front, and a thin rim of light
# follows the outline so that it stays readable against the background.
def paint(pose: rig.Pose, t: float, ink_is_light: bool) -> Picture:
    traced = rig.trace(pose, XS, YS)
    inside = ~np.isnan(traced[..., 0])
    depth = np.where(inside, traced[..., 0], -1.0)
    nx, ny, nz, open_ = (np.nan_to_num(traced[..., i]) for i in range(1, 5))
    key = np.clip(0.34 * nx + 0.86 * ny + 0.38 * nz, 0, 1)
    rim = np.clip(1 - nz, 0, 1) ** 2.2 * np.clip(0.45 + 0.7 * ny + 0.3 * nx, 0, 1)
    near = np.clip((depth + 0.13) / 0.20, 0, 1)
    tone = (0.12 + 0.80 * key**1.2) * (0.30 + 0.70 * open_) + 0.40 * rim
    # Muscles are soft, so their light and shadow are made stronger than in reality.
    # Thin legs are left alone: they have too few characters for such detail.
    thickness = cv2.GaussianBlur(inside.astype(np.float32), (0, 0), 13.0)
    tone += 1.5 * thickness**2 * (tone - blurred_inside(tone, inside, 13.0)) + 0.32 * (1 - thickness)
    # A soft fill light on the face, because the head tells the viewer that this is a horse.
    tone += 0.20 * near_line(pose.eye, pose.nostril, 0.13)
    tone += 0.40 * near_line(*pose.ears, 0.05)
    tone = np.clip(tone, 0.13, 1) * (0.50 + 0.50 * near)
    # A dark gap where a near shape passes in front of a far one keeps the legs apart.
    front = cv2.dilate(depth.astype(np.float32), np.ones((5, 5)))
    gap = np.clip((front - depth - 0.035) / 0.05, 0, 1) * inside
    tone = np.clip(tone * (1 - 0.85 * gap), 0, 1) * inside
    if ink_is_light:
        ink = 0.14 + 0.95 * tone
    else:
        # On white the outline needs ink of its own, or the lit back would melt into the page.
        outline = np.clip(1 - nz, 0, 1) ** 3 * 0.75
        ink = 0.20 + 0.85 * (1 - tone) ** 1.1 + outline
    ink = np.clip(ink, 0, 1) * inside * (1 - 0.9 * gap)

    mane, tail = hair(pose, t)
    locks = np.maximum(draw_hair(mane, tone.shape), draw_hair(tail, tone.shape))
    cover = np.clip(locks * 2.5, 0, 1)
    ink = ink * (1 - cover) + locks * 0.95 * cover
    tone = tone * (1 - cover) + np.clip(locks * 0.9, 0, 1) * cover
    return Picture(ink, tone, cover)


# ---------- characters ----------


# The shape of every character inside its cell, at the same 6 x 11 points as the picture.
def glyph_shapes() -> np.ndarray:
    zoom = 16
    font = ImageFont.truetype(str(FONT_FILE), FONT_SIZE * zoom)
    cell = (round(CELL_W * zoom), round(CELL_H * zoom))
    shapes = []
    for glyph in GLYPHS:
        image = Image.new("L", cell)
        ImageDraw.Draw(image).text((0, BASELINE * zoom), glyph, font=font, fill=255, anchor="ls")
        small = cv2.resize(np.asarray(image), (SUB_X, SUB_Y), interpolation=cv2.INTER_AREA)
        shapes.append(cv2.GaussianBlur(small.astype(np.float32) / 255, (3, 3), 0.7).ravel())
    return np.array(shapes)


BASELINE = 7.7


# Cuts the picture into cells: rows, columns, points.
def cells(image: np.ndarray) -> np.ndarray:
    return image.reshape(ROWS, SUB_Y, COLS, SUB_X).transpose(0, 2, 1, 3).reshape(ROWS, COLS, -1)


# Picks a character for every cell. In flat areas only the amount of ink counts, so they become a calm
# pattern. At edges and in hair the character with the closest shape wins, so a slanted edge
# becomes "/" and a low one "_".
def choose_glyphs(ink: np.ndarray, shapes: np.ndarray) -> np.ndarray:
    wanted = cells(ink.astype(np.float32))
    mean = wanted.mean(axis=2)
    shape_mean = shapes.mean(axis=1)
    flat = np.digitize(mean, RAMP_STEPS)

    target = wanted * INK_GAIN
    error = ((target[:, :, None, :] - shapes[None, None]) ** 2).mean(axis=3)
    error += 1.2 * (mean[..., None] * INK_GAIN - shape_mean) ** 2
    shaped = error.argmin(axis=2)
    shaped[mean < 0.03] = 0
    return np.where(wanted.std(axis=2) < 0.17, flat, shaped)


RAMP_STEPS = [0.03, 0.10, 0.17, 0.25, 0.33, 0.42, 0.51, 0.61, 0.72, 0.84]
INK_GAIN = 0.62


def choose_levels(tone: np.ndarray, ink: np.ndarray) -> np.ndarray:
    weight = cells(ink) + 1e-6
    mean = (cells(tone) * weight).sum(axis=2) / weight.sum(axis=2)
    return np.digitize(mean, [0.22, 0.42, 0.66, 0.86])


# ---------- flying characters ----------


@dataclass(frozen=True)
class Spark:
    born: float
    life: float
    start: np.ndarray
    speed: np.ndarray
    sway: float
    trail: str
    from_hair: bool


# Characters that tear off the mane, the tail and the hooves. Every stride sends off the same ones,
# so the last frame leads into the first, also for those that live longer than one stride.
def make_sparks(poses: list[rig.Pose]) -> list[Spark]:
    random = np.random.default_rng(21)
    sparks = []

    def add(born: float, start: np.ndarray, speed: tuple[float, float], life: float, trail: str, from_hair: bool) -> None:
        sparks.append(Spark(born % 1.0, life, start, np.array(speed), random.uniform(-1, 1), trail, from_hair))

    for source, count in ((0, 60), (1, 130)):
        for i in range(count):
            frame = int((i + random.uniform(0, 1)) / count * FRAMES) % FRAMES
            strands = hair(poses[frame], frame / FRAMES)[source]
            points = strands[random.integers(len(strands))].points
            start = points[random.integers(len(points) * 3 // 4, len(points))]
            life = 0.10 + random.exponential(0.22 if source else 0.16)
            life = min(life, 0.95)
            speed = (random.uniform(-0.85, -0.45), random.uniform(-0.10, 0.22))
            add(frame / FRAMES, start, speed, life, random.choice(["*+=-:.", "o*+:.", "=~-:.", "+=-:."]), True)
    for name, landing in rig.TOUCHDOWN.items():
        # Dust stays on the ground, so it goes back faster than the wind, most of all right after landing.
        for moment, count, slow, fast in ((landing, 4, -1.9, -2.6), (landing + rig.STANCE, 9, -0.7, -1.7)):
            for _ in range(count):
                born = (moment + random.uniform(0, 0.06)) % 1.0
                hoof = poses[int(born * FRAMES)].hooves[name]
                speed = (random.uniform(fast, slow), random.uniform(0.15, 0.55))
                add(
                    born,
                    hoof + np.array([0, 0.02]),
                    speed,
                    random.uniform(0.25, 0.55),
                    random.choice(["*+:.", "o=-.", "+:'."]),
                    False,
                )
    return sparks


def draw_sparks(sparks: list[Spark], t: float, chosen: np.ndarray, levels: np.ndarray, is_hair: np.ndarray) -> None:
    for spark in sparks:
        age = (t - spark.born) % 1.0
        if age >= spark.life:
            continue
        part = age / spark.life
        place = spark.start + spark.speed * age
        place = place + np.array([0.0, 0.035 * np.sin(2 * np.pi * (age * 1.3 + spark.sway)) * part])
        if not spark.from_hair:
            place = place - np.array([0.0, 0.75 * age**2])
        x, y = to_samples(place[None])[0]
        col, row = int(x // SUB_X), int(y // SUB_Y)
        if 0 <= col < COLS and 0 <= row < ROWS and chosen[row, col] == 0:
            chosen[row, col] = GLYPHS.index(spark.trail[int(part * len(spark.trail))])
            levels[row, col] = int((1 - part) ** 0.8 * (LEVELS - 0.5))
            is_hair[row, col] = spark.from_hair


# ---------- picture files ----------


def mixed(color: str, tint: float) -> str:
    channels = np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)]) / 255
    target = 1.0 if tint > 0 else 0.0
    # Mixing in linear light keeps the colors clean.
    linear = channels**2.2 * (1 - abs(tint)) + target * abs(tint)
    return "#" + "".join(f"{round(v * 255):02x}" for v in linear ** (1 / 2.2))


FLOW = np.array([-900.0, 210.0])
# The mane and the tail are a little ahead in the colors, so they stand out from the neck and the back.
HAIR_SHIFT = -0.22


def gradients(theme: Theme) -> str:
    stops = [*theme.palette, (1.0, theme.palette[0][1])]
    parts = []
    for kind, shift in (("b", 0.0), ("h", HAIR_SHIFT)):
        x1, y1 = np.array([WIDTH - 20, 60.0]) + FLOW * shift
        for level, tint in enumerate(theme.tints):
            inner = "".join(f'<stop offset="{at}" stop-color="{mixed(color, tint)}"/>' for at, color in stops)
            parts.append(
                f'<linearGradient id="{kind}{level}" gradientUnits="userSpaceOnUse" spreadMethod="repeat" '
                f'x1="{x1:g}" y1="{y1:g}" x2="{x1 + FLOW[0]:g}" y2="{y1 + FLOW[1]:g}">{inner}</linearGradient>'
            )
    return "".join(parts)


# Every frame has its own copy of the gradients, and each copy moves only while its frame is hidden.
# One shared moving gradient would be simpler, but then Chrome paints the text of all 24 frames
# again on every step, which took 36% of a CPU core instead of about 26%.
# Safari moves a gradient only when it already has a gradientTransform, so each copy starts with an empty one.
def frame_gradients(index: int) -> str:
    steps = [FLOW * (index / FRAMES + stride) / COLOR_STRIDES for stride in range(COLOR_STRIDES)]
    values = ";".join(f"{x:.1f} {y:.1f}" for x, y in steps)
    begin = (index / FRAMES - 0.5) * STRIDE_SECONDS
    return "".join(
        f'<linearGradient id="{kind}{level}-{index}" href="#{kind}{level}" gradientTransform="translate(0)"><animateTransform '
        f'attributeName="gradientTransform" type="translate" calcMode="discrete" values="{values}" '
        f'begin="{begin:.4f}s" dur="{STRIDE_SECONDS * COLOR_STRIDES:g}s" repeatCount="indefinite"/></linearGradient>'
        for kind in "bh"
        for level in range(LEVELS)
    )


def escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# One text element for every color and shade, with a part for every row. One element for each row
# would look the same but took a quarter more CPU time. `suffix` picks the frame's own gradients.
def frame_text(chosen: np.ndarray, levels: np.ndarray, is_hair: np.ndarray, suffix: str = "") -> str:
    parts = []
    for kind, level in [(kind, level) for kind in "bh" for level in range(LEVELS)]:
        wanted = (levels == level) & (is_hair == (kind == "h"))
        rows = []
        for row in range(ROWS):
            line = "".join(GLYPHS[g] if ok else " " for g, ok in zip(chosen[row], wanted[row], strict=True)).rstrip()
            text = line.lstrip()
            if text:
                x = (len(line) - len(text)) * CELL_W
                rows.append(f'<tspan x="{x:g}" y="{row * CELL_H + BASELINE:g}">{escape(text)}</tspan>')
        if rows:
            parts.append(f'<text fill="url(#{kind}{level}{suffix})">{"".join(rows)}</text>')
    return "".join(parts)


def font_data() -> str:
    options = subset.Options(flavor="woff2", layout_features=[], hinting=False, name_IDs=[], notdef_outline=False)
    # Without the time stamp the same input always gives the same file.
    font = TTFont(FONT_FILE, recalcTimestamp=False)
    cutter = subset.Subsetter(options)
    cutter.populate(text=GLYPHS)
    cutter.subset(font)
    font.flavor = "woff2"
    buffer = io.BytesIO()
    font.save(buffer)
    return base64.b64encode(buffer.getvalue()).decode()


def svg(theme: Theme, font: str, still: str, frames: list[str]) -> str:
    style = (
        f"@font-face{{font-family:H;src:url(data:font/woff2;base64,{font})}}"
        f"text{{font:{FONT_SIZE:.4f}px H,ui-monospace,Menlo,Consolas,monospace;white-space:pre;"
        "text-rendering:geometricPrecision}"
    )
    body = still
    if frames:
        share = 100 / len(frames)
        style += (
            f".f{{visibility:hidden;animation:f {STRIDE_SECONDS}s step-end infinite}}"
            f"@keyframes f{{0%{{visibility:visible}}{share:.4f}%{{visibility:hidden}}}}"
            ".s{visibility:hidden}"
            "@media(prefers-reduced-motion:reduce){.f{animation:none}.s{visibility:visible}}"
        )
        body = f'<g class="s">{still}</g>' + "".join(
            f'<g class="f" style="animation-delay:{(i / len(frames) - 1) * STRIDE_SECONDS:.4f}s">{frame}</g>'
            for i, frame in enumerate(frames)
        )
    moving = "".join(frame_gradients(i) for i in range(len(frames)))
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH:g} {HEIGHT:g}" width="{WIDTH:g}" '
        f'height="{HEIGHT:g}"><style>{style}</style><defs>{gradients(theme)}{moving}</defs>{body}</svg>'
    )


# Draws every frame of one theme and writes the animation and the still picture.
def build(theme: Theme, poses: list[rig.Pose], sparks: list[Spark], shapes: np.ndarray, font: str) -> None:
    grids = []
    for index, pose in enumerate(poses):
        t = index / FRAMES
        picture = paint(pose, t, theme.ink_is_light)
        chosen = choose_glyphs(picture.ink, shapes)
        levels = choose_levels(picture.tone, picture.ink)
        is_hair = cells(picture.hair).mean(axis=2) > 0.35
        col, row = (to_samples(pose.eye[None])[0] // (SUB_X, SUB_Y)).astype(int)
        chosen[row, col] = GLYPHS.index("." if theme.ink_is_light else "@")
        levels[row, col] = 0
        draw_sparks(sparks, t, chosen, levels, is_hair)
        grids.append((chosen, levels, is_hair))
    frames = [frame_text(*grid, suffix=f"-{index}") for index, grid in enumerate(grids)]
    still = frame_text(*grids[STILL_FRAME])
    (HERE / f"{theme.name}.svg").write_text(svg(theme, font, still, frames))
    (HERE / f"still-{theme.name}.svg").write_text(svg(theme, font, still, []))


def main() -> None:
    shapes = glyph_shapes()
    font = font_data()
    poses = [rig.pose_at(i / FRAMES) for i in range(FRAMES)]
    sparks = make_sparks(poses)
    for theme in (DARK, LIGHT):
        build(theme, poses, sparks, shapes, font)


if __name__ == "__main__":
    main()
