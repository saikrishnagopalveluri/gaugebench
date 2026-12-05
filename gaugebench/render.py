"""Render synthetic analog gauges with exact, known ground truth.

Geometry (dial space, before any camera distortion):
    centre (cx, cy), radius R.
    The scale sweeps SWEEP_DEG clockwise, starting at START_DEG.
    Angles are measured in degrees clockwise from "straight up" (12 o'clock).

Every rendered gauge returns a metadata dict with the exact needle value,
the scale, zones, setpoint and the affine "camera" transform, so the
reference answer never depends on any model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

START_DEG = -135.0  # 7:30 position
SWEEP_DEG = 270.0   # clockwise to 4:30
CANVAS = 512

# Needle colours are reserved: nothing else is drawn in the inner annulus.
NEEDLE_COLOURS = {
    "red": (205, 25, 25),
    "black": (20, 20, 20),
    "navy": (20, 40, 140),
}
ZONE_COLOURS = {"green": (40, 160, 70), "amber": (235, 165, 20), "red": (215, 45, 45)}


def _font(size: int) -> ImageFont.ImageFont:
    for name in ("arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


@dataclass
class Scale:
    vmin: float
    vmax: float
    major: float  # value step between labelled ticks
    minor_per_major: int
    unit: str

    @property
    def minor(self) -> float:
        return self.major / self.minor_per_major

    def value_to_angle(self, v: float) -> float:
        frac = (v - self.vmin) / (self.vmax - self.vmin)
        return START_DEG + frac * SWEEP_DEG

    def angle_to_value(self, a: float) -> float:
        frac = (a - START_DEG) / SWEEP_DEG
        return self.vmin + frac * (self.vmax - self.vmin)


# Real-world scales seen on pressure, temperature and process gauges.
SCALES = [
    Scale(0, 10, 1, 5, "bar"),
    Scale(0, 16, 2, 4, "bar"),
    Scale(0, 160, 20, 4, "psi"),
    Scale(0, 100, 10, 5, "°C"),
    Scale(-1, 5, 1, 5, "bar"),
    Scale(0, 600, 100, 5, "kPa"),
    Scale(0, 250, 50, 5, "°C"),
    Scale(0, 4, 0.5, 5, "MPa"),
]


@dataclass
class GaugeSpec:
    scale: Scale
    value: float
    needle: str = "red"
    zones: list = field(default_factory=list)  # [(v_from, v_to, colour)]
    setpoint: float | None = None
    face: tuple = (248, 246, 240)
    label: str = ""

    def to_meta(self) -> dict:
        d = asdict(self)
        d["scale"]["minor"] = self.scale.minor
        return d


def _fmt(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


def draw_gauge(spec: GaugeSpec, size: int = CANVAS) -> tuple[Image.Image, dict]:
    """Draw one clean gauge. Returns image and geometry metadata."""
    img = Image.new("RGB", (size, size), (225, 228, 232))
    d = ImageDraw.Draw(img)
    cx = cy = size / 2
    R = size * 0.44
    sc = spec.scale

    # bezel + face
    d.ellipse([cx - R - 14, cy - R - 14, cx + R + 14, cy + R + 14], fill=(70, 74, 80))
    d.ellipse([cx - R, cy - R, cx + R, cy + R], fill=spec.face)

    # zones: thick arc band between 0.80R and 0.92R (outer ring only)
    for v0, v1, col in spec.zones:
        a0, a1 = sc.value_to_angle(v0), sc.value_to_angle(v1)
        # PIL angles: 0 = 3 o'clock, clockwise. Ours: 0 = 12 o'clock.
        box = [cx - 0.92 * R, cy - 0.92 * R, cx + 0.92 * R, cy + 0.92 * R]
        d.arc(box, a0 - 90, a1 - 90, fill=ZONE_COLOURS[col], width=int(0.12 * R))

    # ticks (outer ring 0.78R..0.95R)
    n_minor = int(round((sc.vmax - sc.vmin) / sc.minor))
    for i in range(n_minor + 1):
        v = sc.vmin + i * sc.minor
        a = math.radians(sc.value_to_angle(v))
        major = i % sc.minor_per_major == 0
        r0 = 0.78 * R if major else 0.86 * R
        x0, y0 = cx + r0 * math.sin(a), cy - r0 * math.cos(a)
        x1, y1 = cx + 0.95 * R * math.sin(a), cy - 0.95 * R * math.cos(a)
        d.line([x0, y0, x1, y1], fill=(30, 30, 30), width=4 if major else 2)
        if major:
            f = _font(int(size * 0.045))
            tx, ty = cx + 0.66 * R * math.sin(a), cy - 0.66 * R * math.cos(a)
            d.text((tx, ty), _fmt(v), fill=(25, 25, 25), font=f, anchor="mm")

    # setpoint marker: a small blue triangle just outside the tick ring
    if spec.setpoint is not None:
        a = math.radians(sc.value_to_angle(spec.setpoint))
        tip = (cx + 0.96 * R * math.sin(a), cy - 0.96 * R * math.cos(a))
        w = math.radians(3.2)
        b1 = (cx + 1.06 * R * math.sin(a - w), cy - 1.06 * R * math.cos(a - w))
        b2 = (cx + 1.06 * R * math.sin(a + w), cy - 1.06 * R * math.cos(a + w))
        d.polygon([tip, b1, b2], fill=(30, 110, 230))

    # unit + label in the dead zone at the bottom (needle never goes there)
    d.text((cx, cy + 0.42 * R), sc.unit, fill=(40, 40, 40), font=_font(int(size * 0.05)), anchor="mm")
    if spec.label:
        d.text((cx, cy + 0.58 * R), spec.label, fill=(80, 80, 80), font=_font(int(size * 0.032)), anchor="mm")

    # needle (from hub to 0.74R, tail 0.12R)
    a = math.radians(sc.value_to_angle(spec.value))
    col = NEEDLE_COLOURS[spec.needle]
    tip = (cx + 0.74 * R * math.sin(a), cy - 0.74 * R * math.cos(a))
    tail = (cx - 0.12 * R * math.sin(a), cy + 0.12 * R * math.cos(a))
    perp = (math.cos(a), math.sin(a))
    hw = size * 0.011
    poly = [
        (tail[0] + perp[0] * hw, tail[1] + perp[1] * hw),
        (tip[0], tip[1]),
        (tail[0] - perp[0] * hw, tail[1] - perp[1] * hw),
    ]
    d.polygon(poly, fill=col)
    d.ellipse([cx - 0.07 * R, cy - 0.07 * R, cx + 0.07 * R, cy + 0.07 * R], fill=(50, 50, 55))

    geom = {"cx": cx, "cy": cy, "R": R, "size": size}
    return img, geom


# ---------------------------------------------------------------- camera ---

def camera(img: Image.Image, geom: dict, rng: np.random.Generator, level: int) -> tuple[Image.Image, dict]:
    """Apply realistic capture effects. level 0 = clean, 1 = mild, 2 = hard.

    The geometric part is a known affine map A (dial -> image); it is stored
    so the independent checker can map pixels back into dial space.
    """
    size = img.size[0]
    effects = []
    A = np.eye(3)
    if level >= 1:
        rot = rng.uniform(-12, 12) if level == 1 else rng.uniform(-28, 28)
        shear = rng.uniform(-0.08, 0.08) if level == 1 else rng.uniform(-0.18, 0.18)
        sx = 1 + (rng.uniform(-0.05, 0.05) if level == 1 else rng.uniform(-0.15, 0.08))
        c = size / 2
        t = math.radians(rot)
        T1 = np.array([[1, 0, -c], [0, 1, -c], [0, 0, 1]])
        Rm = np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])
        Sh = np.array([[sx, shear, 0], [0, 1, 0], [0, 0, 1]])
        T2 = np.array([[1, 0, c], [0, 1, c], [0, 0, 1]])
        A = T2 @ Rm @ Sh @ T1
        inv = np.linalg.inv(A)
        img = img.transform(img.size, Image.AFFINE, tuple(inv[:2].ravel()), resample=Image.BICUBIC,
                            fillcolor=(225, 228, 232))
        effects.append(f"rotate {rot:.0f} deg, shear {shear:.2f}, x-scale {sx:.2f}")

    arr = np.asarray(img).astype(np.float32)
    if level >= 1:
        # glare: soft bright ellipse somewhere on the face
        yy, xx = np.mgrid[0:size, 0:size]
        gx, gy = rng.uniform(0.25, 0.75) * size, rng.uniform(0.2, 0.5) * size
        gr = rng.uniform(0.10, 0.22) * size
        strength = rng.uniform(0.25, 0.45) if level == 1 else rng.uniform(0.45, 0.7)
        g = np.exp(-(((xx - gx) / gr) ** 2 + ((yy - gy) / (gr * 0.6)) ** 2))
        arr = arr + (255 - arr) * (g[..., None] * strength)
        effects.append(f"glare {strength:.2f}")
    if level >= 2:
        arr = arr * rng.uniform(0.55, 0.8) + rng.uniform(0, 25)  # dim, low contrast
        effects.append("low light")
    if level >= 1:
        sigma = 3 if level == 1 else 7
        arr = arr + rng.normal(0, sigma, arr.shape)
        effects.append(f"sensor noise {sigma}")
    out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if level >= 2:
        out = out.filter(ImageFilter.GaussianBlur(rng.uniform(0.8, 1.6)))
        q = int(rng.integers(25, 45))
        effects.append(f"blur, jpeg q{q}")
    else:
        q = 85
    geom = dict(geom, affine=A.tolist(), effects=effects, jpeg_quality=q)
    return out, geom
