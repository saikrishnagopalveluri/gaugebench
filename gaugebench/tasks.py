"""Task families. Each builder returns (images, question, answer spec, meta).

Answer spec:
    {"type": "number", "value": x, "tol": t}      correct if |pred - x| <= t
    {"type": "choice", "value": "green", "options": [...]}

Ambiguity guards: values are kept away from zone edges, setpoints and
thresholds by a margin, so a careful human reader always gets one answer.
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image

from .render import SCALES, GaugeSpec, Scale, draw_gauge, camera

LABELS = ["Boiler feed", "Compressor 2", "Line A outlet", "Cooling loop", "Hydraulic press",
          "Steam header", "Pump P-101", "Reactor jacket"]


def _value(rng, sc: Scale, lo_frac=0.04, hi_frac=0.96) -> float:
    """A needle value on a 1/4-minor-tick grid (gauges are read to that)."""
    step = sc.minor / 4
    lo = sc.vmin + lo_frac * (sc.vmax - sc.vmin)
    hi = sc.vmin + hi_frac * (sc.vmax - sc.vmin)
    n = int(rng.integers(math.ceil(lo / step), math.floor(hi / step) + 1))
    return round(n * step, 6)


def _zones(rng, sc: Scale):
    span = sc.vmax - sc.vmin
    g_end = sc.vmin + span * rng.choice([0.55, 0.6, 0.65, 0.7])
    a_end = g_end + span * rng.choice([0.15, 0.2])
    snap = lambda v: round(round(v / sc.minor) * sc.minor, 6)
    g_end, a_end = snap(g_end), min(snap(a_end), sc.vmax)
    return [(sc.vmin, g_end, "green"), (g_end, a_end, "amber"), (a_end, sc.vmax, "red")]


def _render(rng, spec: GaugeSpec, level: int):
    img, geom = draw_gauge(spec)
    img, geom = camera(img, geom, rng, level)
    return img, geom


def read_value(rng, level):
    sc = SCALES[int(rng.integers(len(SCALES)))]
    v = _value(rng, sc)
    spec = GaugeSpec(sc, v, needle=str(rng.choice(["red", "black", "navy"])), label=str(rng.choice(LABELS)))
    img, geom = _render(rng, spec, level)
    q = (f"Read this analog gauge. What value does the needle indicate, in {sc.unit}? "
         f"Answer with a single number.")
    return [img], q, {"type": "number", "value": v, "tol": sc.minor / 2, "unit": sc.unit}, [spec.to_meta()], [geom]


def zone_status(rng, level):
    sc = SCALES[int(rng.integers(len(SCALES)))]
    zones = _zones(rng, sc)
    while True:
        v = _value(rng, sc)
        if all(abs(v - z[1]) >= sc.minor for z in zones[:-1]):  # margin from zone edges
            break
    zone = next(c for a, b, c in zones if a <= v <= b)
    spec = GaugeSpec(sc, v, needle=str(rng.choice(["black", "navy"])), zones=zones, label=str(rng.choice(LABELS)))
    img, geom = _render(rng, spec, level)
    q = ("This gauge has coloured operating bands. Which band is the needle currently in? "
         "Answer with one word: green, amber or red.")
    return [img], q, {"type": "choice", "value": zone, "options": ["green", "amber", "red"]}, [spec.to_meta()], [geom]


def setpoint_delta(rng, level):
    sc = SCALES[int(rng.integers(len(SCALES)))]
    while True:
        v, sp = _value(rng, sc), _value(rng, sc, 0.15, 0.85)
        sp = round(round(sp / sc.minor) * sc.minor, 6)
        if abs(v - sp) >= 2 * sc.minor:
            break
    spec = GaugeSpec(sc, v, needle="red", setpoint=sp, label=str(rng.choice(LABELS)))
    img, geom = _render(rng, spec, level)
    q = (f"The small blue triangle on the rim marks the setpoint. What is the reading minus the setpoint, "
         f"in {sc.unit}? Answer with a single signed number (negative if the reading is below the setpoint).")
    return [img], q, {"type": "number", "value": round(v - sp, 6), "tol": sc.minor / 2 + 1e-9, "unit": sc.unit}, \
        [spec.to_meta()], [geom]


def alarm_threshold(rng, level):
    sc = SCALES[int(rng.integers(len(SCALES)))]
    while True:
        v = _value(rng, sc)
        thr = round(round(_value(rng, sc, 0.2, 0.8) / sc.major) * sc.major, 6)
        if abs(v - thr) >= 1.5 * sc.minor:
            break
    spec = GaugeSpec(sc, v, needle=str(rng.choice(["red", "black"])), label=str(rng.choice(LABELS)))
    img, geom = _render(rng, spec, level)
    q = (f"Safety rule: the high-pressure/temperature alarm must trip when this gauge reads above "
         f"{thr:g} {sc.unit}. Based on the gauge, should the alarm be tripped? Answer yes or no.")
    ans = "yes" if v > thr else "no"
    return [img], q, {"type": "choice", "value": ans, "options": ["yes", "no"], "threshold": thr}, \
        [spec.to_meta()], [geom]


def compare_pair(rng, level):
    while True:
        i, j = rng.choice(len(SCALES), 2, replace=False)
        s1, s2 = SCALES[int(i)], SCALES[int(j)]
        v1, v2 = _value(rng, s1), _value(rng, s2)
        f1 = (v1 - s1.vmin) / (s1.vmax - s1.vmin)
        f2 = (v2 - s2.vmin) / (s2.vmax - s2.vmin)
        # distractor: raw numbers point the other way from the fraction of full scale
        if abs(f1 - f2) >= 0.12 and ((v1 > v2) != (f1 > f2) or rng.random() < 0.3):
            break
    g1 = GaugeSpec(s1, v1, needle="black", label="LEFT")
    g2 = GaugeSpec(s2, v2, needle="black", label="RIGHT")
    a, ga = _render(rng, g1, level)
    b, gb = _render(rng, g2, level)
    w = a.size[0]
    img = Image.new("RGB", (2 * w, w), (225, 228, 232))
    img.paste(a, (0, 0))
    img.paste(b, (w, 0))
    gb = dict(gb, offset_x=w)
    q = ("Two gauges with different scales are shown. Which one is closer to its own full-scale maximum, "
         "as a fraction of its range? Answer left or right.")
    ans = "left" if f1 > f2 else "right"
    return [img], q, {"type": "choice", "value": ans, "options": ["left", "right"]}, \
        [g1.to_meta(), g2.to_meta()], [ga, gb]


FAMILIES = {
    "read_value": read_value,
    "zone_status": zone_status,
    "setpoint_delta": setpoint_delta,
    "alarm_threshold": alarm_threshold,
    "compare_pair": compare_pair,
}
