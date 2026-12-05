"""Independent pixel checker.

It does NOT trust the generator's needle value. It re-measures the needle
from the final saved image (after rotation, shear, glare, noise, blur, JPEG)
using classical image processing, then converts the measured angle back to
a value with the printed scale. A task is accepted only if:

  1. enough needle pixels are visible (image evidence is sufficient), and
  2. the measured value agrees with the reference answer within tolerance.

No ML model is involved, so reference answers are validated independently
of the models being evaluated.
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image

from .render import START_DEG, SWEEP_DEG, Scale

R_IN, R_OUT = 0.18, 0.54     # annulus that only the needle crosses (labels start at ~0.58R)
DEAD_LO, DEAD_HI = 140, 220  # bottom dead zone (unit text, label), degrees


def measure_needle(img: Image.Image, geom: dict) -> dict:
    arr = np.asarray(img.convert("RGB")).astype(np.float32)
    lum = arr.mean(axis=2)
    h, w = lum.shape
    A = np.array(geom["affine"])
    inv = np.linalg.inv(A)
    ox = geom.get("offset_x", 0)
    cx, cy, R = geom["cx"], geom["cy"], geom["R"]

    ys, xs = np.mgrid[0:h, ox:ox + geom["size"]]
    xs = xs[:, : min(geom["size"], w - ox)]
    ys = ys[:, : xs.shape[1]]
    px = xs - ox
    dx = inv[0, 0] * px + inv[0, 1] * ys + inv[0, 2] - cx
    dy = inv[1, 0] * px + inv[1, 1] * ys + inv[1, 2] - cy
    r = np.hypot(dx, dy) / R
    ang = np.degrees(np.arctan2(dx, -dy))  # 0 = up, clockwise positive
    ang_pos = np.mod(ang, 360)
    ring = (r > R_IN) & (r < R_OUT) & ~((ang_pos > DEAD_LO) & (ang_pos < DEAD_HI))

    sub = lum[:, ox:ox + xs.shape[1]]
    face = np.median(sub[ring])
    # local contrast: needle is much darker than the face it sits on
    dark = ring & (sub < face * 0.72)
    n = int(dark.sum())
    if n < 60:
        return {"ok": False, "reason": "needle not visible", "pixels": n}
    a = ang[dark]
    wts = (face - sub[dark])
    # robust: find the dominant direction with a 2-degree histogram, then
    # take the weighted circular mean of pixels within +-12 degrees of it
    hist, edges = np.histogram(np.mod(a, 360), bins=180, range=(0, 360), weights=wts)
    sm = hist + np.roll(hist, 1) + np.roll(hist, -1)
    peak = (edges[int(np.argmax(sm))] + 1.0)
    near = np.abs(((a - peak + 180) % 360) - 180) <= 12
    if near.sum() < 40:
        return {"ok": False, "reason": "needle not visible", "pixels": int(near.sum())}
    a, wts = a[near], wts[near]
    s = np.sum(wts * np.sin(np.radians(a)))
    c = np.sum(wts * np.cos(np.radians(a)))
    mean = math.degrees(math.atan2(s, c))
    spread = float(np.sqrt(np.average((((a - mean + 180) % 360) - 180) ** 2, weights=wts)))
    share = float(near.sum() / n)  # fraction of dark pixels explained by the needle
    n = int(near.sum())
    return {"ok": True, "angle": mean, "pixels": n, "spread_deg": spread, "needle_share": share}


def angle_to_value(meta_scale: dict, angle: float) -> float:
    sc = Scale(meta_scale["vmin"], meta_scale["vmax"], meta_scale["major"],
               meta_scale["minor_per_major"], meta_scale["unit"])
    return sc.angle_to_value(angle)


def check_gauge(img: Image.Image, meta: dict, geom: dict) -> dict:
    m = measure_needle(img, geom)
    if not m["ok"]:
        return m
    v = angle_to_value(meta["scale"], m["angle"])
    minor = meta["scale"]["minor"]
    err = v - meta["value"]
    m.update(measured_value=round(v, 4), error=round(err, 4), tol=minor / 2,
             ok=abs(err) <= minor / 2 and m["needle_share"] >= 0.6)
    if not m["ok"]:
        m["reason"] = "measured needle disagrees with reference" if abs(err) > minor / 2 else "too much clutter around the needle"
    return m


def recompute_answer(task: dict, measured: list[float]) -> object:
    """Derive the answer again from the MEASURED needle values only."""
    fam = task["family"]
    g = task["gauges"]
    if fam == "read_value":
        return measured[0]
    if fam == "setpoint_delta":
        return measured[0] - g[0]["setpoint"]
    if fam == "zone_status":
        for a, b, col in g[0]["zones"]:
            if a <= measured[0] <= b:
                return col
        return None
    if fam == "alarm_threshold":
        return "yes" if measured[0] > task["answer"]["threshold"] else "no"
    if fam == "compare_pair":
        fr = [(m - x["scale"]["vmin"]) / (x["scale"]["vmax"] - x["scale"]["vmin"]) for m, x in zip(measured, g)]
        return "left" if fr[0] > fr[1] else "right"
    raise ValueError(fam)


def answer_matches(ans: dict, pred) -> bool:
    if pred is None:
        return False
    if ans["type"] == "number":
        try:
            return abs(float(pred) - ans["value"]) <= ans["tol"]
        except (TypeError, ValueError):
            return False
    return str(pred).strip().lower() == ans["value"]
