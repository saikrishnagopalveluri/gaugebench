"""Draw what the independent checker measured on top of task images.

    python scripts/visualize_check.py --tasks runs/v1 --out runs/v1/report/checker_view.png
Green line = needle direction measured from pixels. Caption = reference vs measured.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gaugebench.checker import check_gauge  # noqa: E402


def overlay(task_dir: Path, t: dict) -> Image.Image:
    img = Image.open(task_dir / t["image"]).convert("RGB")
    d = ImageDraw.Draw(img)
    caps = []
    for meta, g in zip(t["gauges"], t["geometry"]):
        c = check_gauge(img, meta, g)
        A = np.array(g["affine"])
        ox = g.get("offset_x", 0)

        def to_img(x, y):
            p = A @ np.array([x, y, 1.0])
            return (p[0] + ox, p[1])

        a = math.radians(c["angle"])
        tip = (g["cx"] + 0.8 * g["R"] * math.sin(a), g["cy"] - 0.8 * g["R"] * math.cos(a))
        d.line([to_img(g["cx"], g["cy"]), to_img(*tip)], fill=(0, 200, 70), width=5)
        caps.append(f"ref {meta['value']:g}  measured {c['measured_value']:.2f}  ok={c['ok']}")
    out = Image.new("RGB", (img.width, img.height + 30), "white")
    out.paste(img, (0, 0))
    ImageDraw.Draw(out).text((8, img.height + 8), f"{t['id']} [{t['level']}]  " + " | ".join(caps), fill="black")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="runs/v1")
    ap.add_argument("--out", default="runs/v1/report/checker_view.png")
    a = ap.parse_args()
    td = Path(a.tasks)
    tasks = [json.loads(l) for l in open(td / "tasks.jsonl", encoding="utf-8")]
    picks = [next(t for t in tasks if t["level"] == lv and t["family"] == "read_value") for lv in ("clean", "field", "harsh")]
    tiles = [overlay(td, t) for t in picks]
    tiles = [t.resize((480, int(480 * t.height / t.width))) for t in tiles]
    W = sum(t.width for t in tiles) + 20 * (len(tiles) + 1)
    H = max(t.height for t in tiles) + 40
    sheet = Image.new("RGB", (W, H), (235, 235, 240))
    x = 20
    for t in tiles:
        sheet.paste(t, (x, 20))
        x += t.width + 20
    sheet.save(a.out)
    print(a.out)


if __name__ == "__main__":
    main()
