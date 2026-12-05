"""Generate a validated GaugeBench task set.

    python -m gaugebench.generate --n 150 --seed 7 --out runs/v1

Writes runs/v1/images/*.jpg, runs/v1/tasks.jsonl, runs/v1/generation_log.json
Every accepted task passed the independent pixel checker.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from .checker import answer_matches, check_gauge, recompute_answer
from .tasks import FAMILIES

LEVELS = [0, 1, 2]
LEVEL_NAMES = {0: "clean", 1: "field", 2: "harsh"}


def build_task(fam: str, level: int, rng: np.random.Generator, tid: str, img_dir: Path):
    imgs, q, ans, metas, geoms = FAMILIES[fam](rng, level)
    path = img_dir / f"{tid}.jpg"
    q_jpeg = min(g["jpeg_quality"] for g in geoms)
    imgs[0].save(path, quality=q_jpeg)
    task = {"id": tid, "family": fam, "level": LEVEL_NAMES[level], "image": f"images/{tid}.jpg",
            "question": q, "answer": ans, "gauges": metas, "geometry": geoms}
    return task, path


def validate(task: dict, path: Path) -> dict:
    img = Image.open(path)
    checks = [check_gauge(img, m, g) for m, g in zip(task["gauges"], task["geometry"])]
    if not all(c["ok"] for c in checks):
        return {"ok": False, "reason": next(c.get("reason") for c in checks if not c["ok"]), "checks": checks}
    measured = [c["measured_value"] for c in checks]
    rec = recompute_answer(task, measured)
    if not answer_matches(task["answer"], rec):
        return {"ok": False, "reason": "answer recomputed from pixels differs", "checks": checks}
    return {"ok": True, "checks": checks, "recomputed": rec}


def generate(n: int, seed: int, out: Path) -> dict:
    rng = np.random.default_rng(seed)
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    fams = list(FAMILIES)
    accepted, rejected = [], Counter()
    attempts = 0
    t0 = time.time()
    i = 0
    while len(accepted) < n:
        fam = fams[i % len(fams)]
        level = LEVELS[(i // len(fams)) % len(LEVELS)]
        tid = f"{fam[:3]}-{len(accepted):04d}"
        attempts += 1
        task, path = build_task(fam, level, rng, tid, img_dir)
        v = validate(task, path)
        if v["ok"]:
            task["validation"] = {"checker": "pixel-needle-v1", "measured": [c["measured_value"] for c in v["checks"]],
                                  "needle_pixels": [c["pixels"] for c in v["checks"]]}
            accepted.append(task)
            i += 1
        else:
            rejected[f"{fam}/{LEVEL_NAMES[level]}: {v['reason']}"] += 1
            path.unlink(missing_ok=True)
    with open(out / "tasks.jsonl", "w", encoding="utf-8") as f:
        for t in accepted:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    log = {"seed": seed, "requested": n, "accepted": len(accepted), "attempts": attempts,
           "rejected": dict(rejected), "seconds": round(time.time() - t0, 1),
           "by_family": dict(Counter(t["family"] for t in accepted)),
           "by_level": dict(Counter(t["level"] for t in accepted))}
    (out / "generation_log.json").write_text(json.dumps(log, indent=2))
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="runs/v1")
    a = ap.parse_args()
    print(json.dumps(generate(a.n, a.seed, Path(a.out)), indent=2))


if __name__ == "__main__":
    main()
