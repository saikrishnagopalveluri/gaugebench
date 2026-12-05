"""Evaluate multimodal models on a GaugeBench task set via the Gemini API.

    python -m gaugebench.evaluate --tasks runs/v1 --model gemini-2.5-flash-lite --rpm 12

Key is read from GEMINI_API_KEY (env or .env). Results are appended to
runs/v1/results/<model>.jsonl and the run resumes where it stopped.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from .checker import answer_matches

API = "https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent"
SYSTEM = ("You are inspecting photos of analog gauges for an industrial maintenance log. "
          "Look carefully at the needle, the printed scale and any markings. "
          'Reply with JSON only, in the form {"answer": <your answer>}.')


def _key() -> str:
    k = os.environ.get("GEMINI_API_KEY")
    if not k and Path(".env").exists():
        for line in Path(".env").read_text().splitlines():
            if line.startswith("GEMINI_API_KEY="):
                k = line.split("=", 1)[1].strip().strip('"')
    if not k:
        raise SystemExit("Set GEMINI_API_KEY")
    return k


def parse_answer(text: str, ans: dict):
    """Pull the answer out of the model reply. Lenient on format, strict on content."""
    t = (text or "").strip()
    val = None
    m = re.search(r"\{.*\}", t, re.S)
    if m:
        try:
            val = json.loads(m.group(0)).get("answer")
        except (json.JSONDecodeError, AttributeError):
            val = None
    if val is None:
        val = t
    if ans["type"] == "number":
        if isinstance(val, (int, float)):
            return float(val)
        nums = re.findall(r"[-+−]?\d+(?:\.\d+)?", str(val).replace(",", ""))
        return float(nums[0].replace("−", "-")) if nums else None
    s = str(val).lower()
    hits = [o for o in ans["options"] if re.search(rf"\b{o}\b", s)]
    return hits[0] if len(hits) == 1 else None


def call(model: str, key: str, img_b64: str, question: str, timeout=90) -> tuple[str, dict]:
    body = {
        "contents": [{"role": "user", "parts": [
            {"text": SYSTEM + "\n\n" + question},
            {"inline_data": {"mime_type": "image/jpeg", "data": img_b64}},
        ]}],
        "generationConfig": {"temperature": 0, "maxOutputTokens": 2048},
    }
    req = urllib.request.Request(API.format(m=model), data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "x-goog-api-key": key})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read())
    parts = d.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    return text, d.get("usageMetadata", {})


def run(task_dir: Path, model: str, rpm: float, limit: int | None = None):
    key = _key()
    tasks = [json.loads(l) for l in open(task_dir / "tasks.jsonl", encoding="utf-8")]
    if limit:
        tasks = tasks[:limit]
    out = task_dir / "results" / f"{model}.jsonl"
    out.parent.mkdir(exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(l)["id"] for l in open(out, encoding="utf-8") if '"error"' not in l}
    gap = 60.0 / rpm
    for t in tasks:
        if t["id"] in done:
            continue
        b64 = base64.b64encode((task_dir / t["image"]).read_bytes()).decode()
        rec = {"id": t["id"], "model": model}
        for attempt in range(5):
            t0 = time.time()
            try:
                text, usage = call(model, key, b64, t["question"])
                pred = parse_answer(text, t["answer"])
                rec.update(raw=text[:400], pred=pred, correct=answer_matches(t["answer"], pred),
                           latency_s=round(time.time() - t0, 2), tokens=usage.get("totalTokenCount"))
                break
            except urllib.error.HTTPError as e:
                msg = e.read().decode()[:300]
                if e.code in (429, 500, 503) and attempt < 4:
                    time.sleep(min(60, 8 * 2 ** attempt))
                    continue
                rec.update(error=f"HTTP {e.code}: {msg}")
                break
            except Exception as e:  # network hiccup
                if attempt < 4:
                    time.sleep(5)
                    continue
                rec.update(error=type(e).__name__)
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(t["id"], rec.get("pred"), "OK" if rec.get("correct") else "x", rec.get("error", "")[:80], flush=True)
        time.sleep(gap)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="runs/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--rpm", type=float, default=10)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    run(Path(a.tasks), a.model, a.rpm, a.limit)


if __name__ == "__main__":
    main()
