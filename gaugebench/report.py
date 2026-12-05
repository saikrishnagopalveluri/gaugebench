"""Summarise model results into findings, tables and charts.

    python -m gaugebench.report --tasks runs/v1
Writes runs/v1/report/{summary.json, findings.md, *.png, failures/}
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

FAM_LABEL = {"read_value": "Read value", "zone_status": "Zone band", "setpoint_delta": "Setpoint delta",
             "alarm_threshold": "Alarm yes/no", "compare_pair": "Compare two"}
LEVELS = ["clean", "field", "harsh"]
COLORS = ["#2a6fdb", "#e0782b", "#3aa76d", "#9b59b6"]


def wilson(k, n, z=1.96):
    if n == 0:
        return (0, 0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - m) / d, (c + m) / d)


def load(task_dir: Path):
    tasks = {json.loads(l)["id"]: json.loads(l) for l in open(task_dir / "tasks.jsonl", encoding="utf-8")}
    res = {}
    for f in sorted((task_dir / "results").glob("*.jsonl")):
        rows = [json.loads(l) for l in open(f, encoding="utf-8")]
        rows = {r["id"]: r for r in rows if "error" not in r}
        if rows:
            res[f.stem] = rows
    return tasks, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="runs/v1")
    a = ap.parse_args()
    td = Path(a.tasks)
    tasks, res = load(td)
    out = td / "report"
    (out / "failures").mkdir(parents=True, exist_ok=True)
    models = list(res)
    summary = {"n_tasks": len(tasks), "models": {}}

    for m in models:
        rows = res[m]
        s = {"answered": len(rows)}
        k = sum(r["correct"] for r in rows.values())
        s["overall"] = {"acc": k / len(rows), "ci95": wilson(k, len(rows))}
        for key, field in (("family", "family"), ("level", "level")):
            g = defaultdict(list)
            for tid, r in rows.items():
                g[tasks[tid][field]].append(r["correct"])
            s[key] = {kk: {"acc": sum(v) / len(v), "n": len(v)} for kk, v in g.items()}
        # numeric error analysis in units of the scale's minor tick
        errs = []
        for tid, r in rows.items():
            t = tasks[tid]
            if t["answer"]["type"] == "number" and r.get("pred") is not None:
                minor = t["gauges"][0]["scale"]["minor"]
                errs.append((r["pred"] - t["answer"]["value"]) / minor)
        if errs:
            ab = sorted(abs(e) for e in errs)
            s["numeric_error_minor_ticks"] = {
                "median_abs": ab[len(ab) // 2],
                "within_1_tick": sum(e <= 1 for e in ab) / len(ab),
                "off_by_5plus_ticks": sum(e >= 5 for e in ab) / len(ab),
                "mean_signed": sum(errs) / len(errs),
            }
        s["unparsed"] = sum(r.get("pred") is None for r in rows.values())
        lat = [r["latency_s"] for r in rows.values() if r.get("latency_s")]
        s["median_latency_s"] = sorted(lat)[len(lat) // 2] if lat else None
        summary["models"][m] = s

    # agreement: tasks every model failed (hardest), tasks all passed
    common = set.intersection(*[set(res[m]) for m in models]) if models else set()
    all_fail = [t for t in common if not any(res[m][t]["correct"] for m in models)]
    summary["all_models_failed"] = sorted(all_fail)
    summary["all_models_correct"] = sum(all(res[m][t]["correct"] for m in models) for t in common)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    # charts
    fams = list(FAM_LABEL)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    w = 0.8 / max(1, len(models))
    for i, m in enumerate(models):
        ys = [summary["models"][m]["family"].get(f, {}).get("acc", 0) * 100 for f in fams]
        ax.bar([x + i * w for x in range(len(fams))], ys, w, label=m, color=COLORS[i % 4])
    ax.set_xticks([x + w * (len(models) - 1) / 2 for x in range(len(fams))], [FAM_LABEL[f] for f in fams])
    ax.set_ylabel("Accuracy (%)"); ax.set_ylim(0, 100); ax.legend(frameon=False, fontsize=8)
    ax.set_title("Accuracy by task family"); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(out / "acc_by_family.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    for i, m in enumerate(models):
        ys = [summary["models"][m]["level"].get(l, {}).get("acc", 0) * 100 for l in LEVELS]
        ax.plot(LEVELS, ys, marker="o", label=m, color=COLORS[i % 4])
    ax.set_ylabel("Accuracy (%)"); ax.set_ylim(0, 100); ax.legend(frameon=False, fontsize=8)
    ax.set_title("Accuracy vs capture conditions"); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(out / "acc_by_level.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    for i, m in enumerate(models):
        e = []
        for tid, r in res[m].items():
            t = tasks[tid]
            if t["family"] == "read_value" and r.get("pred") is not None:
                e.append((r["pred"] - t["answer"]["value"]) / t["gauges"][0]["scale"]["minor"])
        ax.hist([max(-15, min(15, x)) for x in e], bins=31, range=(-15.5, 15.5), alpha=0.55,
                label=m, color=COLORS[i % 4])
    ax.axvspan(-0.5, 0.5, color="#ccc", alpha=0.5, label="tolerance")
    ax.set_xlabel("Reading error (minor ticks, clipped at 15)"); ax.set_ylabel("Tasks")
    ax.set_title("Read-value errors"); ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(out / "error_hist.png", dpi=160); plt.close(fig)

    # failure gallery: tasks all models got wrong
    for tid in all_fail[:12]:
        t = tasks[tid]
        im = Image.open(td / t["image"]).convert("RGB")
        im.thumbnail((640, 640))
        canvas = Image.new("RGB", (im.width, im.height + 26 * (len(models) + 1)), "white")
        canvas.paste(im, (0, 0))
        d = ImageDraw.Draw(canvas)
        y = im.height + 4
        d.text((6, y), f"{tid} [{t['level']}] truth: {t['answer']['value']}", fill="black")
        for m in models:
            y += 26
            d.text((6, y), f"{m}: {res[m][tid].get('pred')}", fill=(180, 30, 30))
        canvas.save(out / "failures" / f"{tid}.png")

    # findings table
    lines = ["# GaugeBench v1 results", "", f"Tasks: {len(tasks)} (5 families x 3 capture levels, 10 each)", "",
             "| Model | Answered | Overall | 95% CI | " + " | ".join(FAM_LABEL[f] for f in fams) + " | clean | field | harsh |",
             "|---|---|---|---|" + "---|" * (len(fams) + 3)]
    for m in models:
        s = summary["models"][m]
        lo, hi = s["overall"]["ci95"]
        cells = [f"{s['family'].get(f, {}).get('acc', 0) * 100:.0f}%" for f in fams]
        cells += [f"{s['level'].get(l, {}).get('acc', 0) * 100:.0f}%" for l in LEVELS]
        lines.append(f"| {m}{' (partial)' if s['answered'] < len(tasks) else ''} | {s['answered']}/{len(tasks)} | {s['overall']['acc'] * 100:.1f}% | {lo * 100:.0f}-{hi * 100:.0f}% | " + " | ".join(cells) + " |")
    part = [m for m in models if summary["models"][m]["answered"] < len(tasks)]
    if part:
        lines += ["", "Partial runs (" + ", ".join(part) + ") stopped at the API free-tier daily request cap. "
                  "Their scores cover only the tasks answered, so compare them with care: the wide CI shows the uncertainty."]
    lines += ["", f"Tasks every model got wrong: {len(all_fail)}; tasks every model got right: "
                  f"{summary['all_models_correct']} of {len(common)}."]
    (out / "findings.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
