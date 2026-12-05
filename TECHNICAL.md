# GaugeBench technical explanation

## Problem and why it matters

Maintenance staff, inspection robots and phone-based field apps all need to read
analog gauges (pressure, temperature) from photos. A wrong reading can mean a
missed alarm. GaugeBench measures how well multimodal models do this. It goes
past "what number is it" to the decisions people actually make from a gauge:
which band it is in, whether an alarm should trip, how far it is from the
setpoint, and which of two gauges is closer to its limit.

## Design decisions

1. **Procedural rendering, not scraped photos.** Every image comes from a
   known spec, so the true answer is known exactly, licensing is clean, and the
   set can be regenerated or scaled from a seed.
2. **Independent validation instead of trusting the generator.** The renderer
   and the checker share only the scale definition (value to angle). The
   checker measures the needle again from the final JPEG with classical vision
   (inverse affine, annulus mask, dark-pixel histogram, circular mean). If the
   renderer, camera model, metadata or answer logic is wrong, the checker
   disagrees and the task is rejected. Rejections are counted per reason in
   `generation_log.json`.
3. **Ambiguity guards at generation time.** Values are kept away from band edges
   (at least 1 minor tick), alarm thresholds (at least 1.5 minor ticks) and
   near-ties between gauges (fraction difference at least 0.12). Numeric answers
   carry an explicit tolerance of half a minor tick, which is how a person would
   be graded.
4. **Five task families with different reasoning.** Direct reading, band
   classification, arithmetic against a drawn marker, rule application, and
   cross-gauge comparison with different units. These differ in the skill being
   tested, not only in wording.
5. **Three capture levels** so that results show whether errors come from
   perception (pixels) or from reasoning (scale and arithmetic).
6. **Exact scoring, no LLM judge.** Answers are numbers or fixed options.
   Parsing is lenient on format (JSON, code fences, prose) and strict on content:
   if a reply names two options, it is scored as unparsed.
7. **Determinism.** One seed fixes the whole run. A test checks that two runs
   with the same seed produce byte-identical `tasks.jsonl`.

## Assumptions

* Gauges follow the common industrial layout: 270 degree sweep, start at
  lower-left, clockwise increasing values.
* Camera damage is modelled as an affine transform plus photometric effects.
  Lens distortion and parallax between needle and dial are not modelled.
* The printed tick labels match the scale metadata. The renderer prints labels
  from the same object, and the wrong-scale mutation test shows the checker
  rejects a mismatch between metadata and image.

## Reused components

* numpy, Pillow, matplotlib, pytest. No pretrained models, datasets or
  external images are used in generation or validation.
* Fonts: system Arial on Windows, DejaVu Sans in the Docker image. The images
  differ slightly between the two, but every image is checked again, so the
  answer key stays valid on both.

## Models evaluated

Called through the Google Gemini API (free tier), temperature 0, one image per
request, no system tricks beyond asking for JSON:

* gemini-3.5-flash-lite
* gemini-3.5-flash
* gemma-4-31b-it

These were picked because they are vision-capable and available on the free
tier in the hackathon window. The evaluator is model-agnostic: `--model` takes
any Gemini API model name.

## Tools declared

* Python 3.12 / 3.13.
* The pipeline code was written with the help of an AI coding assistant
  (Claude Code). No AI model is used anywhere in task generation or validation.

## Validation evidence

* `tests/test_pipeline.py`: 31 tests, including 5 mutation tests (wrong value,
  wrong scale, wrong camera transform, needle removed, flipped choice).
* `runs/v1/generation_log.json`: 150 accepted of 150 attempts, per-family
  and per-level counts.
* `runs/v1/report/`: accuracy by family and level with Wilson 95% intervals,
  reading-error histogram in minor ticks, and a gallery of tasks every model got
  wrong.

## Repeatability

```bash
docker build -t gaugebench .
docker run --rm gaugebench          # tests, then generates and validates 150 tasks
```

Note: Docker was not available on the development laptop, so the image itself
was not built there. The Linux font path was checked by forcing DejaVu Sans
locally: seed 99, 60 accepted of 61 attempts, 1 rejected (`read_value/harsh:
needle not visible`), which is the checker filtering a bad image as intended.

Model evaluation needs a key and is run outside the default container command:

```bash
docker run --rm -e GEMINI_API_KEY=... gaugebench \
  python -m gaugebench.evaluate --tasks runs/v1 --model gemini-3.5-flash-lite --rpm 8
```
