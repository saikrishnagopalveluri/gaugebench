# GaugeBench: a self-checking task factory for analog gauge reading

Innodata AI Hackathon, Track 2 (Visual Task Factory).

GaugeBench generates photos of industrial analog gauges and asks multimodal
models practical maintenance questions about them. It also checks its own
answer key: every task is validated by an independent pixel checker before it
is accepted. Nothing in the pipeline asks an ML model what the right answer is.

```
seeded spec  ->  render gauge  ->  camera damage  ->  save JPEG
                                                       |
     reference answer  <---- must agree ---->  pixel checker re-measures needle
                                                       |
                                     accepted task (image + question + answer)
```

## Why gauges

Plants still run on analog dials. Reading one sounds easy, but it needs fine
angle perception, scale arithmetic and reading small markings under glare and
odd camera angles. Answers are numbers or fixed choices, so scoring is exact
and there is no LLM judge.

## Task families (30 tasks each in v1)

| Family | Question | Answer | Ambiguity guard |
|---|---|---|---|
| `read_value` | What does the needle read? | number, tolerance = half a minor tick | value on a quarter-tick grid |
| `zone_status` | Which coloured band is the needle in? | green / amber / red | at least 1 minor tick from any band edge |
| `setpoint_delta` | Reading minus the setpoint marker | signed number | setpoint drawn on the rim, no value printed |
| `alarm_threshold` | Should a "trip above X" alarm fire? | yes / no | at least 1.5 minor ticks from the threshold |
| `compare_pair` | Two gauges, different scales: which is closer to full scale? | left / right | fractions differ by at least 0.12 |

8 real-world scales (bar, psi, °C, kPa, MPa; ranges from -1..1.5 bar to 0..600
psi), three needle colours, coloured zones and setpoint markers.

## Capture levels

Each task is rendered at one of three levels, 50 tasks each:

* **clean**: straight-on render.
* **field**: small rotation and shear, mild glare, noise, light blur, JPEG.
* **harsh**: stronger perspective-like shear, low light, strong glare streak,
  heavier noise/blur, JPEG quality down to about 45.

The exact affine transform is stored with each task, so the checker can measure
in the gauge's own frame.

## Validation: how the answer key is checked

`gaugebench/checker.py` re-measures the needle from the **final saved JPEG**,
after all the camera damage, using classical image processing only:

1. Map pixels back into gauge coordinates with the inverse of the stored transform.
2. Look only at an annulus (0.18R to 0.54R) that the needle crosses but tick labels do not, skipping the bottom area where units are printed.
3. Mark pixels clearly darker than the dial face, find the dominant direction with a 2 degree histogram, then take a weighted circular mean within ±12 degrees.
4. Convert the angle back to a value using the printed scale and compare with the reference value.

A task is accepted only if the needle is visible (enough pixels), the needle
explains at least 60% of the dark pixels (no clutter), and the measured value is
within half a minor tick of the reference. For choice tasks the answer is then
**recomputed from the measured values alone** and must match the stored answer.

v1 run: `150 accepted / 150 attempts`, generated in about 75 seconds with seed 2026.
The full log is in `runs/v1/generation_log.json`.

## Mutation testing (does the checker catch broken data?)

A checker that never fails proves nothing, so `tests/test_pipeline.py`
deliberately breaks the pipeline and asserts the checker rejects the result:

| Mutation | Expected | Result |
|---|---|---|
| Reference value shifted by 2x, 4x, 10x tolerance (all 3 levels) | reject | rejected |
| Metadata scale says 0-16 while the dial prints 0-10 | reject | rejected |
| Camera transform replaced by identity | reject | rejected |
| Needle painted out of the image | reject | rejected |
| Choice answer flipped to another option | reject | rejected |

Other tests: same seed gives byte-identical `tasks.jsonl`; every accepted task
passes the checker again; ambiguity margins hold for every family and level;
answer parsing and tolerance edges. **31 tests, all passing** (`python -m pytest -q`).

## Results (v1, 150 tasks)

Full table, charts and failure gallery: `runs/v1/report/`. Models were called
through the Gemini API at temperature 0 with one image and the question.

See `runs/v1/report/findings.md` for the current numbers. gemini-3.5-flash-lite and
gemma-4-31b-it answered all 150 tasks. gemini-3.5-flash is a **partial run** (23 of 150):
the free API tier allows 20 Flash requests a day, so its score has a wide CI and is not
directly comparable. Main observations:

* **Reading the dial is not the hard part; using it is.** gemini-3.5-flash-lite
  reads the value correctly 70% of the time but gets `setpoint_delta` right only
  30% of the time. Models misplace the setpoint triangle on the scale even when
  the needle reading is close (example: `failures/set-0002.png`, truth +32.5,
  all three models said ±10).
* **Banded and yes/no questions are close to solved** (zone band 97%, alarm
  100%), because the margins give a few ticks of slack.
* **Camera damage hurt less than expected.** Clean, field and harsh accuracy
  are within a couple of points for flash-lite. Errors come from scale
  reasoning, not from pixels being hard to see.
* Typical reading error is under one minor tick, but about 5% of answers are off
  by 5 or more ticks: usually a wrong major-tick interval or a misread label.

## Run it

```bash
pip install -r requirements.txt
python -m gaugebench.generate --n 150 --seed 2026 --out runs/v1
python -m pytest -q
export GEMINI_API_KEY=...        # or put it in .env
python -m gaugebench.evaluate --tasks runs/v1 --model gemini-3.5-flash-lite --rpm 8
python -m gaugebench.report --tasks runs/v1
```

Evaluation is resumable: rerunning skips tasks that already have a result.

## Layout

```
gaugebench/render.py    gauge drawing, scales, camera damage
gaugebench/tasks.py     five task families and ambiguity guards
gaugebench/checker.py   independent pixel checker and answer recomputation
gaugebench/generate.py  seeded generation with validation and a rejection log
gaugebench/evaluate.py  model calls, answer parsing, scoring
gaugebench/report.py    accuracy tables, Wilson intervals, charts, failure gallery
scripts/visualize_check.py  draws the checker's measured needle over task images
TECHNICAL.md            design decisions, assumptions, models and tools declared
Dockerfile              tests + fresh generation in a clean container
tests/                  pipeline and mutation tests
runs/v1/                sample task set, model outputs and report
```

## Limits

* Gauges are rendered, not photographed. The camera model adds realistic
  damage, but real dials have parallax, scratched glass and reflections that are
  not modelled yet.
* The checker measures the needle direction only. It does not read printed
  labels, so it trusts that the renderer printed the scale it was given (the
  wrong-scale mutation test covers the metadata side of this).
* 150 tasks gives wide confidence intervals per family (about ±15 points);
  the generator scales to thousands of tasks in minutes if needed.
