"""Pipeline tests, including mutation tests for the independent checker.

Run: python -m pytest -q
"""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from gaugebench.checker import answer_matches, check_gauge, recompute_answer
from gaugebench.evaluate import parse_answer
from gaugebench.generate import build_task, generate, validate
from gaugebench.render import SCALES, GaugeSpec, camera, draw_gauge
from gaugebench.tasks import FAMILIES


@pytest.fixture(scope="module")
def small_set(tmp_path_factory):
    out = tmp_path_factory.mktemp("set")
    log = generate(25, 11, out)
    tasks = [json.loads(l) for l in open(out / "tasks.jsonl", encoding="utf-8")]
    return out, log, tasks


def test_generation_is_deterministic(tmp_path):
    a = generate(10, 5, tmp_path / "a")
    b = generate(10, 5, tmp_path / "b")
    ta = (tmp_path / "a" / "tasks.jsonl").read_text()
    tb = (tmp_path / "b" / "tasks.jsonl").read_text()
    assert ta == tb and a["accepted"] == b["accepted"] == 10


def test_every_family_and_level_present(small_set):
    _, log, tasks = small_set
    assert set(log["by_family"]) == set(FAMILIES)
    assert set(log["by_level"]) == {"clean", "field", "harsh"}


def test_all_accepted_tasks_pass_checker_again(small_set):
    out, _, tasks = small_set
    for t in tasks:
        assert validate(t, out / t["image"])["ok"], t["id"]


@pytest.mark.parametrize("fam", list(FAMILIES))
@pytest.mark.parametrize("level", [0, 1, 2])
def test_answers_are_unambiguous(fam, level):
    rng = np.random.default_rng(100 + level)
    for _ in range(5):
        _, _, ans, metas, _ = FAMILIES[fam](rng, level)
        if fam == "zone_status":
            v, minor = metas[0]["value"], metas[0]["scale"]["minor"]
            assert all(abs(v - z[1]) >= minor - 1e-9 for z in metas[0]["zones"][:-1])
        if fam == "alarm_threshold":
            assert abs(metas[0]["value"] - ans["threshold"]) >= 1.5 * metas[0]["scale"]["minor"] - 1e-9
        if fam == "compare_pair":
            f = [(m["value"] - m["scale"]["vmin"]) / (m["scale"]["vmax"] - m["scale"]["vmin"]) for m in metas]
            assert abs(f[0] - f[1]) >= 0.12


# ---------------------------------------------------------------- mutation tests
# A checker is only useful if it FAILS on broken data. Each test below
# deliberately breaks the pipeline and asserts the checker catches it.

def _gauge(value, level, seed=1, sc=SCALES[0], needle="red"):
    rng = np.random.default_rng(seed)
    spec = GaugeSpec(sc, value, needle=needle)
    img, geom = draw_gauge(spec)
    img, geom = camera(img, geom, rng, level)
    return img, spec.to_meta(), geom


@pytest.mark.parametrize("level", [0, 1, 2])
def test_mutation_wrong_reference_value_is_rejected(level):
    img, meta, geom = _gauge(6.2, level)
    assert check_gauge(img, meta, geom)["ok"]
    for delta in (0.4, -0.4, 1.0, 2.5):  # 2x, 4x, 10x tolerance
        bad = dict(meta, value=meta["value"] + delta)
        assert not check_gauge(img, bad, geom)["ok"], delta


def test_mutation_wrong_scale_is_rejected():
    img, meta, geom = _gauge(6.2, 0)
    bad = json.loads(json.dumps(meta))
    bad["scale"]["vmax"] = 16  # labels say 0-10, metadata says 0-16
    assert not check_gauge(img, bad, geom)["ok"]


def test_mutation_wrong_camera_transform_is_rejected():
    img, meta, geom = _gauge(3.0, 1, seed=4)
    bad = dict(geom, affine=np.eye(3).tolist())  # pretend no rotation happened
    r = check_gauge(img, meta, geom)
    assert r["ok"]
    assert not check_gauge(img, meta, bad)["ok"]  # measured in the wrong frame


def test_mutation_needle_removed_is_rejected():
    img, meta, geom = _gauge(5.0, 0)
    arr = np.asarray(img).copy()
    face = np.array([248, 246, 240])
    mask = (np.abs(arr.astype(int) - np.array([205, 25, 25])).sum(axis=2) < 120)
    arr[mask] = face
    r = check_gauge(Image.fromarray(arr), meta, geom)
    assert not r["ok"]


def test_mutation_flipped_choice_answers_are_rejected(small_set):
    _, _, tasks = small_set
    for t in tasks:
        if t["answer"]["type"] != "choice":
            continue
        rec = recompute_answer(t, t["validation"]["measured"])
        assert answer_matches(t["answer"], rec)
        others = [o for o in t["answer"]["options"] if o != t["answer"]["value"]]
        assert not answer_matches(t["answer"], others[0])


# ---------------------------------------------------------------- scoring

@pytest.mark.parametrize("text,ans,exp", [
    ('{"answer": 6.4}', {"type": "number", "value": 6.4, "tol": 0.1}, 6.4),
    ("```json\n{\"answer\": \"-2.5\"}\n```", {"type": "number", "value": -2.5, "tol": 0.1}, -2.5),
    ("The needle reads about 120 psi", {"type": "number", "value": 120, "tol": 2.5}, 120.0),
    ('{"answer": "Amber"}', {"type": "choice", "value": "amber", "options": ["green", "amber", "red"]}, "amber"),
    ("green or amber", {"type": "choice", "value": "amber", "options": ["green", "amber", "red"]}, None),
])
def test_parse_answer(text, ans, exp):
    assert parse_answer(text, ans) == exp


def test_number_tolerance_edges():
    a = {"type": "number", "value": 5.0, "tol": 0.1}
    assert answer_matches(a, 5.1) and answer_matches(a, 4.9)
    assert not answer_matches(a, 5.11) and not answer_matches(a, None)
