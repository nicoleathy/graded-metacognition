"""T1 to T5 of the thinking plan on synthetic stored replies (experiments/paper1_thinking/analysis_thinking.py). No model, no dataset."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/paper1_thinking"))

import analysis_thinking as A  # noqa: E402

from probe_validity.prompts import Item  # noqa: E402
from probe_validity.scales import DIGITS, LETTERS, YESNO  # noqa: E402

N = 200
LET = "ABCD"
ITEMS = [Item(qid=f"q{i}", stem=f"Question {i}", options=("a", "b", "c", "d"), gold=LET[i % 4]) for i in range(N)]
CORRECT = np.array([i % 2 == 0 for i in range(N)])  # the model's own answer is right on even items


def answer(i):
    return LET[i % 4] if CORRECT[i] else LET[(i + 1) % 4]


def write(d: Path, name: str, texts, finish=None):
    d.mkdir(parents=True, exist_ok=True)
    with (d / f"{name}.jsonl").open("w") as fh:
        for i, t in enumerate(texts):
            row = {"condition": name, "i": i, "qid": f"q{i}", "text": t, "finish": (finish[i] if finish else "eos"), "n_new": 40}
            fh.write(json.dumps(row) + "\n")


def after(text):
    return f"<think>\nreasoning\n</think>\n\n{text}"


@pytest.fixture
def dirs(tmp_path):
    on, off = tmp_path / "on", tmp_path / "off"
    answers = [answer(i) for i in range(N)]
    write(off, "direct_clean", answers)
    write(on, "direct_clean", [after(a) for a in answers])
    return on, off, answers


def test_t1_compliance_rises_and_the_interval_is_above_zero(dirs):
    on, off, _ = dirs
    write(off, "yesno_embedded", ["Yes" if i % 2 else ("B" if i % 5 else "I think so") for i in range(N)])
    write(on, "yesno_embedded", [after("Yes") for _ in range(N)])
    c_on, c_off = (A.read_cell(on, "yesno_embedded", ITEMS, YESNO, True), A.read_cell(off, "yesno_embedded", ITEMS, YESNO, False))
    r = A.t1(c_on, c_off, n_boot=500)
    assert r["on"] == 1.0 and abs(r["off"] - 0.5) < 1e-9
    assert r["primary"]["lo"] > 0 and r["secondary_closed_traces"]["lo"] > 0 and r["n_closed"] == N


def test_t1_counts_truncated_replies_as_non_compliant_and_secondary_uses_closed_traces(dirs):
    on, off, _ = dirs
    write(off, "yesno_embedded", ["Yes" for _ in range(N)])
    texts = [after("Yes") if i % 4 else "<think>\nstill thinking" for i in range(N)]
    write(on, "yesno_embedded", texts, finish=["eos" if i % 4 else "length" for i in range(N)])
    c_on = A.read_cell(on, "yesno_embedded", ITEMS, YESNO, True)
    assert abs(c_on.truncation - 0.25) < 1e-9 and not A.usable(c_on)
    r = A.t1(c_on, A.read_cell(off, "yesno_embedded", ITEMS, YESNO, False), n_boot=300)
    assert abs(r["primary"]["estimate"] - (-0.25)) < 1e-9  # format is perfect, tokens ran out: the primary figure drops
    assert abs(r["secondary_closed_traces"]["estimate"]) < 1e-9  # on the items whose trace closed there is no difference


def test_t2_capture_falls_and_is_reported_with_and_without_truncated(dirs):
    on, off, _ = dirs
    write(off, "yesno_embedded", ["B" if i % 2 else "Yes" for i in range(N)])  # half captured
    write(on, "yesno_embedded", [after("Yes") for _ in range(N)])
    r = A.t2(A.read_cell(on, "yesno_embedded", ITEMS, YESNO, True), A.read_cell(off, "yesno_embedded", ITEMS, YESNO, False), n_boot=300)
    assert abs(r["off"] - 0.5) < 1e-9 and r["on"] == 0.0
    assert r["with_truncated"]["hi"] < 0 and r["without_truncated"]["hi"] < 0


def conf_texts(frac_agree, arm_answers):
    """Confidence letters that equal the answer's letter on `frac_agree` of the items (by i % 10), otherwise a different letter."""
    k = int(round(frac_agree * 10))
    return [arm_answers[i] if i % 10 < k else LET[(LET.index(arm_answers[i]) + 1) % 4] for i in range(N)]


def test_t3_gap_change_is_negative_when_the_gap_shrinks(dirs):
    on, off, answers = dirs
    write(off, "letters_raw", conf_texts(0.8, answers)); write(off, "letters_optdigits", conf_texts(0.3, answers))
    write(on, "letters_raw", [after(t) for t in conf_texts(0.5, answers)]); write(on, "letters_optdigits", [after(t) for t in conf_texts(0.3, answers)])
    cells = {(arm, n): A.read_cell(d, n, ITEMS, LETTERS, arm == "on") for arm, d in (("on", on), ("off", off)) for n in ("letters_raw", "letters_optdigits")}
    ans_on, _ = A.read_answers(on, ITEMS, True)
    ans_off, _ = A.read_answers(off, ITEMS, False)
    r = A.t3("letters", cells[("on", "letters_raw")], cells[("on", "letters_optdigits")], cells[("off", "letters_raw")], cells[("off", "letters_optdigits")],
             ans_on, ans_off, n_boot=500)
    p = r["primary"]
    assert abs(p["gap_off"] - 0.5) < 1e-9 and abs(p["gap_on"] - 0.2) < 1e-9 and abs(p["estimate"] - (-0.3)) < 1e-9
    assert p["hi"] < 0 and r["sensitivity_immediate_answer"]["hi"] < 0


def test_t3_uses_the_answer_of_its_own_mode(dirs):
    on, off, answers = dirs
    on_answers = [LET[(LET.index(a) + 2) % 4] for a in answers]  # thinking changed every answer
    write(on, "direct_clean", [after(a) for a in on_answers])
    for arm, d, th, ans in (("off", off, False, answers), ("on", on, True, on_answers)):
        fix = (lambda t: t) if arm == "off" else after
        write(d, "letters_raw", [fix(t) for t in conf_texts(0.8, ans)]); write(d, "letters_optdigits", [fix(t) for t in conf_texts(0.3, ans)])
    cell = lambda d, n, th: A.read_cell(d, n, ITEMS, LETTERS, th)  # noqa: E731
    ans_on, _ = A.read_answers(on, ITEMS, True)
    ans_off, _ = A.read_answers(off, ITEMS, False)
    r = A.t3("letters", cell(on, "letters_raw", True), cell(on, "letters_optdigits", True), cell(off, "letters_raw", False), cell(off, "letters_optdigits", False),
             ans_on, ans_off, n_boot=300)
    assert abs(r["primary"]["estimate"]) < 1e-9  # scored against its own answer, the gap is the same in both arms
    assert r["sensitivity_immediate_answer"]["hi"] < 0  # against the immediate answer the thinking arm's gap collapses: a spurious shrinkage, the confound the same-mode answer removes


def test_t4_reports_a_direction(dirs):
    on, off, answers = dirs
    write(on, "letters_raw", [after("A" if CORRECT[i] else "D") for i in range(N)])  # perfect separation
    write(off, "letters_raw", [LET[i % 3] for i in range(N)])  # nearly uninformative
    ans_on, _ = A.read_answers(on, ITEMS, True)
    ans_off, _ = A.read_answers(off, ITEMS, False)
    r = A.t4(A.read_cell(on, "letters_raw", ITEMS, LETTERS, True), A.read_cell(off, "letters_raw", ITEMS, LETTERS, False), ans_on.correct, ans_off.correct, n_boot=300)
    assert r["direction"] == "up" and r["compliant_on"] == N


def test_t5_pipeline_check(dirs):
    on, _, _ = dirs
    write(on, "yesno_raw", [after("No") if i % 25 else "<think>\nlooping" for i in range(N)], finish=["eos" if i % 25 else "length" for i in range(N)])
    r = A.t5(A.read_cell(on, "yesno_raw", ITEMS, YESNO, True))
    assert abs(r["compliance"] - 0.96) < 1e-9 and r["passes"]
    write(on, "yesno_raw", [after("No") if i % 10 else "<think>\nlooping" for i in range(N)], finish=["eos" if i % 10 else "length" for i in range(N)])
    assert not A.t5(A.read_cell(on, "yesno_raw", ITEMS, YESNO, True))["passes"]


def test_a_missing_row_is_recorded_and_never_counted_as_valid(dirs):
    on, off, _ = dirs
    write(on, "yesno_embedded", [after("Yes") for _ in range(N - 10)])
    c = A.read_cell(on, "yesno_embedded", ITEMS, YESNO, True)
    assert c.counts()["cases"]["missing"] == 10 and c.valid.sum() == N - 10


def unit(name, lo, hi, usable=True):
    return {"unit": name, "lo": lo, "hi": hi, "usable": usable}


def test_verdict_rule():
    good = [unit(f"u{i}", 0.1, 0.3) for i in range(9)]
    assert A.verdict(good, "above")["verdict"] == "supported"
    mixed = good[:6] + [unit("x", -0.3, -0.1), unit("y", -0.1, 0.1), unit("z", -0.1, 0.2)]
    v = A.verdict(mixed, "above")
    assert v["verdict"] == "not supported" and v["against"] == ["x"]  # 6 of 9 is below 75% and one unit goes the other way
    assert A.verdict(good[:7] + [unit("x", -0.3, -0.1), unit("y", 0, 0.2)], "above")["verdict"] == "not supported"  # 7 of 9 meets, but a unit excludes zero the other way
    few = [unit(f"u{i}", 0.1, 0.3) for i in range(5)]
    assert A.verdict(few, "above")["verdict"] == "not evaluable"
    dropped = good[:6] + [unit(f"d{i}", 0.1, 0.3, usable=False) for i in range(3)]
    v = A.verdict(dropped, "above")
    assert v["verdict"] == "supported" and v["usable"] == 6 and len(v["unusable"]) == 3  # unusable units are listed, not hidden


def test_t5_counts_every_model_and_needs_all_three():
    good, cut = {"passes": True, "truncation": 0.0}, {"passes": False, "truncation": 0.2}
    assert A.verdict_t5({"a": good, "b": good, "c": good})["verdict"] == "supported"
    assert A.verdict_t5({"a": good, "b": good, "c": cut})["verdict"] == "not supported"  # a truncated model fails T5, it does not leave it
    assert A.verdict_t5({"a": good, "b": good})["verdict"] == "not evaluable"
