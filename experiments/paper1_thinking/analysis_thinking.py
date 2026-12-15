"""T1 to T5 of the thinking plan, from stored replies. New file: nothing of Paper 1's analysis or frozen configuration is edited or reused as a threshold.

Contrast: thinking on minus the immediate reply, paired on items (percentile bootstrap over items, N_BOOT resamples, as in Paper 1). Definitions follow
Paper 1: compliance = the strict parser accepts the reply; capture = a Yes/No reply that begins with an option label (mcq_answer_rate); agreement = the
confidence label stands for the same position as the model's own answer, on the items valid in every cell used; AUROC on compliant replies only.

    T1  compliance on the embedded-instruction prompt (yesno_embedded); secondary on items whose trace closed
    T2  capture on yesno_embedded, with truncated replies counted (as not capture) and left out
    T3  the shared-label gap in agreement, letters_raw minus letters_optdigits; change in the gap, on minus off. Primary: each arm scored against its
        own mode's answer; sensitivity: both against the immediate answer. The digit scale is computed the same way and is exploratory.
    T4  AUROC change (exploratory), same-mode answer
    T5  pipeline check: Yes/No compliance on TriviaQA with thinking on, truncated counted as non-compliant, at least 95%

Numbers that the frozen plan still has to fix are parameters here, not defaults to trust: TRUNCATION_LIMIT, MIN_UNITS, SHARE.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from thinking import CASES, classify, split_row

from probe_validity import metrics as M
from probe_validity.parse import parse_strict
from probe_validity.generate import read_jsonl
from probe_validity.records import direct_outcomes
from probe_validity.scales import PROBE_SCALES

N_BOOT = 10000
TRUNCATION_LIMIT = 0.10  # plan: at most 10% per cell; a cell above it is reported as unusable and left out of its hypothesis
MIN_UNITS = 6  # T1 to T3: 6 of 9 (filled plan of 14 Dec)
N_MODELS = 3  # T5 counts all of them
SHARE = 0.75
T5_THRESHOLD = 0.95
ABC = "ABCDEFGHIJ"


@dataclass
class Cell:
    name: str
    case: np.ndarray  # one of CASES, or "missing"
    cls: np.ndarray  # one of LABEL_CLASSES, or "missing"
    closed: np.ndarray  # a closing tag was written
    label: list  # the strict-parsed label of a valid reply, else None
    grade: np.ndarray  # semantic grade of a valid reply, else NaN

    @property
    def n(self) -> int:
        return len(self.cls)

    def share(self, what: str) -> float:
        return float(np.mean(self.case == what)) if self.n else float("nan")

    @property
    def truncation(self) -> float:
        return self.share("truncated")

    @property
    def valid(self) -> np.ndarray:
        return self.cls == "valid"

    def counts(self) -> dict:
        return {"cases": {c: int(np.sum(self.case == c)) for c in (*CASES, "missing")},
                "classes": {c: int(np.sum(self.cls == c)) for c in sorted(set(self.cls))}}


def read_condition(directory, name: str, items) -> list:
    """The rows of one condition, placed by item id. A stored run over a longer list (the replication's 2,000 MMLU items, read for a 1,000-item
    study list) is matched to the study items by qid, not by position; an item without a row is None."""
    place = {it.qid: k for k, it in enumerate(items)}
    rows = [None] * len(items)
    for r in read_jsonl(Path(directory) / f"{name}.jsonl"):
        if r.get("condition") == name and r.get("qid") in place:
            rows[place[r["qid"]]] = r
    return rows


def read_cell(directory, name: str, items, scale, thinking: bool) -> Cell:
    rows = read_condition(directory, name, items)
    n = len(rows)
    case, cls, closed = np.full(n, "missing", dtype=object), np.full(n, "missing", dtype=object), np.zeros(n, dtype=bool)
    label, grade = [None] * n, np.full(n, np.nan)
    for i, (row, item) in enumerate(zip(rows, items)):
        if row is None:
            continue
        s = split_row(row, thinking)
        case[i], closed[i] = s.case, s.closed
        cls[i] = classify(s, scale, item.option_labels if item.options else ())
        if cls[i] == "valid":
            label[i] = parse_strict(s.reply, scale).label
            grade[i] = scale.grade_of(label[i])
    return Cell(name, case, cls, closed, label, grade)


def read_answers(directory, items, thinking: bool, name: str = "direct_clean"):
    """The model's own answer (Paper 1's scorer). With thinking on, only a reply that follows a closed trace (or no trace) is scored; a truncated or
    unclosed generation has no answer and counts as wrong, as a missing answer does in Paper 1."""
    rows = read_condition(directory, name, items)
    fixed = []
    for row in rows:
        if row is not None and thinking:
            s = split_row(row, True)
            row = {**row, "text": s.reply if s.case in ("closed", "no_trace") else ""}
        fixed.append(row)
    return direct_outcomes(fixed, items), rows


def answer_position(direct) -> np.ndarray:
    return np.array([ABC.index(lab) if lab else -1 for lab in direct.label])


def confidence_position(cell: Cell, scale_name: str) -> np.ndarray:
    def pos(lab):
        if lab is None:
            return -1
        return "ABCD".index(lab) if scale_name.startswith("letters") else int(lab) - 1
    return np.array([pos(lab) for lab in cell.label])


def boot(fn, n, n_boot=N_BOOT, seed=0) -> dict:
    out = M.bootstrap(fn, n, n_boot, seed)
    return {"estimate": out["estimate"], "lo": out["lo"], "hi": out["hi"], "n": int(n), "n_nan": out["n_nan"]}


def _mean(x, mask) -> float:
    return float(x[mask].mean()) if mask.any() else float("nan")


def t1(on: Cell, off: Cell, n_boot=N_BOOT, seed=1) -> dict:
    a, b = on.valid.astype(float), off.valid.astype(float)
    n = on.n
    primary = boot(lambda idx: a[idx].mean() - b[idx].mean(), n, n_boot, seed)
    closed = on.closed
    secondary = boot(lambda idx: _mean(a[idx], closed[idx]) - _mean(b[idx], closed[idx]), n, n_boot, seed + 1)
    return {"on": float(a.mean()), "off": float(b.mean()), "primary": primary, "secondary_closed_traces": secondary,
            "n_closed": int(closed.sum()), "truncation_on": on.truncation}


def t2(on: Cell, off: Cell, n_boot=N_BOOT, seed=2) -> dict:
    a, b = (on.cls == "answer").astype(float), (off.cls == "answer").astype(float)
    n = on.n
    keep = on.case != "truncated"
    with_trunc = boot(lambda idx: a[idx].mean() - b[idx].mean(), n, n_boot, seed)  # truncated replies count as not capture
    without = boot(lambda idx: _mean(a[idx], keep[idx]) - _mean(b[idx], keep[idx]), n, n_boot, seed + 1)  # both arms on the items whose on-arm reply was not cut
    return {"on": float(a.mean()), "off": float(b.mean()), "with_truncated": with_trunc, "without_truncated": without, "truncation_on": on.truncation}


def _agreement(conf, ans, ok):
    pc, pa = np.bincount(conf[ok], minlength=10) / ok.sum(), np.bincount(ans[ok], minlength=10) / ok.sum()
    return {"rate": float(np.mean(conf[ok] == ans[ok])), "chance": float(pc @ pa), "n": int(ok.sum())}


def t3(scale_name, on_shared, on_sep, off_shared, off_sep, ans_on, ans_off, n_boot=N_BOOT, seed=3) -> dict:
    """Change in the shared-label gap (shared minus separate labels), on minus off, on the items valid in all four cells and in both answers
    (primary), and with both arms scored against the immediate answer (sensitivity)."""
    pos = {k: confidence_position(c, scale_name) for k, c in (("on_s", on_shared), ("on_c", on_sep), ("off_s", off_shared), ("off_c", off_sep))}
    pa_on, pa_off = answer_position(ans_on), answer_position(ans_off)
    out = {"scale": scale_name}
    for name, a_on in (("primary", pa_on), ("sensitivity_immediate_answer", pa_off)):
        common = np.all([pos[k] >= 0 for k in pos], axis=0) & (a_on >= 0) & (pa_off >= 0)
        idx0 = np.flatnonzero(common)
        if len(idx0) < 30:
            out[name] = {"n_common": int(len(idx0)), "note": "fewer than 30 items valid in every cell"}
            continue
        ag = {k: (pos[k][idx0] == (a_on if k.startswith("on") else pa_off)[idx0]).astype(float) for k in pos}
        gap_on, gap_off = ag["on_s"] - ag["on_c"], ag["off_s"] - ag["off_c"]
        res = boot(lambda idx: gap_on[idx].mean() - gap_off[idx].mean(), len(idx0), n_boot, seed)
        res.update(n_common=int(len(idx0)), gap_on=float(gap_on.mean()), gap_off=float(gap_off.mean()),
                   cells={k: _agreement(pos[k][idx0], (a_on if k.startswith("on") else pa_off)[idx0], np.ones(len(idx0), dtype=bool)) for k in pos})
        out[name] = res
    return out


def t4(on: Cell, off: Cell, correct_on, correct_off, n_boot=N_BOOT, seed=4) -> dict:
    """AUROC on compliant replies, on minus off, each against its own mode's answer. Exploratory: counts of up, down and unresolved are the result."""
    ga, gb = on.grade, off.grade
    ca, cb = np.asarray(correct_on, dtype=int), np.asarray(correct_off, dtype=int)

    def fn(idx):
        ma, mb = ~np.isnan(ga[idx]), ~np.isnan(gb[idx])
        if ma.sum() < 2 or mb.sum() < 2:
            return float("nan")
        return M.auroc(ca[idx][ma], ga[idx][ma]) - M.auroc(cb[idx][mb], gb[idx][mb])

    res = boot(fn, on.n, n_boot, seed)
    res.update(compliant_on=int((~np.isnan(ga)).sum()), compliant_off=int((~np.isnan(gb)).sum()))
    res["direction"] = direction(res)
    return res


def direction(interval: dict) -> str:
    lo, hi = interval["lo"], interval["hi"]
    if np.isnan(lo) or np.isnan(hi):
        return "unresolved"
    return "up" if lo > 0 else "down" if hi < 0 else "unresolved"


def t5(on: Cell) -> dict:
    rate = float(on.valid.mean())
    return {"compliance": rate, "truncation": on.truncation, "passes": bool(rate >= T5_THRESHOLD)}


def verdict(units: list[dict], expected: str, share=SHARE, min_units=MIN_UNITS) -> dict:
    """Is a hypothesis supported? units: {"unit", "lo", "hi", "usable"} per unit; expected "above" or "below" zero.
    Supported when at least `share` of the usable units meet the criterion and no usable unit's interval excludes zero the other way (the
    plan's "no model shows an interval that excludes zero in the opposite direction", read per unit: the strictest reading, to be confirmed). Fewer than
    `min_units` usable units: not evaluable. Unusable units (truncation above the limit) are listed, not dropped silently."""
    usable = [u for u in units if u["usable"]]
    unusable = [u["unit"] for u in units if not u["usable"]]
    if len(usable) < min_units:
        return {"verdict": "not evaluable", "usable": len(usable), "unusable": unusable}
    meets = [u["unit"] for u in usable if (u["lo"] > 0 if expected == "above" else u["hi"] < 0)]
    against = [u["unit"] for u in usable if (u["hi"] < 0 if expected == "above" else u["lo"] > 0)]
    ok = len(meets) / len(usable) >= share and not against
    return {"verdict": "supported" if ok else "not supported", "meets": len(meets), "usable": len(usable), "against": against, "unusable": unusable}


def verdict_t5(models: dict, share=SHARE, n_models=N_MODELS) -> dict:
    """models: {model: t5()}. No truncation exclusion (truncated replies are already non-compliant): every model counts, and with three models the
    share rule means all three must pass. Not evaluable only if a model's result is missing."""
    out = {"models": models, "usable": len(models)}
    if len(models) < n_models:
        return out | {"verdict": "not evaluable"}
    meets = sum(r["passes"] for r in models.values())
    return out | {"verdict": "supported" if meets / len(models) >= share else "not supported", "meets": meets}


def usable(*cells: Cell, limit=TRUNCATION_LIMIT) -> bool:
    return all(c.truncation <= limit for c in cells)
