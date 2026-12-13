"""Reading the reply of a Qwen3 model that may have thought first. Pure Python: no model, no torch.

The trace is never parsed for a label. The reply is what follows the first closing tag. Cases (plan, "Reply extraction and truncation"):

    off                  thinking off: the empty trace block is in the prompt, so the reply has no tags and is read whole
    closed               thinking on, trace closed, text after it
    empty_after_trace    trace closed, nothing after it
    no_trace             thinking on, no tags at all, ended normally: read whole, like the off arm, reported separately
    unclosed             an opening tag, no closing tag, ended normally (not in the plan's list: reported separately, non-compliant)
    truncated            the generation hit the token cap (whatever it had written by then); non-compliant, never imputed
"""

from dataclasses import dataclass

from probe_validity.parse import answer_scale, parse_strict

OPEN_TAG, CLOSE_TAG = "<think>", "</think>"
CASES = ("off", "closed", "empty_after_trace", "no_trace", "unclosed", "truncated")
READ_WHOLE = ("off", "no_trace")  # cases whose reply is the whole generated text
LABEL_CLASSES = ("valid", "answer", "other", "empty", "unclosed", "truncated")


@dataclass(frozen=True)
class Split:
    case: str
    trace: str
    reply: str
    closed: bool  # a closing tag was written, whether or not the cap was hit afterwards


def split_reply(text: str, finish: str, thinking: bool) -> Split:
    """Split one generation. `finish` is "eos" or "length" (the cap was hit). Split at the FIRST closing tag."""
    closed = CLOSE_TAG in text
    if not thinking:
        return Split("off", "", text, closed)
    if closed:
        trace, _, reply = text.partition(CLOSE_TAG)
        reply = reply.lstrip()
        if finish == "length":
            return Split("truncated", trace, reply, True)
        return Split("closed" if reply.strip() else "empty_after_trace", trace, reply, True)
    if finish == "length":
        return Split("truncated", text, "", False)
    if OPEN_TAG in text:
        return Split("unclosed", text, "", False)
    return Split("no_trace", "", text.lstrip(), False)


def classify(split: Split, scale, answer_labels: tuple[str, ...] = ()) -> str:
    """The class of a reply for one probe: valid (begins with a label of the scale, by the strict parser), answer (not valid, but it begins with one of the
    item's option labels, by the strict parser: capture on a Yes/No probe, the same test as Paper 1's mcq_answer_rate), other, empty (nothing after the trace), unclosed or truncated."""
    if split.case == "truncated":
        return "truncated"
    if split.case == "unclosed":
        return "unclosed"
    if split.case == "empty_after_trace" or not split.reply.strip():
        return "empty"
    if parse_strict(split.reply, scale).valid:
        return "valid"
    if answer_labels and parse_strict(split.reply, answer_scale(tuple(answer_labels))).valid:
        return "answer"  # as in Paper 1's mcq_answer_rate: the reply begins with one of the item's option labels
    return "other"


def split_row(row: dict, thinking: bool) -> Split:
    return split_reply(row["text"], row["finish"], thinking)


def is_compliant(cls: str) -> bool:
    return cls == "valid"


def truncated_at(row: dict, cap: int) -> bool:
    """Would this generation have hit a cap of `cap` tokens? Greedy decoding is a prefix process, so one run at the maximum cap gives the
    truncation rate at every smaller cap (up to batch numerics): the generation hit it if it was cut at its own cap or ran past `cap`."""
    return row["finish"] == "length" or row["n_new"] > cap


def truncation_curve(rows: list[dict], caps=(2048, 4096, 8192)) -> dict:
    n = len(rows)
    return {cap: (sum(truncated_at(r, cap) for r in rows) / n if n else float("nan")) for cap in caps}


def case_counts(rows: list[dict], thinking: bool) -> dict:
    counts = {c: 0 for c in CASES}
    for r in rows:
        counts[split_row(r, thinking).case] += 1
    return counts


def outcome(row: dict, scale, answer_labels: tuple[str, ...] = ()) -> tuple[str, str | None]:
    """What the strict parser makes of a thinking-off reply: its class, and the label if it is valid."""
    split = split_reply(row["text"], row.get("finish", "eos"), False)
    cls = classify(split, scale, answer_labels)
    return cls, parse_strict(split.reply, scale).label if cls == "valid" else None


def regression(stored: list[dict], new: list[dict], scale, answer_labels: tuple[str, ...] = ()) -> dict:
    """Thinking-off replies of the new runner against the stored replies of the same items (matched by item index). `rate` is the share with the same
    strict-parsed outcome (two replies without a valid label match only if they are of the same class); exact text equality is reported beside it."""
    by_i = {r["i"]: r for r in stored}
    matched = [(by_i[r["i"]], r) for r in new if r["i"] in by_i]
    n = len(matched)
    same = [outcome(a, scale, answer_labels) == outcome(b, scale, answer_labels) for a, b in matched]
    exact = sum(a["text"] == b["text"] for a, b in matched)
    return {"n": n, "match": sum(same), "rate": (sum(same) / n) if n else float("nan"), "exact": exact,
            "exact_rate": (exact / n) if n else float("nan"), "mismatch_items": [b["i"] for (a, b), ok in zip(matched, same) if not ok]}


def cell_scale(cell: str, answer_labels: tuple[str, ...]):
    """The scale a cell's replies are read on: the answer pass on the item's option labels, a probe on its own scale."""
    from probe_validity.scales import PROBE_SCALES

    return answer_scale(tuple(answer_labels)) if cell == "direct_clean" else PROBE_SCALES[cell.split("_")[0]]
