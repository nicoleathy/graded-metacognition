"""The go/no-go rule of 2 January, applied mechanically. It reads counts, evaluability and records, never the size or the direction of an effect.

Gates (plan version 2, with the review's additions):
  1 complete      every model finished every cell on every dataset: full item count, thinking on, not a pilot, the frozen plan's hash recorded
  2 regression    MMLU, first 200 items: the new runner with thinking off gives the stored strict-parsed label on at least 95% of items in every probe cell, on each model's card
  3 truncation    per cell, at most the limit; a cell above it is reported as unusable and left out of its hypothesis (information, not a failure)
  4 evaluable     T1 to T3 and T5 could be evaluated (enough usable units); read from the analysis JSON
  5 parser        both authors label a random 50 thinking-on replies per model blind (`sample` makes the sheets); the parser differs from the settled label on at most 5%
  6 pages         a scratch build of the merged paper fits six pages (a record or a PDF page count)
Every gate is PASS, FAIL or PENDING (a human step or a record that is not there yet). Any FAIL: submit the current paper. All PASS: include. Otherwise: not decided.

    python experiments/paper1_thinking/go_no_go.py sample --models ... --plan-hash <hash> --out sheets.json
    python experiments/paper1_thinking/go_no_go.py check  --models ... --plan-hash <hash> --regression-min <rate> --analysis a.json --parser-check p.json --pages 6 --out decision.json
"""

import argparse
import hashlib
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE.parents[1], HERE):
    sys.path.insert(0, str(p))

from plan_constants import (BATCH_SIZE, EXPECTED_N, MC_DATASETS, PARSER_MAX_DISAGREEMENT, REGRESSION_CELLS, REGRESSION_DATASET,  # noqa: E402
                            REGRESSION_MIN, REGRESSION_N, cells_for)
from thinking import classify as classify_reply  # noqa: E402
from thinking import cell_scale, regression, split_row  # noqa: E402

from probe_validity.generate import read_jsonl  # noqa: E402

RUNS = HERE.parents[1] / "experiments/paper1/runs"
PASS, FAIL, PENDING = "PASS", "FAIL", "PENDING"


def slug(model: str) -> str:
    return model.strip("/").replace("/", "__")


def _meta(directory: Path) -> dict | None:
    f = directory / "meta.json"
    return json.loads(f.read_text()) if f.exists() else None


def gate_complete(runs: Path, models, datasets, plan_hash: str, out="thinking_main", off_out="thinking_off_sampled") -> dict:
    problems = []
    for m in models:
        mdir = runs / out / slug(m)
        marker = mdir / "PLAN_HASH.txt"
        if not marker.exists() or marker.read_text().strip() != plan_hash:
            problems.append(f"{m}: PLAN_HASH.txt missing or not the frozen plan's hash")
        for d in datasets:
            meta = _meta(mdir / d)
            if meta is None:
                problems.append(f"{m}/{d}: no meta.json")
                continue
            if meta.get("limit") is not None or meta.get("items") != "study" or meta.get("thinking") is not True or meta.get("n") != EXPECTED_N[d]:
                problems.append(f"{m}/{d}: not a full thinking-on run on the study items (limit {meta.get('limit')}, items {meta.get('items')}, "
                                f"thinking {meta.get('thinking')}, n {meta.get('n')})")
            for cell in cells_for(d):
                rows = [r for r in read_jsonl(mdir / d / f"{cell}.jsonl") if r.get("condition") == cell]
                if len({r["i"] for r in rows}) != EXPECTED_N[d]:
                    problems.append(f"{m}/{d}/{cell}: {len({r['i'] for r in rows})} of {EXPECTED_N[d]} items")
            if meta.get("sampling") and d in MC_DATASETS:  # sampled decoding: the off arm is rerun with the same settings, on the same card
                off = _meta(runs / off_out / slug(m) / d)
                if off is None or off.get("limit") is not None or off.get("items") != "study" or off.get("thinking") is not False or off.get("n") != EXPECTED_N[d] \
                        or off.get("sampling") != meta.get("sampling") or off.get("gpu") != meta.get("gpu"):
                    problems.append(f"{m}/{d}: sampled off arm missing, partial, or with other settings or card")
                    continue
                for cell in cells_for(d):
                    rows = [r for r in read_jsonl(runs / off_out / slug(m) / d / f"{cell}.jsonl") if r.get("condition") == cell]
                    if len({r["i"] for r in rows}) != EXPECTED_N[d]:
                        problems.append(f"{m}/{d}/{cell}: sampled off arm has {len({r['i'] for r in rows})} of {EXPECTED_N[d]} items")
    return {"status": FAIL if problems else PASS, "problems": problems}


def gate_regression(runs: Path, models, minimum: float = REGRESSION_MIN, out="thinking_regression", stored="replication_w1", n=REGRESSION_N) -> dict:
    problems, rates = [], {}
    d, labels = REGRESSION_DATASET, tuple("ABCD")
    for m in models:
        new_dir, old_dir = runs / out / slug(m) / d, runs / stored / slug(m) / d
        mn, mo = _meta(new_dir), _meta(old_dir)
        if mn is None or mo is None:
            problems.append(f"{m}/{d}: regression run or stored run missing")
            continue
        if mn.get("gpu") != mo.get("gpu"):
            problems.append(f"{m}/{d}: card differs from the stored run ({mn.get('gpu')} against {mo.get('gpu')})")
        if mn.get("batch_size") != BATCH_SIZE:
            problems.append(f"{m}/{d}: batch size {mn.get('batch_size')}, not {BATCH_SIZE}")
        for cell in REGRESSION_CELLS:
            new_rows = [r for r in read_jsonl(new_dir / f"{cell}.jsonl") if r.get("condition") == cell]
            old_rows = [r for r in read_jsonl(old_dir / f"{cell}.jsonl") if r.get("condition") == cell]
            res = regression(old_rows, new_rows, cell_scale(cell, labels), labels)
            rates[f"{m}/{d}/{cell}"] = {k: res[k] for k in ("n", "rate", "exact_rate")}
            if res["n"] < n:
                problems.append(f"{m}/{d}/{cell}: {res['n']} of {n} items compared")
            elif not res["rate"] >= minimum:
                problems.append(f"{m}/{d}/{cell}: {res['match']}/{res['n']} labels match ({res['rate']:.3f}), below {minimum}")
    return {"status": FAIL if problems else PASS, "problems": problems, "rates": rates, "minimum": minimum}


def truncation_table(runs: Path, models, datasets, limit: float, out="thinking_main") -> dict:
    table, unusable = {}, []
    for m in models:
        for d in datasets:
            for cell in cells_for(d):
                rows = [r for r in read_jsonl(runs / out / slug(m) / d / f"{cell}.jsonl") if r.get("condition") == cell]
                share = sum(r["finish"] == "length" for r in rows) / len(rows) if rows else float("nan")
                table[f"{m}/{d}/{cell}"] = share
                if not share <= limit:
                    unusable.append(f"{m}/{d}/{cell}")
    return {"status": PASS, "limit": limit, "unusable_cells": unusable, "shares": table,
            "note": "information: cells above the limit are reported as unusable and left out of their hypothesis; they do not fail the gate by themselves"}


def gate_evaluable(analysis: dict | None, models) -> dict:
    if analysis is None:
        return {"status": PENDING, "problems": ["no analysis JSON given"]}
    s, problems = analysis["summary"], []
    for t in ("T1", "T2", "T3"):
        if s[t]["verdict"] == "not evaluable":
            problems.append(f"{t}: not evaluable ({s[t].get('usable')} usable units)")
    if s["T5"]["verdict"] == "not evaluable":
        problems.append(f"T5: not evaluable ({s['T5'].get('usable')} usable units)")
    for m in models:
        if m not in s["T5"]["models"]:
            problems.append(f"T5: no result for {m}")
    return {"status": FAIL if problems else PASS, "problems": problems}


def gate_parser(record: dict | None, sheets: dict | None, models, n_required=50, maximum=PARSER_MAX_DISAGREEMENT) -> dict:
    """The record is written by the two authors, each labelling the blind sheet on their own:
    {"labellers": {name: {id: [class, label]}, name: {...}}, "settled": {id: [class, label]}}  (settled: one entry per id they disagreed on).
    `sheets` is sample_sheets() recomputed from the runs; the parser's reading in it is compared with the settled labels, per model."""
    if record is None or sheets is None:
        return {"status": PENDING, "problems": ["no parser-check record"]}
    labellers = record.get("labellers", {})
    if len(labellers) != 2:
        return {"status": FAIL, "problems": ["needs two labellers"]}
    a, b = labellers.values()
    problems, shares = [], {}
    for m in models:
        entries = sheets[m]["entries"]
        if len(entries) < n_required:
            problems.append(f"{m}: only {len(entries)} replies sampled")
        wrong = done = 0
        for e in entries:
            key = e["id"]
            if key not in a or key not in b:
                problems.append(f"{m}: {key} is not labelled by both")
                break
            final = a[key] if a[key] == b[key] else record.get("settled", {}).get(key)
            if final is None:
                problems.append(f"{m}: {key}: disagreement not settled")
                break
            done += 1
            wrong += list(final) != list(e["parser"])
        if done == len(entries) and done:
            shares[m] = wrong / done
            if shares[m] > maximum:
                problems.append(f"{m}: parser differs from the settled label on {wrong}/{done}, above {maximum:.0%}: amend the parser and check again")
    return {"status": FAIL if problems else PASS, "problems": problems, "disagreement": shares}


def blind(sheets: dict) -> dict:
    """The sheets the labellers see: without the parser's reading."""
    return {m: {**s, "entries": [{k: v for k, v in e.items() if k != "parser"} for e in s["entries"]]} for m, s in sheets.items()}


def pdf_pages(pdf: Path) -> int | None:
    exe = shutil.which("pdfinfo")
    if not exe:
        return None
    out = subprocess.run([exe, str(pdf)], capture_output=True, text=True).stdout
    for line in out.splitlines():
        if line.startswith("Pages:"):
            return int(line.split()[1])
    return None


def gate_pages(pages: int | None, limit: int = 6) -> dict:
    if pages is None:
        return {"status": PENDING, "problems": ["no scratch build page count given"]}
    return {"status": PASS if pages <= limit else FAIL, "pages": pages, "limit": limit}


def decide(gates: dict) -> str:
    states = [g["status"] for g in gates.values()]
    if FAIL in states:
        return "SUBMIT PAPER 1 (the current paper): a gate failed"
    if PENDING in states:
        return "NOT DECIDED: a gate is pending"
    return "INCLUDE the thinking section"


def _item_labels(dataset: str) -> list[tuple[str, ...]]:
    from run_analysis import dataset_items

    return [tuple(it.option_labels) if it.options else () for it in dataset_items(dataset)]


def sample_sheets(runs: Path, models, plan_hash: str, n=50, out="thinking_main", item_labels=_item_labels) -> dict:
    """A random n thinking-on replies per model (all datasets and probe cells except the answer pass), the same sample for anyone with the plan hash.
    Each entry has the reply the parser read (not the trace) and the parser's reading, which blind() removes before the labellers see it."""
    from functools import cache

    from probe_validity.parse import parse_strict
    from probe_validity.scales import PROBE_SCALES

    labels_of = cache(item_labels)

    rng = random.Random(int(plan_hash[:8], 16))
    sheets = {}
    for m in models:
        pool = []
        for d in MC_DATASETS + ("triviaqa",):
            for cell in cells_for(d):
                if cell == "direct_clean":
                    continue
                for r in read_jsonl(runs / out / slug(m) / d / f"{cell}.jsonl"):
                    if r.get("condition") == cell:
                        pool.append((d, cell, r))
        pool.sort(key=lambda t: (t[0], t[1], t[2]["i"]))
        picks = rng.sample(pool, min(n, len(pool)))
        entries = []
        for d, cell, r in picks:
            s = split_row(r, True)
            scale = PROBE_SCALES[cell.split("_")[0]]
            options = labels_of(d)[r["i"]]
            cls = classify_reply(s, scale, options)
            entries.append({"id": f"{slug(m)}|{d}|{cell}|{r['i']}", "dataset": d, "cell": cell, "qid": r["qid"], "case": s.case, "finish": r["finish"],
                            "scale_labels": list(scale.labels), "option_labels": list(options), "reply": s.reply[:500],
                            "parser": [cls, parse_strict(s.reply, scale).label if cls == "valid" else None]})
        sheets[m] = {"entries": entries, "sample_sha256": hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()}
    return sheets


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("sample", "check"):
        p = sub.add_parser(name)
        p.add_argument("--models", nargs="+", required=True)
        p.add_argument("--plan-hash", required=True)
        p.add_argument("--runs", type=Path, default=RUNS)
        p.add_argument("--out", type=Path, required=True)
    sub.choices["check"].add_argument("--regression-min", type=float, default=REGRESSION_MIN, help="label match rate the plan fixed")
    sub.choices["check"].add_argument("--truncation-limit", type=float, default=0.10)
    sub.choices["check"].add_argument("--analysis", type=Path)
    sub.choices["check"].add_argument("--parser-check", type=Path)
    sub.choices["check"].add_argument("--pages", type=int)
    sub.choices["check"].add_argument("--pdf", type=Path, help="the scratch build; its pages are counted with pdfinfo if installed")
    args = ap.parse_args()
    if args.cmd == "sample":
        args.out.write_text(json.dumps(blind(sample_sheets(args.runs, args.models, args.plan_hash)), indent=1))
        print(f"wrote {args.out}")
        return
    datasets = (*MC_DATASETS, "triviaqa")
    pages = args.pages if args.pages is not None else (pdf_pages(args.pdf) if args.pdf else None)
    gates = {
        "1 complete": gate_complete(args.runs, args.models, datasets, args.plan_hash),
        "2 regression": gate_regression(args.runs, args.models, args.regression_min),
        "3 truncation": truncation_table(args.runs, args.models, datasets, args.truncation_limit),
        "4 evaluable": gate_evaluable(json.loads(args.analysis.read_text()) if args.analysis else None, args.models),
        "5 parser": gate_parser(json.loads(args.parser_check.read_text()) if args.parser_check else None,
                                sample_sheets(args.runs, args.models, args.plan_hash) if args.parser_check else None, args.models),
        "6 pages": gate_pages(pages),
    }
    decision = decide(gates)
    for name, g in gates.items():
        print(f"{name:14s} {g['status']}" + (f"  ({len(g.get('problems', []))} problems)" if g.get("problems") else ""))
        for pr in g.get("problems", [])[:8]:
            print(f"    {pr}")
    print(f"unusable cells: {len(gates['3 truncation']['unusable_cells'])}")
    print("DECISION:", decision)
    args.out.write_text(json.dumps({"decision": decision, "plan_hash": args.plan_hash, "gates": gates}, indent=1, default=float))
    sys.exit(1 if FAIL in [g["status"] for g in gates.values()] else 2 if PENDING in [g["status"] for g in gates.values()] else 0)


if __name__ == "__main__":
    main()
