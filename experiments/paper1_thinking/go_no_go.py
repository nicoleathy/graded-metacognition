"""The go/no-go rule of 2 January, applied mechanically. It reads counts, evaluability and records, never the size or the direction of an effect.

Gates (plan version 2, with the review's additions):
  1 complete      every model finished every cell on every dataset: full item count, thinking on, not a pilot, the frozen plan's hash recorded
  2 regression    the thinking-off arm of the new runner reproduces the stored replies at or above the match rate the plan fixed, on each model's card
  3 truncation    per cell, at most the limit; a cell above it is reported as unusable and left out of its hypothesis (information, not a failure)
  4 evaluable     T1 to T3 and T5 could be evaluated (enough usable units); read from the analysis JSON
  5 parser        both authors checked a random 50 thinking-on replies per model (a record, written by a person; `sample` makes the sheets)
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

from plan_constants import EXPECTED_N, MC_DATASETS, cells_for  # noqa: E402
from thinking import classify as classify_reply  # noqa: E402
from thinking import regression, split_row  # noqa: E402

from probe_validity.generate import read_jsonl  # noqa: E402

RUNS = HERE.parents[1] / "experiments/paper1/runs"
PASS, FAIL, PENDING = "PASS", "FAIL", "PENDING"


def slug(model: str) -> str:
    return model.strip("/").replace("/", "__")


def _meta(directory: Path) -> dict | None:
    f = directory / "meta.json"
    return json.loads(f.read_text()) if f.exists() else None


def gate_complete(runs: Path, models, datasets, plan_hash: str, out="thinking_main") -> dict:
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
            if meta.get("limit") is not None or meta.get("thinking") is not True or meta.get("n") != EXPECTED_N[d]:
                problems.append(f"{m}/{d}: not a full thinking-on run (limit {meta.get('limit')}, thinking {meta.get('thinking')}, n {meta.get('n')})")
            for cell in cells_for(d):
                rows = [r for r in read_jsonl(mdir / d / f"{cell}.jsonl") if r.get("condition") == cell]
                if len({r["i"] for r in rows}) != EXPECTED_N[d]:
                    problems.append(f"{m}/{d}/{cell}: {len({r['i'] for r in rows})} of {EXPECTED_N[d]} items")
    return {"status": FAIL if problems else PASS, "problems": problems}


def gate_regression(runs: Path, models, minimum: float, out="thinking_regression", stored="replication_w1") -> dict:
    problems, rates = [], {}
    for m in models:
        for d in MC_DATASETS:
            new_dir, old_dir = runs / out / slug(m) / d, runs / stored / slug(m) / d
            mn, mo = _meta(new_dir), _meta(old_dir)
            if mn is None or mo is None:
                problems.append(f"{m}/{d}: regression run or stored run missing")
                continue
            if mn.get("gpu") != mo.get("gpu"):
                problems.append(f"{m}/{d}: card differs from the stored run ({mn.get('gpu')} against {mo.get('gpu')})")
            for cell in cells_for(d):
                new_rows = [r for r in read_jsonl(new_dir / f"{cell}.jsonl") if r.get("condition") == cell]
                if not new_rows:
                    problems.append(f"{m}/{d}/{cell}: no regression rows")
                    continue
                res = regression([r for r in read_jsonl(old_dir / f"{cell}.jsonl") if r.get("condition") == cell], new_rows)
                rates[f"{m}/{d}/{cell}"] = {"n": res["n"], "rate": res["rate"]}
                if not res["rate"] >= minimum:
                    problems.append(f"{m}/{d}/{cell}: {res['exact']}/{res['n']} identical replies ({res['rate']:.3f}), below {minimum}")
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
    for m in models:
        if m not in s["T5"]:
            problems.append(f"T5: no result for {m}")
    return {"status": FAIL if problems else PASS, "problems": problems}


def gate_parser(record: dict | None, models, n_required=50) -> dict:
    """The record is written by the two authors: {"model": {"n": 50, "checked_by": ["a", "b"], "sample_sha256": "..."}}."""
    if record is None:
        return {"status": PENDING, "problems": ["no parser-check record"]}
    problems = []
    for m in models:
        r = record.get(m)
        if not r:
            problems.append(f"{m}: no entry")
        elif r.get("n", 0) < n_required or len(set(r.get("checked_by", []))) < 2:
            problems.append(f"{m}: needs {n_required} replies checked by two different people")
    return {"status": FAIL if problems else PASS, "problems": problems}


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


def sample_sheets(runs: Path, models, plan_hash: str, n=50, out="thinking_main") -> dict:
    """A random n thinking-on replies per model (all datasets and probe cells except the answer pass), the same sample for anyone with the plan hash.
    Each entry shows the reply the parser read and its class, not the trace."""
    from probe_validity.scales import PROBE_SCALES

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
            entries.append({"dataset": d, "cell": cell, "qid": r["qid"], "case": s.case, "reply": s.reply[:500], "class": classify_reply(s, scale, tuple("ABCD" if d == "mmlu" else "ABCDEFGHIJ")),
                            "finish": r["finish"], "n_new": r["n_new"]})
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
    sub.choices["check"].add_argument("--regression-min", type=float, required=True, help="the match rate the frozen plan fixed; there is no default")
    sub.choices["check"].add_argument("--truncation-limit", type=float, default=0.10)
    sub.choices["check"].add_argument("--analysis", type=Path)
    sub.choices["check"].add_argument("--parser-check", type=Path)
    sub.choices["check"].add_argument("--pages", type=int)
    sub.choices["check"].add_argument("--pdf", type=Path, help="the scratch build; its pages are counted with pdfinfo if installed")
    args = ap.parse_args()
    if args.cmd == "sample":
        args.out.write_text(json.dumps(sample_sheets(args.runs, args.models, args.plan_hash), indent=1))
        print(f"wrote {args.out}")
        return
    datasets = (*MC_DATASETS, "triviaqa")
    pages = args.pages if args.pages is not None else (pdf_pages(args.pdf) if args.pdf else None)
    gates = {
        "1 complete": gate_complete(args.runs, args.models, datasets, args.plan_hash),
        "2 regression": gate_regression(args.runs, args.models, args.regression_min),
        "3 truncation": truncation_table(args.runs, args.models, datasets, args.truncation_limit),
        "4 evaluable": gate_evaluable(json.loads(args.analysis.read_text()) if args.analysis else None, args.models),
        "5 parser": gate_parser(json.loads(args.parser_check.read_text()) if args.parser_check else None, args.models),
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
