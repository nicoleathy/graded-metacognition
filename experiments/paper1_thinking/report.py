"""Read-only reports on thinking runs: truncation and case counts at several caps (the pilot), and the thinking-off regression check.

    python experiments/paper1_thinking/report.py pilot --dir experiments/paper1/runs/thinking_pilot/Qwen__Qwen3-4B/mmlu
    python experiments/paper1_thinking/report.py regression --new <dir of an --arm off run> --stored <replication_w1 dir of the same model and dataset>
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE.parents[1], HERE):
    sys.path.insert(0, str(p))

from plan_constants import REGRESSION_CELLS, REGRESSION_MIN  # noqa: E402
from thinking import case_counts, cell_scale, regression, truncation_curve  # noqa: E402

from probe_validity.generate import read_jsonl  # noqa: E402


def pilot(directory: Path, caps) -> None:
    for path in sorted(directory.glob("*.jsonl")):
        if path.name in ("conditions.jsonl", "meta_history.jsonl"):
            continue
        rows = read_jsonl(path)
        if not rows:
            continue
        curve = truncation_curve(rows, caps)
        secs = sorted({(r["batch"], r["batch_seconds"]) for r in rows if "batch_seconds" in r})
        mean_s = sum(s for _, s in secs) / len(secs) if secs else float("nan")
        print(f"{path.stem}: n={len(rows)}  cases={case_counts(rows, True)}")
        print("   truncated at " + ", ".join(f"{c}: {v:.1%}" for c, v in curve.items()) + f"   mean batch {mean_s:.0f}s over {len(secs)} batches")
        peak = max((r.get("peak_memory_bytes") or 0 for r in rows), default=0)
        if peak:
            print(f"   peak GPU memory {peak / 1e9:.1f} GB at batch size {max(r['batch_size'] for r in rows)}")


def check(new_dir: Path, stored_dir: Path) -> None:
    """MMLU only (four options per item), as the plan's regression check is."""
    labels = tuple("ABCD")
    for path in sorted(new_dir.glob("*.jsonl")):
        if path.name in ("conditions.jsonl", "meta_history.jsonl") or not (stored_dir / path.name).exists():
            continue
        res = regression(read_jsonl(stored_dir / path.name), read_jsonl(path), cell_scale(path.stem, labels), labels)
        gate = ("PASS" if res["rate"] >= REGRESSION_MIN else "FAIL") if path.stem in REGRESSION_CELLS else "reported"
        print(f"{path.stem}: label match {res['match']}/{res['n']} ({res['rate']:.1%}, {gate}); identical text {res['exact_rate']:.1%}; first mismatches {res['mismatch_items'][:5]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("pilot")
    a.add_argument("--dir", type=Path, required=True)
    a.add_argument("--caps", type=int, nargs="+", default=[2048, 4096, 8192])
    b = sub.add_parser("regression")
    b.add_argument("--new", type=Path, required=True)
    b.add_argument("--stored", type=Path, required=True)
    args = ap.parse_args()
    pilot(args.dir, args.caps) if args.cmd == "pilot" else check(args.new, args.stored)
