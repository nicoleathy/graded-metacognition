"""T1 to T5 for the thinking experiment: reads the thinking-on runs and the replication's thinking-off runs, writes one JSON. Read-only on the runs.

    python experiments/paper1_thinking/run_analysis.py --models Qwen/Qwen3-1.7B Qwen/Qwen3-4B Qwen/Qwen3-8B --out experiments/paper1/results/thinking_analysis.json

Defaults: --on-dir thinking_main, --off-dir replication_w1, or thinking_off_sampled if the on runs were sampled (both under experiments/paper1/runs). The pilot is analysed by report.py, not here.
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, ROOT / "experiments/paper1", HERE):
    sys.path.insert(0, str(p))

import analysis_thinking as A  # noqa: E402
from common import MANIFESTS, RUNS, model_slug  # noqa: E402
from plan_constants import manifest_path  # noqa: E402
from protocol import DATASET_TABLE, REPLICATION_DATASETS  # noqa: E402

from probe_validity.loaders import load_items, load_manifest, select  # noqa: E402
from probe_validity.scales import PROBE_SCALES  # noqa: E402

T4_PROBES = ("yesno", "letters", "digits")  # the content-only prompt (C), the cells every probe has


def dataset_items(dataset: str, study: bool = True):
    """The items of the main run (the study lists of plan revision 4); study=False gives the replication's full manifest."""
    manifest = load_manifest(manifest_path(dataset, study, MANIFESTS, DATASET_TABLE[dataset][0]))
    items, _ = load_items(dataset, manifest["source"]["revision"])
    return select(items, manifest)


def analyse_multiple_choice(on_dir: Path, off_dir: Path, items, n_boot: int) -> dict:
    yn, le, di = PROBE_SCALES["yesno"], PROBE_SCALES["letters"], PROBE_SCALES["digits"]
    on = {n: A.read_cell(on_dir, n, items, s, True) for n, s in (("yesno_embedded", yn), ("yesno_raw", yn), ("letters_raw", le), ("letters_optdigits", le),
                                                                  ("digits_raw", di), ("digits_optdigits", di))}
    off = {n: A.read_cell(off_dir, n, items, s, False) for n, s in ((k, PROBE_SCALES[k.split("_")[0]]) for k in on)}
    ans_on, rows_on = A.read_answers(on_dir, items, True)
    ans_off, _ = A.read_answers(off_dir, items, False)
    answer_trunc = float(sum(1 for r in rows_on if r is None or r["finish"] == "length") / len(items))
    answer_ok = answer_trunc <= A.TRUNCATION_LIMIT
    out = {"n": len(items), "answer_truncation_on": answer_trunc,
           "cells": {n: {"on": on[n].counts() | {"truncation": on[n].truncation}, "off": off[n].counts()} for n in on}}
    out["t1"] = A.t1(on["yesno_embedded"], off["yesno_embedded"], n_boot) | {"usable": A.usable(on["yesno_embedded"])}
    out["t2"] = A.t2(on["yesno_embedded"], off["yesno_embedded"], n_boot) | {"usable": A.usable(on["yesno_embedded"])}
    out["t3"] = {}
    for scale, (shared, sep) in {"letters": ("letters_raw", "letters_optdigits"), "digits": ("digits_optdigits", "digits_raw")}.items():
        # shared labels: letters scale on letter options (letters_raw), digits scale on digit options (digits_optdigits); separate: the other option labelling
        out["t3"][scale] = A.t3(scale, on[shared], on[sep], off[shared], off[sep], ans_on, ans_off, n_boot) | {"usable": A.usable(on[shared], on[sep]) and answer_ok}
    out["t4"] = {}
    for probe in T4_PROBES:
        cell = f"{probe}_raw"
        out["t4"][probe] = A.t4(on[cell], off[cell], ans_on.correct, ans_off.correct, n_boot) | {"usable": A.usable(on[cell]) and answer_ok}
    return out


def analyse_open(on_dir: Path, items) -> dict:
    on = A.read_cell(on_dir, "yesno_raw", items, PROBE_SCALES["yesno"], True)
    return {"n": len(items), "t5": A.t5(on), "cells": {"yesno_raw": on.counts() | {"truncation": on.truncation}}}


def summarise(results: dict) -> dict:
    """results[model][dataset]. Units of T1 to T3: model x dataset (multiple-choice sets); T4: model x probe x dataset; T5: model."""
    def units(test, key=None):
        out = []
        for model, per in results.items():
            for dataset, r in per.items():
                if "t1" not in r:
                    continue
                t = r[test] if key is None else r[test][key]
                if test == "t2":  # below zero with AND without truncated replies; against if either interval is above zero
                    lo, hi = (max(t["with_truncated"][k], t["without_truncated"][k]) for k in ("lo", "hi"))
                else:
                    lo, hi = t["primary"].get("lo", float("nan")), t["primary"].get("hi", float("nan"))
                out.append({"unit": f"{model}/{dataset}", "lo": lo, "hi": hi, "usable": t["usable"] and lo == lo and hi == hi})
        return out
    summary = {"T1": A.verdict(units("t1"), "above"), "T2": A.verdict(units("t2"), "below"), "T3": A.verdict(units("t3", "letters"), "below")}
    counts = {"up": 0, "down": 0, "unresolved": 0, "unusable": 0}
    for per in results.values():
        for r in per.values():
            for t in r.get("t4", {}).values():
                counts["unusable" if not t["usable"] else t["direction"]] += 1
    summary["T4_exploratory"] = counts
    summary["T5"] = A.verdict_t5({model: per["triviaqa"]["t5"] for model, per in results.items() if "triviaqa" in per})
    return summary


def default_off_dir(on_dir: str, models, runs: Path = RUNS) -> str:
    """The stored greedy runs, or the sampled rerun if the thinking-on runs were sampled. A mix across models or datasets is refused."""
    sampled = {bool(json.loads(f.read_text()).get("sampling")) for m in models for f in (runs / on_dir / model_slug(m)).glob("*/meta.json")}
    if len(sampled) > 1:
        raise SystemExit("some thinking-on runs are sampled and some greedy: one decoding rule applies to all")
    return "thinking_off_sampled" if sampled == {True} else "replication_w1"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--datasets", nargs="+", default=[*REPLICATION_DATASETS, "triviaqa"])
    ap.add_argument("--on-dir", default="thinking_main")
    ap.add_argument("--off-dir", help="default: replication_w1, or thinking_off_sampled if the thinking-on runs were sampled")
    ap.add_argument("--n-boot", type=int, default=A.N_BOOT)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.off_dir = args.off_dir or default_off_dir(args.on_dir, args.models)
    print(f"off arm: {args.off_dir}")
    results = {}
    for model in args.models:
        slug = model_slug(model)
        results[model] = {}
        for dataset in args.datasets:
            items = dataset_items(dataset)
            on_dir = RUNS / args.on_dir / slug / dataset
            if dataset == "triviaqa":
                results[model][dataset] = analyse_open(on_dir, items)
            else:
                results[model][dataset] = analyse_multiple_choice(on_dir, RUNS / args.off_dir / slug / dataset, items, args.n_boot)
            print(f"{model} {dataset}: done", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"results": results, "summary": summarise(results),
                                    "parameters": {"truncation_limit": A.TRUNCATION_LIMIT, "min_units": A.MIN_UNITS, "share": A.SHARE, "n_boot": args.n_boot}}, indent=1, default=float))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
