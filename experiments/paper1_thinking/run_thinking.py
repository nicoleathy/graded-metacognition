"""Run the thinking experiment for one model and dataset, or its thinking-off regression run. NOT run by the tests, and not to be run before the
plan is approved: a run needs the user's go-ahead, the model's own card and a named output directory.

    python experiments/paper1_thinking/run_thinking.py --model Qwen/Qwen3-4B --dataset mmlu --arm on  --cap 8192 --limit 200 --out thinking_pilot
    python experiments/paper1_thinking/run_thinking.py --model Qwen/Qwen3-4B --dataset mmlu --arm off --limit 200 --out thinking_regression

--arm on : thinking on, the cap and (optionally) the sampling settings given; no logits are kept.
--arm off: thinking off through the inherited code (32 new tokens, logits kept): greedy for the regression check against replication_w1; with
           --sampling qwen3, the sampled off arm that replaces the stored one if the plan's decoding rule picks sampling.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, ROOT / "experiments/paper1", HERE):
    sys.path.insert(0, str(p))

from common import MANIFESTS, RUNS, model_slug  # noqa: E402
from protocol import DATASET_TABLE, REPLICATION_DATASETS, conditions_for, replication_record  # noqa: E402
from thinking_runner import QWEN3_THINKING_SAMPLING, ThinkingRunner, run_condition_thinking  # noqa: E402

from probe_validity.generate import run_condition  # noqa: E402
from probe_validity.loaders import load_items, load_manifest, select  # noqa: E402
from probe_validity.provenance import code_digest, git_state, sha256_of  # noqa: E402

from plan_constants import BATCH_SIZE, MC_CELLS, OPEN_CELLS, THINKING_BATCH_SIZE  # noqa: E402
RUNNER_FILES = ("plan_constants.py", "run_thinking.py", "thinking.py", "thinking_runner.py")  # what can change a stored reply
COMPARED = ("model_id", "revision", "device", "gpu", "dtype", "attention", "torch", "transformers", "chat_template_sha256", "generation_config",
            "thinking", "cap", "sampling", "manifest_sha256", "batch_size", "limit", "runner_sha256")


def runner_digest() -> str:
    h = hashlib.sha256()
    for f in (HERE / name for name in RUNNER_FILES):
        h.update(f.name.encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True, choices=list(DATASET_TABLE))
    ap.add_argument("--arm", required=True, choices=("on", "off"))
    ap.add_argument("--out", required=True, help="directory under experiments/paper1/runs; never sweep or replication_*")
    ap.add_argument("--cap", type=int, default=8192, help="max new tokens with thinking on")
    ap.add_argument("--sampling", choices=("greedy", "qwen3"), default="greedy", help="the decoding rule of the plan; qwen3 = the vendor's thinking settings [verify]")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, help="default: the plan's (16; 8 for Qwen3-4B with thinking on)")
    ap.add_argument("--limit", type=int, help="the first N manifest items (the pilot is the first 200)")
    ap.add_argument("--only", nargs="*", help="run only these cells")
    args = ap.parse_args()
    if args.batch_size is None:
        args.batch_size = THINKING_BATCH_SIZE.get(args.model, BATCH_SIZE) if args.arm == "on" else BATCH_SIZE
    if args.out == "sweep" or args.out.startswith("replication"):
        raise SystemExit("write to a directory of its own, not to the study's or the replication's")

    suite = "replication" if args.dataset in REPLICATION_DATASETS else "sweep"  # the replication's first wording is the off arm's source
    cells = MC_CELLS if args.dataset in REPLICATION_DATASETS else OPEN_CELLS
    conds = [c for c in conditions_for(args.dataset, suite) if c.name in cells and (not args.only or c.name in args.only)]
    sampling = QWEN3_THINKING_SAMPLING if args.sampling == "qwen3" else None  # both arms: plan, "Decoding"

    manifest = load_manifest(MANIFESTS / f"{DATASET_TABLE[args.dataset][0]}.json")
    items, _ = load_items(args.dataset, manifest["source"]["revision"])
    items = select(items, manifest)
    if args.limit:
        items = items[: args.limit]

    runner = ThinkingRunner(args.model, thinking=(args.arm == "on"))
    out_dir = RUNS / args.out / model_slug(args.model) / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = args.cap if args.arm == "on" else 32
    meta = runner.meta(cap, sampling)
    meta.update(experiment=args.out, arm=args.arm, dataset=args.dataset, n=len(items), limit=args.limit, manifest=manifest["name"],
                manifest_sha256=manifest["sha256"], suite=suite, protocol_sha256=replication_record()["sha256"], batch_size=args.batch_size,
                seed=args.seed, git=git_state(ROOT), code_sha256=code_digest(ROOT), runner_sha256=runner_digest(), cells=[c.name for c in conds],
                started=time.strftime("%Y-%m-%d %H:%M:%S"))
    meta["invocation"] = sha256_of(meta)[:16]
    meta_path = out_dir / "meta.json"
    if meta_path.exists() and any(out_dir.glob("*.jsonl")):
        previous = json.loads(meta_path.read_text())
        changed = [k for k in COMPARED if json.dumps(previous.get(k), sort_keys=True, default=str) != json.dumps(meta.get(k), sort_keys=True, default=str)]
        if changed:
            raise SystemExit(f"{', '.join(changed)} differ from the invocation that wrote the rows in {out_dir}; resuming would mix settings")
    meta_path.write_text(json.dumps(meta, indent=1))

    for cond in conds:
        path = out_dir / f"{cond.name}.jsonl"
        qids, prompts = [it.qid for it in items], [cond.build(it) for it in items]
        t0 = time.time()
        if args.arm == "on":
            run_condition_thinking(runner, cond.name, qids, prompts, path, cap, args.batch_size, sampling, args.seed)
        else:
            run_condition(runner, cond.name, qids, prompts, path, 32, args.batch_size, cond.labels, sampling, args.seed)  # seed + batch number
        print(f"{args.dataset}/{cond.name}: {len(items)} items in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
