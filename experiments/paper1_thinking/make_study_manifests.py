"""Draw the thinking study's item lists. No torch, no network: it reads the replication's manifests and writes two new ones next to this file.

    python experiments/paper1_thinking/make_study_manifests.py          # writes manifests/*.json; refuses to overwrite a different list

MMLU: 1,000 items drawn at random (seed 0) from the 2,000 of mmlu_test_s0_n2000, none from the 500 development items (mmlu_test_s0_n500).
TriviaQA: 500 drawn the same way from triviaqa_val_s0_n2000. The order of a manifest is the order of the draw; the hash is the one `select` checks.
"""

import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from plan_constants import STUDY_MANIFEST_DIR, STUDY_MANIFESTS, STUDY_SEED  # noqa: E402
from probe_validity.provenance import sha256_of  # noqa: E402

SOURCE = ROOT / "experiments/paper1/manifests"
PLAN = {"mmlu": ("mmlu_test_s0_n2000", "mmlu_test_s0_n500", 1000), "triviaqa": ("triviaqa_val_s0_n2000", None, 500)}


def draw(qids: list[str], exclude: set[str], n: int, seed: int) -> list[str]:
    pool = [q for q in qids if q not in exclude]
    if len(pool) < n:
        raise ValueError(f"only {len(pool)} items are left after the exclusion, {n} wanted")
    return random.Random(seed).sample(pool, n)


def build(dataset: str, seed: int = STUDY_SEED) -> dict:
    base_name, dev_name, n = PLAN[dataset]
    base = json.loads((SOURCE / f"{base_name}.json").read_text())
    dev = set(json.loads((SOURCE / f"{dev_name}.json").read_text())["qids"]) if dev_name else set()
    qids = draw(base["qids"], dev, n, seed)
    return {"name": STUDY_MANIFESTS[dataset], "dataset": dataset, "seed": seed, "n": n, "qids": qids, "sha256": sha256_of(qids),
            "source": base["source"], "drawn_from": base_name, "excluded": dev_name, "rule": "random.Random(seed).sample(pool, n), pool in manifest order"}


def main() -> None:
    STUDY_MANIFEST_DIR.mkdir(exist_ok=True)
    for dataset in PLAN:
        m = build(dataset)
        path = STUDY_MANIFEST_DIR / f"{m['name']}.json"
        if path.exists() and json.loads(path.read_text())["sha256"] != m["sha256"]:
            raise SystemExit(f"{path.name} exists with another list: a frozen item list is never overwritten")
        path.write_text(json.dumps(m, indent=0) + "\n")
        print(f"{m['name']}: n={m['n']} sha256={m['sha256']}")


if __name__ == "__main__":
    main()
