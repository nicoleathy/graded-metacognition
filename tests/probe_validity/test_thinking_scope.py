"""Plan revision 4: the study item lists, the study cells and the per-cell job list."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/paper1_thinking"))

import analysis_thinking as A  # noqa: E402
import make_study_manifests as M  # noqa: E402
from plan_constants import CHECK_CELLS, BATCH_SIZE, EXPECTED_N, MC_CELLS, STUDY_MANIFEST_DIR, STUDY_MANIFESTS, THINKING_BATCH_SIZE, cells_for  # noqa: E402
from probe_validity.provenance import sha256_of  # noqa: E402

SOURCE = ROOT / "experiments/paper1/manifests"


def load(name, folder=STUDY_MANIFEST_DIR):
    return json.loads((folder / f"{name}.json").read_text())


def test_the_study_lists_match_the_plan_and_their_hash():
    for dataset, name in STUDY_MANIFESTS.items():
        m = load(name)
        assert len(m["qids"]) == m["n"] == EXPECTED_N[dataset] and len(set(m["qids"])) == m["n"]
        assert sha256_of(m["qids"]) == m["sha256"]


def test_mmlu_study_items_avoid_the_development_items_and_come_from_the_replication_list():
    m, base, dev = load("mmlu_thinking_n1000"), load("mmlu_test_s0_n2000", SOURCE), load("mmlu_test_s0_n500", SOURCE)
    assert not set(m["qids"]) & set(dev["qids"])
    assert set(m["qids"]) <= set(base["qids"]) and m["source"] == base["source"]


def test_the_draw_is_reproducible_and_a_changed_list_is_not_overwritten():
    for dataset, name in STUDY_MANIFESTS.items():
        assert M.build(dataset) == load(name)
        assert M.build(dataset, seed=1)["qids"] != load(name)["qids"]


def test_the_main_run_has_no_stem_cell_and_covers_every_cell_the_hypotheses_read():
    assert "yesno_stem" not in MC_CELLS and "yesno_stem" in CHECK_CELLS
    used = {"yesno_embedded", "yesno_raw", "letters_raw", "letters_optdigits", "digits_raw", "digits_optdigits", "direct_clean"}
    assert used == set(MC_CELLS) and cells_for("triviaqa") == ("yesno_raw",)


class Item:
    def __init__(self, qid):
        self.qid = qid


def test_stored_rows_over_a_longer_list_are_matched_by_item_not_position(tmp_path):
    stored = [{"condition": "c", "i": i, "qid": f"q{i}", "text": f"t{i}"} for i in range(6)]
    (tmp_path / "c.jsonl").write_text("".join(json.dumps(r) + "\n" for r in stored))
    rows = A.read_condition(tmp_path, "c", [Item("q4"), Item("q1"), Item("zz")])
    assert [r and r["text"] for r in rows] == ["t4", "t1", None]


def test_the_main_phase_is_one_job_per_model_dataset_and_cell():
    out = subprocess.run(["bash", "experiments/paper1_thinking/cluster/submit_thinking.sh", "main"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    jobs = [line for line in out.splitlines() if "sbatch" in line]
    assert len(jobs) == 3 * (3 * len(MC_CELLS) + 1) == 66 and len(set(jobs)) == 66
    assert all(" main " in j and not j.rstrip().endswith("main") for j in jobs)


def test_the_two_larger_models_think_at_batch_eight_and_every_job_sets_the_allocator():
    got = {m: THINKING_BATCH_SIZE.get(m, BATCH_SIZE) for m in ("Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B", "Qwen/Qwen3-8B")}
    assert got == {"Qwen/Qwen3-1.7B": 16, "Qwen/Qwen3-4B": 8, "Qwen/Qwen3-8B": 8}
    assert "expandable_segments:True" in (ROOT / "experiments/paper1_thinking/cluster/run_thinking_job.sh").read_text()
