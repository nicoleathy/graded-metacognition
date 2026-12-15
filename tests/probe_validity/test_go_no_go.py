"""The go/no-go checker (experiments/paper1_thinking/go_no_go.py) on synthetic run directories."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/paper1_thinking"))

import go_no_go as G  # noqa: E402
from plan_constants import CHECK_CELLS, MC_DATASETS, cells_for  # noqa: E402

MODEL, N = "Qwen/Qwen3-4B", 12
SLUG = "Qwen__Qwen3-4B"
HASH = "ab12cd34" * 8
DATASETS = (*MC_DATASETS, "triviaqa")


@pytest.fixture(autouse=True)
def small_sets(monkeypatch):
    for d in DATASETS:
        monkeypatch.setitem(G.EXPECTED_N, d, N)


def write_run(runs: Path, out: str, *, thinking=True, limit=None, gpu="RTX 3090", finish="eos", texts=None, skip=None):
    for d in DATASETS:
        base = runs / out / SLUG / d
        base.mkdir(parents=True, exist_ok=True)
        (base / "meta.json").write_text(json.dumps({"n": N, "limit": limit, "items": "study", "thinking": thinking, "gpu": gpu, "batch_size": 16}))
        for cell in (CHECK_CELLS if d in MC_DATASETS and out in ("replication_w1", "thinking_regression") else cells_for(d)):  # the regression covers every stored cell
            with (base / f"{cell}.jsonl").open("w") as fh:
                for i in range(N if skip != (d, cell) else N - 2):
                    text = (texts or {}).get(i, "<think>x</think>\n\nYes" if thinking else "Yes")
                    fh.write(json.dumps({"condition": cell, "i": i, "qid": f"q{i}", "text": text, "finish": finish if not callable(finish) else finish(i), "n_new": 30}) + "\n")


def test_complete_run_passes_only_with_the_frozen_plan_hash(tmp_path):
    write_run(tmp_path, "thinking_main")
    (tmp_path / "thinking_main" / SLUG / "PLAN_HASH.txt").write_text(HASH + "\n")
    assert G.gate_complete(tmp_path, [MODEL], DATASETS, HASH)["status"] == G.PASS
    assert G.gate_complete(tmp_path, [MODEL], DATASETS, "0" * 64)["status"] == G.FAIL


def test_sampled_runs_need_the_sampled_off_arm(tmp_path):
    write_run(tmp_path, "thinking_main")
    write_run(tmp_path, "thinking_off_sampled", thinking=False)
    (tmp_path / "thinking_main" / SLUG / "PLAN_HASH.txt").write_text(HASH)
    for out in ("thinking_main", "thinking_off_sampled"):
        for d in DATASETS:
            f = tmp_path / out / SLUG / d / "meta.json"
            f.write_text(json.dumps(json.loads(f.read_text()) | {"sampling": {"temperature": 0.6}}))
    assert G.gate_complete(tmp_path, [MODEL], DATASETS, HASH)["status"] == G.PASS
    f = tmp_path / "thinking_off_sampled" / SLUG / "mmlu" / "meta.json"
    f.write_text(json.dumps(json.loads(f.read_text()) | {"sampling": None}))
    assert any("sampled off arm" in p for p in G.gate_complete(tmp_path, [MODEL], DATASETS, HASH)["problems"])


def test_missing_rows_a_pilot_or_a_thinking_off_run_fail(tmp_path):
    write_run(tmp_path, "thinking_main", skip=("mmlu", "letters_raw"))
    (tmp_path / "thinking_main" / SLUG / "PLAN_HASH.txt").write_text(HASH)
    g = G.gate_complete(tmp_path, [MODEL], DATASETS, HASH)
    assert g["status"] == G.FAIL and any("mmlu/letters_raw" in p for p in g["problems"])
    write_run(tmp_path, "thinking_main", limit=200)
    assert any("not a full" in p for p in G.gate_complete(tmp_path, [MODEL], DATASETS, HASH)["problems"])


def test_regression_gate_uses_the_label_match_the_item_count_and_the_card(tmp_path):
    write_run(tmp_path, "replication_w1", thinking=False)
    write_run(tmp_path, "thinking_regression", thinking=False, texts={i: "Yes" for i in range(N)})
    assert G.gate_regression(tmp_path, [MODEL], n=N)["status"] == G.PASS
    assert any("of 200 items" in p for p in G.gate_regression(tmp_path, [MODEL])["problems"])
    write_run(tmp_path, "thinking_regression", thinking=False, texts={0: "No", 1: "No", 2: "No"})
    g = G.gate_regression(tmp_path, [MODEL], n=N)
    assert g["status"] == G.FAIL and "labels match" in g["problems"][0]
    write_run(tmp_path, "thinking_regression", thinking=False, gpu="L40S")
    assert any("card differs" in p for p in G.gate_regression(tmp_path, [MODEL], n=N)["problems"])


def test_truncation_lists_unusable_cells_and_does_not_fail(tmp_path):
    write_run(tmp_path, "thinking_main", finish=lambda i: "length" if i < 2 else "eos")  # 2 of 12 = 16.7%
    t = G.truncation_table(tmp_path, [MODEL], DATASETS, 0.10)
    assert t["status"] == G.PASS and len(t["unusable_cells"]) == sum(len(cells_for(d)) for d in DATASETS)
    write_run(tmp_path, "thinking_main", finish="eos")
    assert G.truncation_table(tmp_path, [MODEL], DATASETS, 0.10)["unusable_cells"] == []


def summary(t1="supported", t2="supported", t3="supported", models=(MODEL,), t5="supported"):
    return {"summary": {"T1": {"verdict": t1, "usable": 9}, "T2": {"verdict": t2, "usable": 9}, "T3": {"verdict": t3, "usable": 9}, "T5": {"verdict": t5, "usable": 3, "models": {m: {} for m in models}}}}


def test_evaluable_gate_reads_evaluability_not_direction():
    assert G.gate_evaluable(summary(), [MODEL])["status"] == G.PASS
    assert G.gate_evaluable(summary(t1="not supported", t3="not supported"), [MODEL])["status"] == G.PASS  # a null or reversed result is still a result
    assert G.gate_evaluable(summary(t2="not evaluable"), [MODEL])["status"] == G.FAIL
    assert G.gate_evaluable(summary(models=()), [MODEL])["status"] == G.FAIL
    assert G.gate_evaluable(summary(t5="not evaluable"), [MODEL])["status"] == G.FAIL
    assert G.gate_evaluable(None, [MODEL])["status"] == G.PENDING


def labels(n):
    return lambda dataset: [() if dataset == "triviaqa" else tuple("ABCD")] * n


def test_parser_check_is_blind_and_allows_five_percent(tmp_path):
    write_run(tmp_path, "thinking_main")
    sheets = G.sample_sheets(tmp_path, [MODEL], HASH, n=50, item_labels=labels(N))
    assert all("parser" not in e for e in G.blind(sheets)[MODEL]["entries"])
    good = {e["id"]: list(e["parser"]) for e in sheets[MODEL]["entries"]}
    record = {"labellers": {"first": dict(good), "second": dict(good)}, "settled": {}}
    check = lambda r: G.gate_parser(r, sheets, [MODEL])
    assert check(record)["status"] == G.PASS
    ids = list(good)
    for k, wrong in enumerate(ids[:3]):  # 3 of 50 = 6%
        record["labellers"]["first"][wrong] = record["labellers"]["second"][wrong] = ["empty", None]
        assert check(record)["status"] == (G.PASS if k < 2 else G.FAIL)
    split = {"labellers": {"first": dict(good), "second": {**good, ids[0]: ["empty", None]}}, "settled": {}}
    assert check(split)["status"] == G.FAIL  # disagreement not settled
    split["settled"][ids[0]] = good[ids[0]]
    assert check(split)["status"] == G.PASS
    assert check({"labellers": {"first": good}})["status"] == G.FAIL
    assert G.gate_parser(None, None, [MODEL])["status"] == G.PENDING


def test_pages_gate():
    assert G.gate_pages(6)["status"] == G.PASS and G.gate_pages(7)["status"] == G.FAIL and G.gate_pages(None)["status"] == G.PENDING


def test_decision_rule():
    p, f, w = {"status": G.PASS}, {"status": G.FAIL}, {"status": G.PENDING}
    assert G.decide({"a": p, "b": p}).startswith("INCLUDE")
    assert G.decide({"a": p, "b": w}).startswith("NOT DECIDED")
    assert G.decide({"a": f, "b": w}).startswith("SUBMIT PAPER 1")


def test_sample_is_reproducible_from_the_plan_hash_and_fixed_size(tmp_path, monkeypatch):
    write_run(tmp_path, "thinking_main")
    a = G.sample_sheets(tmp_path, [MODEL], HASH, n=20, item_labels=labels(N))
    b = G.sample_sheets(tmp_path, [MODEL], HASH, n=20, item_labels=labels(N))
    c = G.sample_sheets(tmp_path, [MODEL], "ff" * 32, n=20, item_labels=labels(N))
    assert a == b and a[MODEL]["sample_sha256"] != c[MODEL]["sample_sha256"] and len(a[MODEL]["entries"]) == 20
    assert all(e["cell"] != "direct_clean" for e in a[MODEL]["entries"])
