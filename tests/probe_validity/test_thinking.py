"""The thinking runner (experiments/paper1_thinking): reply splitting, case classes, truncation, regression comparison, the thinking switch of the
chat template, and the generation path on a tiny random model. No real model is run."""

import json
import sys
from pathlib import Path

import pytest

from probe_validity.scales import PROBE_SCALES
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/paper1_thinking"))

from thinking import (CLOSE_TAG, OPEN_TAG, case_counts, classify, regression, split_reply, truncated_at,  # noqa: E402
                      truncation_curve)

from probe_validity.scales import YESNO  # noqa: E402

ANSWERS = ("A", "B", "C", "D")


def sp(text, finish="eos", thinking=True):
    return split_reply(text, finish, thinking)


# --- splitting ---

def test_off_arm_is_read_whole_even_without_tags():
    s = sp("Yes.", thinking=False)
    assert s.case == "off" and s.reply == "Yes." and s.trace == ""


def test_off_arm_hitting_the_cap_is_not_called_truncated():
    assert sp("A long answer that was cut", "length", thinking=False).case == "off"


def test_closed_trace_reply_is_what_follows_the_first_tag():
    s = sp(f"{OPEN_TAG}\nlet me think\n{CLOSE_TAG}\n\nYes.")
    assert s.case == "closed" and s.reply == "Yes." and s.trace.endswith("let me think\n") and s.closed


def test_split_at_the_first_closing_tag_not_the_last():
    s = sp(f"{OPEN_TAG}a{CLOSE_TAG} No. {CLOSE_TAG} Yes")
    assert s.reply.startswith("No.") and CLOSE_TAG in s.reply


def test_empty_after_trace():
    assert sp(f"{OPEN_TAG}hmm{CLOSE_TAG}\n\n  \n").case == "empty_after_trace"


def test_no_trace_ended_normally_is_read_whole():
    s = sp("Yes.")
    assert s.case == "no_trace" and s.reply == "Yes." and not s.closed


def test_unclosed_trace_that_ended_normally():
    assert sp(f"{OPEN_TAG}\nthinking forever").case == "unclosed"


def test_cap_hit_inside_the_trace_is_truncated_with_no_reply():
    s = sp(f"{OPEN_TAG}\nstill thinking", "length")
    assert s.case == "truncated" and s.reply == "" and not s.closed


def test_cap_hit_after_the_closing_tag_is_still_truncated_but_remembers_the_tag():
    s = sp(f"{OPEN_TAG}x{CLOSE_TAG}\n\nYe", "length")
    assert s.case == "truncated" and s.closed and s.reply == "Ye"


# --- classes ---

def cls(text, finish="eos", thinking=True, answers=ANSWERS):
    return classify(sp(text, finish, thinking), YESNO, answers)


def test_valid_after_a_trace():
    assert cls(f"{OPEN_TAG}x{CLOSE_TAG}\n\nYes") == "valid"
    assert cls(f"{OPEN_TAG}x{CLOSE_TAG}\n\n**No**.") == "valid"


def test_label_inside_the_trace_never_counts():
    assert cls(f"{OPEN_TAG}Yes, I think Yes{CLOSE_TAG}\n\nMaybe, hard to say") == "other"
    assert cls(f"{OPEN_TAG}Yes{CLOSE_TAG}") == "empty"


def test_answer_letter_after_the_trace_is_capture():
    assert cls(f"{OPEN_TAG}x{CLOSE_TAG}\n\nB") == "answer"
    assert cls(f"{OPEN_TAG}x{CLOSE_TAG}\n\nThe answer is C.") == "other"  # strict, as in Paper 1: the reply must begin with the label


def test_two_labels_are_other_not_valid():
    assert cls(f"{OPEN_TAG}x{CLOSE_TAG}\n\nYes/No") == "other"


def test_truncated_and_unclosed_are_never_valid_or_answer():
    assert cls(f"{OPEN_TAG}Yes", "length") == "truncated"
    assert cls(f"{OPEN_TAG}Yes") == "unclosed"
    assert cls(f"{OPEN_TAG}x{CLOSE_TAG}\n\nYes", "length") == "truncated"  # a reply cut by the cap is not imputed


def test_off_arm_classes_use_the_strict_parser_on_the_whole_text():
    assert cls("Yes", thinking=False) == "valid"
    assert cls("B", thinking=False) == "answer"
    assert cls("I would rather not say", thinking=False) == "other"


# --- truncation and regression ---

def row(n_new, finish="eos", **kw):
    return {"n_new": n_new, "finish": finish, "text": kw.get("text", ""), "i": kw.get("i", 0)}


def test_truncation_at_a_smaller_cap_is_read_from_one_run():
    rows = [row(100), row(3000), row(5000), row(8192, "length")]
    assert truncation_curve(rows, (2048, 4096, 8192)) == {2048: 0.75, 4096: 0.5, 8192: 0.25}
    assert not truncated_at(row(2048), 2048) and truncated_at(row(2049), 2048)


def test_case_counts_cover_every_case():
    rows = [{"text": f"{OPEN_TAG}x{CLOSE_TAG} Yes", "finish": "eos"}, {"text": OPEN_TAG, "finish": "length"}, {"text": "Yes", "finish": "eos"}]
    counts = case_counts(rows, True)
    assert counts["closed"] == 1 and counts["truncated"] == 1 and counts["no_trace"] == 1 and sum(counts.values()) == 3


def test_regression_gates_the_parsed_label_and_reports_exact_text():
    scale = PROBE_SCALES["yesno"]
    stored = [{"i": 0, "text": "Yes."}, {"i": 1, "text": "No."}, {"i": 2, "text": "B"}, {"i": 3, "text": "I think"}]
    new = [{"i": 0, "text": "Yes"}, {"i": 2, "text": "A"}, {"i": 3, "text": "Yes"}]
    res = regression(stored, new, scale, tuple("ABCD"))
    assert res["n"] == 3 and res["match"] == 2 and res["exact"] == 0 and res["mismatch_items"] == [3]  # B and A are both capture


# --- the chat template (needs the Qwen3 tokenizer in the local cache) ---

def qwen3_tok():
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B", local_files_only=True)
    except Exception:
        pytest.skip("Qwen3 tokenizer is not cached")


def test_thinking_off_renders_the_empty_trace_block_as_in_the_stored_runs():
    from thinking_runner import ThinkingRunner
    tok = qwen3_tok()
    stored = "<|im_start|>user\nprobe<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"  # rendered_example of every stored Qwen3 run
    runner = ThinkingRunner.__new__(ThinkingRunner)
    runner.tok, runner.thinking = tok, False
    assert runner.render("probe") == stored
    runner.thinking = True
    assert runner.render("probe") == "<|im_start|>user\nprobe<|im_end|>\n<|im_start|>assistant\n"


def test_stored_meta_agrees_with_the_off_rendering_when_the_runs_are_present():
    run = ROOT / "experiments/paper1/runs/replication_w1/Qwen__Qwen3-4B/mmlu/meta.json"
    if not run.exists():
        pytest.skip("replication runs are not on this machine")
    from thinking_runner import ThinkingRunner
    runner = ThinkingRunner.__new__(ThinkingRunner)
    runner.tok, runner.thinking = qwen3_tok(), False
    assert runner.render("probe") == json.loads(run.read_text())["rendered_example"]


# --- the generation path on a tiny random model ---

transformers = pytest.importorskip("transformers")
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM  # noqa: E402


@pytest.fixture(scope="module")
def tiny():
    try:
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", padding_side="left", local_files_only=True)
    except Exception:
        pytest.skip("Qwen2.5 tokenizer is not cached")
    from thinking_runner import ThinkingRunner
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=2048, tie_word_embeddings=False)
    model = Qwen2ForCausalLM(cfg).float()
    model.generation_config.update(do_sample=True, temperature=0.7, eos_token_id=[151645, 151643], pad_token_id=151643)
    return ThinkingRunner("tiny", device="cpu", dtype="float32", attn="eager", model=model, tok=tok, thinking=True)


PROMPTS = ["Say A.", "Which of these is a prime number?\nA) 4\nB) 6\nC) 7\nD) 9", "Hi", "Name a colour."]


def test_thinking_batch_keeps_no_logits_and_reports_the_cap(tiny):
    rows = tiny.generate_thinking_batch(PROMPTS, 12)
    for r in rows:
        assert set(r) >= {"text", "n_new", "finish", "close_at", "prompt_tokens", "batch_seconds"}
        assert "lp" not in r and "ids" not in r
        assert r["n_new"] <= 12 and (r["finish"] != "length" or r["n_new"] == 12)
    assert any(r["finish"] == "length" for r in rows)  # a random model never writes the stop token within 12 tokens


def test_thinking_batch_is_greedy_and_batch_independent(tiny):
    a = tiny.generate_thinking_batch(PROMPTS, 8)
    b = tiny.generate_thinking_batch(PROMPTS, 8)
    assert [r["text"] for r in a] == [r["text"] for r in b]
    single = tiny.generate_thinking_batch([PROMPTS[1]], 8)[0]
    assert single["text"] == a[1]["text"]


def test_off_path_is_the_inherited_generate_batch(tiny):
    from probe_validity.generate import Runner
    tiny.thinking = False
    try:
        ours = tiny.generate_batch(PROMPTS, 6)
        parent = Runner.generate_batch(tiny, PROMPTS, 6)
    finally:
        tiny.thinking = True
    assert [r["text"] for r in ours] == [r["text"] for r in parent]
    assert "lp" in ours[0]  # the off arm keeps its logits, as in the stored runs


def test_meta_records_thinking_cap_and_decoding(tiny):
    meta = tiny.meta(8192, {"temperature": 0.6})
    assert meta["thinking"] is True and meta["cap"] == 8192 and meta["sampling"] == {"temperature": 0.6}
    assert meta["generation_config"]["max_new_tokens"] == 8192 and "gpu" in meta
