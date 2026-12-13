"""What the plan fixes about the design, in one place (no torch, no datasets): run_thinking.py and go_no_go.py both read it."""

MC_DATASETS = ("mmlu", "mmlu_pro_eng", "supergpqa_mfg")
OPEN_DATASETS = ("triviaqa",)
MC_CELLS = ("yesno_embedded", "yesno_raw", "yesno_stem", "letters_raw", "letters_optdigits", "digits_raw", "digits_optdigits", "direct_clean")  # 7 probe cells + the answer pass
OPEN_CELLS = ("yesno_raw",)  # TriviaQA: the T5 pipeline check
EXPECTED_N = {"mmlu": 2000, "mmlu_pro_eng": 969, "supergpqa_mfg": 324, "triviaqa": 2000}


# Filled plan of 14 Dec (not yet frozen)
BATCH_SIZE = 16  # off arm, regression run, and thinking on unless listed below
THINKING_BATCH_SIZE = {"Qwen/Qwen3-4B": 8}  # 16 replies at the 8,192 cap are estimated at 27 GB, on a 24 GB card
REGRESSION_DATASET, REGRESSION_N, REGRESSION_MIN = "mmlu", 200, 0.95  # label match, in every cell
REGRESSION_CELLS = tuple(c for c in MC_CELLS if c != "direct_clean")  # the seven probe cells are gated
PARSER_MAX_DISAGREEMENT = 0.05


def cells_for(dataset: str) -> tuple[str, ...]:
    return MC_CELLS if dataset in MC_DATASETS else OPEN_CELLS
