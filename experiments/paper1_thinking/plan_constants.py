"""What the plan fixes about the design, in one place (no torch, no datasets): run_thinking.py and go_no_go.py both read it."""

MC_DATASETS = ("mmlu", "mmlu_pro_eng", "supergpqa_mfg")
OPEN_DATASETS = ("triviaqa",)
MC_CELLS = ("yesno_embedded", "yesno_raw", "yesno_stem", "letters_raw", "letters_optdigits", "digits_raw", "digits_optdigits", "direct_clean")  # 7 probe cells + the answer pass
OPEN_CELLS = ("yesno_raw",)  # TriviaQA: the T5 pipeline check
EXPECTED_N = {"mmlu": 2000, "mmlu_pro_eng": 969, "supergpqa_mfg": 324, "triviaqa": 2000}


def cells_for(dataset: str) -> tuple[str, ...]:
    return MC_CELLS if dataset in MC_DATASETS else OPEN_CELLS
