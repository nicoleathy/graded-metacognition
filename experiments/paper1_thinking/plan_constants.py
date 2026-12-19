"""What the plan fixes about the design, in one place (no torch, no datasets): run_thinking.py and go_no_go.py both read it."""

from pathlib import Path

HERE = Path(__file__).resolve().parent

MC_DATASETS = ("mmlu", "mmlu_pro_eng", "supergpqa_mfg")
OPEN_DATASETS = ("triviaqa",)
# Scope cut of the 15 Dec proposal (plan revision 4): yesno_stem is dropped from the main run because no hypothesis T1 to T5 uses it.
MC_CELLS = ("yesno_embedded", "yesno_raw", "letters_raw", "letters_optdigits", "digits_raw", "digits_optdigits", "direct_clean")  # 6 probe cells + the answer pass
CHECK_CELLS = ("yesno_embedded", "yesno_raw", "yesno_stem", "letters_raw", "letters_optdigits", "digits_raw", "digits_optdigits", "direct_clean")  # pilot and regression: all stored cells
OPEN_CELLS = ("yesno_raw",)  # TriviaQA: the T5 pipeline check
# Items of the main run ("study" items). MMLU: 1,000 drawn at random (seed 0) from the 2,000 of the replication, none from the 500 development items
# (the first 500 of the 2,000). TriviaQA: 500 drawn the same way. The other two sets are used whole. The pilot and the regression check use the first N
# items of the replication manifest (--items full).
STUDY_MANIFESTS = {"mmlu": "mmlu_thinking_n1000", "triviaqa": "triviaqa_thinking_n500"}
STUDY_SEED = 0
EXPECTED_N = {"mmlu": 1000, "mmlu_pro_eng": 969, "supergpqa_mfg": 324, "triviaqa": 500}
STUDY_MANIFEST_DIR = HERE / "manifests"


# Filled plan of 14 Dec (not yet frozen)
BATCH_SIZE = 16  # off arm, regression run, and thinking on unless listed below
# 4B: 16 replies at the 8,192 cap do not fit its 24 GB card. 8B: the greedy pilot ran out of memory at batch 16 on the L40S (plan section 3: halve and record).
THINKING_BATCH_SIZE = {"Qwen/Qwen3-4B": 8, "Qwen/Qwen3-8B": 8}
REGRESSION_DATASET, REGRESSION_N, REGRESSION_MIN = "mmlu", 200, 0.95  # label match, in every cell
REGRESSION_CELLS = tuple(c for c in CHECK_CELLS if c != "direct_clean")  # the seven stored probe cells are gated
PARSER_MAX_DISAGREEMENT = 0.05


def cells_for(dataset: str) -> tuple[str, ...]:
    return MC_CELLS if dataset in MC_DATASETS else OPEN_CELLS


def study_manifest_name(dataset: str) -> str | None:
    """The thinking study's own item list for a dataset, or None if the replication's manifest is used whole."""
    return STUDY_MANIFESTS.get(dataset)


def manifest_path(dataset: str, study: bool, replication_dir: Path, replication_name: str) -> Path:
    """The study's own list when study is set and the dataset has one, else the replication's manifest."""
    name = study_manifest_name(dataset) if study else None
    return STUDY_MANIFEST_DIR / f"{name}.json" if name else replication_dir / f"{replication_name}.json"
