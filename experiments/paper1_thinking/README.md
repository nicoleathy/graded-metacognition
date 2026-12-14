# Thinking runner (Qwen3 thinking on against an immediate reply)

New files only. `probe_validity/` and `experiments/paper1/*.py` are not edited, so Paper 1's hashes stay valid.

* `thinking.py`: reply splitting at the first closing tag, case classes, truncation curve, regression comparison (no model needed).
* `thinking_runner.py`: `ThinkingRunner` (subclass of the Paper 1 runner). Thinking off uses the inherited code; thinking on keeps no logits.
* `run_thinking.py`: the command line (`--arm off --sampling qwen3` is the sampled off arm, used only if the decoding rule picks sampling). Not run until the plan is approved.
* `report.py`: pilot truncation and timing, and the regression check. Read-only.
* Tests: `tests/probe_validity/test_thinking.py` (no model runs).
* `cluster/`: `thinking_jobs.tsv` (model, card, memory), `run_thinking_job.sh` (phases pilot, regression, main; refuses the wrong card, a dirty tree and, for main, a missing plan hash), `thinking.sbatch`, `submit_thinking.sh` (dry run by default). Checked for syntax and by dry run only.
* `analysis_thinking.py`, `run_analysis.py`: T1 to T5 from stored replies (paired bootstrap, the shared-label gap with same-mode and immediate answers, truncation, the verdict rule). Tests: `tests/probe_validity/test_thinking_analysis.py` (synthetic replies). Read-only on the runs; no thresholds of the frozen plan are assumed (truncation limit, minimum units and share are parameters).
* `go_no_go.py`, `plan_constants.py`: the 2 January rule applied mechanically (gates: complete, regression, truncation, evaluable, parser check, six pages; PASS, FAIL or PENDING). It reads counts, evaluability and records, never the size or direction of an effect. `sample` writes blind sheets (50 replies per model) that each author labels alone. Tests: `tests/probe_validity/test_go_no_go.py`.
