#!/bin/bash
# One phase of the thinking experiment for ONE model, on this machine and card. Works under SLURM (thinking.sbatch) or by hand. From the repository root:
#   P1_EXPECT_CARD="A100-SXM4-40GB" experiments/paper1_thinking/cluster/run_thinking_job.sh Qwen/Qwen3-1.7B pilot
#   P1_EXPECT_CARD="A100-SXM4-40GB" experiments/paper1_thinking/cluster/run_thinking_job.sh Qwen/Qwen3-1.7B regression
#   P1_EXPECT_CARD=... P1_PLAN_HASH=<hash of the frozen plan> P1_CAP=<cap> P1_SAMPLING=<greedy|qwen3> experiments/paper1_thinking/cluster/run_thinking_job.sh <model> main
#
# pilot       thinking on, MMLU, the first P1_PILOT_N (200) items, every cell, at the maximum cap (8192 unless P1_CAP is set), greedy unless P1_SAMPLING=qwen3.
#             Then prints truncation at 2,048, 4,096 and 8,192 tokens and the time per batch. Output: runs/thinking_pilot_<sampling>.
# regression  thinking OFF through the inherited code, the first P1_REG_N (200) MMLU items, then compares the parsed labels with
#             replication_w1 (same model, same card). Output: runs/thinking_regression.
# main        thinking on, the study items (plan revision 4: MMLU 1,000, MMLU-Pro 969, SuperGPQA 324, TriviaQA 500) and the study cells, or the one dataset given as
#             the third argument, or the one cell of that dataset given as the fourth (the submit script starts one job per model, dataset and cell); with
#             P1_SAMPLING=qwen3 also the sampled off arm of the same cell. Refuses to start without P1_PLAN_HASH (the hash of the frozen plan), P1_CAP and
#             P1_SAMPLING, so a confirmatory run cannot happen before the freeze. Output: runs/thinking_main. A finished cell leaves <cell>.done next to its rows.
# The job never uses a token (offline), refuses a card other than P1_EXPECT_CARD, and refuses a tree with local changes to tracked files.
set -euo pipefail
MODEL="${1:?model id, e.g. Qwen/Qwen3-4B}"
PHASE="${2:?phase: pilot, regression or main}"
CARD="${P1_EXPECT_CARD:?the card this model must run on, e.g. A100-SXM4-40GB (see thinking_jobs.tsv)}"
cd "$(dirname "$0")/../../.."
PY="${PYTHON:-python}"
slug="${MODEL//\//__}"
RUN="experiments/paper1_thinking/run_thinking.py"
REPORT="experiments/paper1_thinking/report.py"
MC="mmlu mmlu_pro_eng supergpqa_mfg"
DATASET="${3:-}"                                         # main only: one dataset per job (empty = all four)
CELL="${4:-}"                                            # main only: one cell per job (empty = every study cell of the dataset)
ONLY="${CELL:+--only $CELL}"
if [ -n "$CELL" ] && [ -z "$DATASET" ]; then echo "a cell needs its dataset"; exit 1; fi
tag="${slug}${DATASET:+_$DATASET}${CELL:+_$CELL}"
mkdir -p experiments/paper1/runs/logs
log="experiments/paper1/runs/logs/thinking_${PHASE}_${tag}.log"
echo "=== $MODEL | phase $PHASE | expected card $CARD | $(date '+%F %T') | host $(hostname) | commit $(git rev-parse HEAD 2>/dev/null || echo unknown)" | tee -a "$log"
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then echo "!!! the working tree has local changes: use a clean checkout (commit the runner first)" | tee -a "$log"; exit 1; fi
GPU=$("$PY" - <<'PY'
import torch
assert torch.cuda.is_available(), "no GPU visible: a CPU run would be a different platform and far too slow"
print(torch.cuda.get_device_name(0))
PY
)
echo "card: $GPU" | tee -a "$log"
case "$GPU" in *"$CARD"*) ;; *) echo "!!! this card is '$GPU', not '$CARD': the model's runs must share one card. Stop." | tee -a "$log"; exit 1;; esac
env -u PROBE_WORDING "$PY" -m pytest tests/probe_validity -q -x   # nothing starts if the tests fail

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"   # less fragmentation at the memory limit; does not change replies
echo "PYTORCH_CUDA_ALLOC_CONF=$PYTORCH_CUDA_ALLOC_CONF" | tee -a "$log"
SAMPLING="${P1_SAMPLING:-greedy}"
BATCH="${P1_BATCH:+--batch-size $P1_BATCH}"                # thinking on only, if the pilot runs out of memory (record it in the plan)
case "$PHASE" in
  pilot)
    N="${P1_PILOT_N:-200}"; CAP="${P1_CAP:-8192}"; OUT="thinking_pilot_${SAMPLING}"
    smoke="thinking_smoke_pilot_$(date +%Y%m%d%H%M%S)"
    "$PY" "$RUN" --model "$MODEL" --dataset mmlu --arm on --cap 64 --limit 16 --only yesno_embedded --sampling "$SAMPLING" --out "$smoke"   # 16 items, one cell, scratch directory
    "$PY" "$RUN" --model "$MODEL" --dataset mmlu --arm on --cap "$CAP" --limit "$N" --sampling "$SAMPLING" $BATCH --out "$OUT" >> "$log" 2>&1
    "$PY" "$REPORT" pilot --dir "experiments/paper1/runs/$OUT/$slug/mmlu" | tee -a "$log"
    ;;
  regression)
    N="${P1_REG_N:-200}"; OUT="thinking_regression"
    smoke="thinking_smoke_regression_$(date +%Y%m%d%H%M%S)"
    "$PY" "$RUN" --model "$MODEL" --dataset mmlu --arm off --limit 16 --only yesno_embedded --out "$smoke"
    "$PY" "$RUN" --model "$MODEL" --dataset mmlu --arm off --limit "$N" --out "$OUT" >> "$log" 2>&1
    stored="experiments/paper1/runs/replication_w1/$slug/mmlu"
    echo "-- mmlu: thinking off, new runner against $stored" | tee -a "$log"
    "$PY" "$REPORT" regression --new "experiments/paper1/runs/$OUT/$slug/mmlu" --stored "$stored" | tee -a "$log"
    ;;
  main)
    : "${P1_PLAN_HASH:?main runs only after the freeze: give the hash of the frozen plan}"
    : "${P1_CAP:?give the cap the plan fixed}"
    case "${P1_SAMPLING:-}" in greedy|qwen3) ;; *) echo "!!! give the decoding the plan fixed: P1_SAMPLING=greedy or qwen3"; exit 1;; esac
    OUT="thinking_main"
    echo "frozen plan hash: $P1_PLAN_HASH | cap $P1_CAP | decoding $SAMPLING" | tee -a "$log"
    for d in ${DATASET:-$MC triviaqa}; do
      "$PY" "$RUN" --model "$MODEL" --dataset "$d" --arm on --items study $ONLY --cap "$P1_CAP" --sampling "$SAMPLING" $BATCH --out "$OUT" >> "$log" 2>&1
      if [ "$SAMPLING" = "qwen3" ] && [ "$d" != "triviaqa" ]; then   # sampled decoding applies to both arms; TriviaQA has no off-arm contrast
        "$PY" "$RUN" --model "$MODEL" --dataset "$d" --arm off --items study $ONLY --sampling qwen3 --out thinking_off_sampled >> "$log" 2>&1
      fi
      [ -n "$CELL" ] && date '+%F %T' > "experiments/paper1/runs/$OUT/$slug/$d/$CELL.done"
    done
    echo "$P1_PLAN_HASH" > "experiments/paper1/runs/$OUT/$slug/PLAN_HASH.txt"
    ;;
  *) echo "unknown phase $PHASE"; exit 1;;
esac

# Pack what this phase wrote, with a checksum and a provenance note (nothing is deleted or overwritten).
dir="experiments/paper1/runs"
outs=$(cd "$dir" && ls -d thinking_*/"$slug" 2>/dev/null | grep -v smoke | grep -E "thinking_${PHASE}$([ "$PHASE" = main ] && echo "|thinking_off_sampled")" || true)
if [ -n "$DATASET" ]; then   # other jobs may still be writing: a per-cell job packs its own cell's files, not the folder
  if [ -n "$CELL" ]; then
    outs="thinking_main/$slug/PLAN_HASH.txt thinking_main/$slug/$DATASET/meta.json thinking_main/$slug/$DATASET/$CELL.jsonl thinking_main/$slug/$DATASET/$CELL.done"
    [ -f "$dir/thinking_off_sampled/$slug/$DATASET/$CELL.jsonl" ] && outs="$outs thinking_off_sampled/$slug/$DATASET/meta.json thinking_off_sampled/$slug/$DATASET/$CELL.jsonl"
  else
    outs="thinking_main/$slug/$DATASET thinking_main/$slug/PLAN_HASH.txt"; [ -d "$dir/thinking_off_sampled/$slug/$DATASET" ] && outs="$outs thinking_off_sampled/$slug/$DATASET"
  fi
fi
pack="experiments/paper1/cluster/packages/p1_thinking_${PHASE}_${tag}_$(date +%Y%m%d-%H%M).tar.gz"
mkdir -p "$(dirname "$pack")"
{ echo "model: $MODEL"; echo "phase: $PHASE"; echo "card: $GPU"; echo "packed: $(date '+%F %T')"; echo "host: $(hostname)"; echo "commit: $(git rev-parse HEAD 2>/dev/null || echo unknown)"; } > "$dir/thinking_${PHASE}_PACKAGED_${tag}.txt"
tar -czf "$pack" -C "$dir" $outs "thinking_${PHASE}_PACKAGED_${tag}.txt"
( cd "$(dirname "$pack")" && { command -v sha256sum >/dev/null && sha256sum "$(basename "$pack")" || shasum -a 256 "$(basename "$pack")"; } > "$(basename "$pack").sha256" )
echo "$pack"; cat "$pack.sha256"
echo "=== finished $MODEL $PHASE | $(date '+%F %T')" | tee -a "$log"
