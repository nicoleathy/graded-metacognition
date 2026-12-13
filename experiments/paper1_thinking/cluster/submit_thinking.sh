#!/bin/bash
# Print (default) or run (with --go) the sbatch command of every "ready" row of thinking_jobs.tsv for one phase.
#   experiments/paper1_thinking/cluster/submit_thinking.sh pilot          # dry run: nothing is submitted
#   experiments/paper1_thinking/cluster/submit_thinking.sh pilot --go     # only with the user's go-ahead; main only after the freeze
# main needs a long time limit: give --time (and the QOS that allows it) in P1_SBATCH_ARGS. A killed job resumes when resubmitted.
# Extra sbatch arguments for all jobs go in P1_SBATCH_ARGS (e.g. "--partition=gpu --account=myproject"). To pin a card on a SLURM cluster, put the cluster's own
# selector for each card in P1_SBATCH_ARGS_<KEY>, KEY being A100, RTX3090 or L40S (e.g. P1_SBATCH_ARGS_L40S="--gres=gpu:l40s:1"). The job checks the card either way.
set -euo pipefail
cd "$(dirname "$0")/../../.."
PHASE="${1:?phase: pilot, regression or main}"
go=0; [ "${2:-}" = "--go" ] && go=1
if [ "$PHASE" = "main" ] && [ "$go" = 1 ]; then : "${P1_PLAN_HASH:?main only after the freeze}"; : "${P1_CAP:?}"; : "${P1_SAMPLING:?}"; fi
while IFS=$'\t' read -r model card gb status _note; do
  case "$model" in ''|'#'*) continue;; esac
  [ "$status" = "ready" ] || { echo "skip $model ($status)"; continue; }
  key=$(echo "$card" | tr -d ' -' | sed -E 's/^(A100).*/\1/; s/^(RTX3090).*/\1/; s/^(L40S).*/\1/')
  var="P1_SBATCH_ARGS_${key}"; extra="${P1_SBATCH_ARGS:-} ${!var:-}"
  sets="-"; [ "$PHASE" = "main" ] && sets="mmlu mmlu_pro_eng supergpqa_mfg triviaqa"   # main: one job per model and dataset (12)
  for d in $sets; do
    [ "$d" = "-" ] && d=""
    cmd="P1_EXPECT_CARD='$card' sbatch --job-name=p1think-${PHASE}-${model##*/}${d:+-$d} --export=ALL $extra experiments/paper1_thinking/cluster/thinking.sbatch $model $PHASE $d"
    if [ "$go" = 1 ]; then eval "$cmd" </dev/null; else echo "$cmd"; fi
  done
done < experiments/paper1_thinking/cluster/thinking_jobs.tsv
[ "$go" = 1 ] || echo "(dry run: nothing submitted; add --go)"
