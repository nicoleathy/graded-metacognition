#!/bin/bash
# SLURM wrapper around run_thinking_job.sh: one model and one phase per job (main: one model, dataset and cell per job: arguments 3 and 4). Submit from the repository root (submit_thinking.sh does it for every ready row).
#   P1_EXPECT_CARD="A100-SXM4-40GB" sbatch --partition=<gpu> --account=<account> --gres=gpu:1 --mem=64G --time=24:00:00 \
#       --export=ALL experiments/paper1_thinking/cluster/thinking.sbatch Qwen/Qwen3-1.7B pilot
# Time: a pilot is about 7 hours per model in the worst case (assumption, to be replaced by the pilot's own timing); the main phase is longer: raise --time.
#SBATCH --job-name=p1-thinking
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=p1-thinking-%x-%j.out
set -euo pipefail
MODEL="${1:-${MODEL:-}}"
PHASE="${2:-${PHASE:-}}"
: "${MODEL:?give the model id as the first argument}"
: "${PHASE:?give the phase (pilot, regression, main) as the second argument}"
cd "${SLURM_SUBMIT_DIR:?submit from the repository root}"
source "${P1_VENV:-$HOME/venvs/paper1}/bin/activate"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1            # weights and datasets were fetched beforehand; no job uses a token
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export PYTHONUNBUFFERED=1
exec bash experiments/paper1_thinking/cluster/run_thinking_job.sh "$MODEL" "$PHASE" ${3:+"$3"} ${4:+"$4"}
