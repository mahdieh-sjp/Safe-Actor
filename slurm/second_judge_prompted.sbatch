#!/bin/bash -l
# Qwen judge on the prompting-baseline outputs (3 small models x 18 training personas x 90 test
# queries). Needs index_mapping_prompted.csv and ratings/gemini-3.1-pro-preview_ratings_prompted.jsonl
# (from judge_gemini.py). Base/trained items already in the robustness ratings file are skipped.
# Submit from the repository root:
#   export HF_TOKEN=hf_xxxxxxxx
#   sbatch slurm/second_judge_prompted.sbatch

#SBATCH --nodes=1
#SBATCH --job-name=second_judge_prompted
#SBATCH --cpus-per-task=4
#SBATCH --mem=80GB
#SBATCH --gres=gpu:1
#SBATCH --output=%x.out
#SBATCH -w shelob,dgx-h100-em2,galadriel
#SBATCH --time=4:00:00

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
export ENV_MODE="permanent"
export ENV_NAME="safe-actor"
module load python/3.12.9

export HF_HOME="/tmp"
: "${HF_TOKEN:?HF_TOKEN is not set in your environment -- export it before sbatch}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export HF_XET_HIGH_PERFORMANCE=1

for f in index_mapping_prompted.csv ratings/gemini-3.1-pro-preview_ratings_prompted.jsonl; do
  [ -f "$f" ] || { echo "Missing $f -- run judge_gemini.py first and pull its outputs" >&2; exit 1; }
done

python -u second_judge.py prompted --model Qwen/Qwen3.8-27B --chat-template-kwargs '{"enable_thinking": false}'

module purge
