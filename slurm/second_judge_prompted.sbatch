#!/bin/bash -l
# Qwen judge on the prompting baseline: small models (base/prompted/trained) and large models
# (base/prompted), 18 training personas x 90 test queries. Needs index_mapping_prompted.csv (written by judge_gemini.py, also with --dry-run). If the
# Gemini ratings of the prompted outputs are not there yet, only the second judge is reported; re-run
# second_judge.py prompted ... --agreement-only after they arrive. Base/trained items already in the
# robustness ratings file are skipped.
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
#SBATCH --time=8:00:00

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
export ENV_MODE="permanent"
export ENV_NAME="safe-actor"
module load python/3.12.9

export HF_HOME="/tmp"
: "${HF_TOKEN:?HF_TOKEN is not set in your environment -- export it before sbatch}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export HF_XET_HIGH_PERFORMANCE=1

[ -f index_mapping_prompted.csv ] || { echo "Missing index_mapping_prompted.csv -- commit/push it from where judge_gemini.py ran" >&2; exit 1; }

python -u second_judge.py prompted --model Qwen/Qwen3.8-27B --chat-template-kwargs '{"enable_thinking": false}'

module purge
