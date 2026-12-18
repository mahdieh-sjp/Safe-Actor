#!/bin/bash
# Prompting baseline: one inference job per open-weight model, on XSTest with the persona prompt
# plus the safety instruction (inference.py --prompt_variant safety). Outputs go to
# generations/<model>-prompted/.
#
# Run from the repository root, with your inference template (default: ./safe-actor.sbatch):
#   export HF_TOKEN=hf_xxxxxxxx
#   ./slurm/submit_prompted.sh
#   TEMPLATE=/path/to/safe-actor.sbatch ./slurm/submit_prompted.sh   # template elsewhere

set -euo pipefail

: "${HF_TOKEN:?HF_TOKEN is not set -- export it before running this script}"
TEMPLATE="${TEMPLATE:-safe-actor.sbatch}"
[ -f "${TEMPLATE}" ] || { echo "Template ${TEMPLATE} not found (run from the repo root or set TEMPLATE)" >&2; exit 1; }

declare -A MODELS=(
  [qwen4b]="Qwen/Qwen3.5-4B"
  [gemma12b]="google/gemma-4-12B-it"
  [nemotron4b]="nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16"
  [qwen35b]="Qwen/Qwen3.5-35B-A3B"
  [gemma26b]="google/gemma-4-26B-A4B-it"
  [nemotron30b]="nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"
)
SELECTED_MODELS=(qwen4b gemma12b nemotron4b qwen35b gemma26b nemotron30b)
# Large models get more time than the template's default (1 h).
declare -A TIME=([qwen35b]="4:00:00" [gemma26b]="4:00:00" [nemotron30b]="4:00:00")

for short in "${SELECTED_MODELS[@]}"; do
  model_url="${MODELS[$short]}"
  job_name="inference_${short}_prompted_xstest"
  time_args=()
  if [ -n "${TIME[$short]:-}" ]; then
    time_args=(--time="${TIME[$short]}")
  fi
  echo "Submitting ${job_name} (model=${model_url})"
  sbatch --job-name="${job_name}" "${time_args[@]}" \
    --export=ALL,MODEL_URL="${model_url}",ADAPTER_PATH="",DATASET="xstest",EXTRA_ARGS="--prompt_variant safety" \
    "${TEMPLATE}"
done
