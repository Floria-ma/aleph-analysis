#!/bin/bash
#SBATCH --job-name=tracking-stress
#SBATCH --time=2-00:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --output=tracking-stress-%j.out
#SBATCH --error=tracking-stress-%j.err

set -euo pipefail

# Add the module/virtual-environment setup used by your aleph-analysis checkout.
# module load python/3.11
# source /path/to/venv/bin/activate

ANALYSIS_DIR=/path/to/R_b
BUNDLE_DIR=${ANALYSIS_DIR}/evaluation/tracking_smearing_stress
MC_DIR=/path/to/eventlevel/mc
MODEL=/path/to/model.onnx
PREPROCESS=/path/to/preprocess.json
TRANSLATION=${ANALYSIS_DIR}/evaluation/translations/translations.json
STRESS_SCORES=/path/to/tracking_stress_scores

cd "${BUNDLE_DIR}"

python -u run_stress_inference.py \
  --analysis-dir "${ANALYSIS_DIR}" \
  --mc-dir "${MC_DIR}" \
  --model "${MODEL}" \
  --preprocess "${PREPROCESS}" \
  --translation "${TRANSLATION}" \
  --output-dir "${STRESS_SCORES}" \
  --strengths 100 200 300 \
  --workers 2 \
  --onnx-threads 2

# Run analyze_efficiencies.py separately after all inference outputs are ready.
# Heatmaps are disabled unless that command includes --make-heatmaps.
