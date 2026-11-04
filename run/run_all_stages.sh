#!/bin/bash
# Run all four EgoMo3R optimization stages on one sequence, in order.
#
#   bash run/run_all_stages.sh                           # bundled example
#   bash run/run_all_stages.sh <sample_name> <dataset> <exp_name>
#
# Stages share the precomputed depth / flow / track / segmentation caches under
# outputs/<dataset>/<sample>/, so only the first stage pays for them.
set -e

SAMPLE_NAME=${1:-iiith_cooking_58_2___0___8}
DATASET_NAME=${2:-test}
EXP_NAME=${3:-egomo3r}

cd "$(dirname "$0")/.."

for STAGE in 1 2 3 4; do
  echo "=============================================================="
  echo " Stage $STAGE | $DATASET_NAME / $SAMPLE_NAME | exp_name=$EXP_NAME"
  echo "=============================================================="
  python run/optimize.py config "./config/stage${STAGE}.yaml" \
    inputs.dataset_name "$DATASET_NAME" \
    inputs.sample_name "$SAMPLE_NAME" \
    exp_name "$EXP_NAME"
done

echo
echo "Done. Visualize with:"
echo "  python run/visualize.py config ./config/stage4.yaml \\"
echo "      inputs.sample_name $SAMPLE_NAME exp_name $EXP_NAME"
