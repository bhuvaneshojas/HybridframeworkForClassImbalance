#!/usr/bin/env bash
# run_all_datasets.sh
# Runs the full 10-fold experiment on all 5 NASA PROMISE datasets, then
# writes results/summary.md.
#
# Usage:
#   bash run_all_datasets.sh                  # device auto-detected
#   bash run_all_datasets.sh --device cuda    # any run_experiment.py flags pass through
#   bash run_all_datasets.sh --threshold_metric youden --seed 7

set -e
DATA_DIR="data/raw"
OUT_DIR="results"
DATASETS="CM1 JM1 KC1 PC1 MC2"
PY=${PYTHON:-python}

# Pick up --out_dir if the caller overrides it, so the summary reads the right folder.
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
    [[ "${args[$i]}" == "--out_dir" ]] && OUT_DIR="${args[$((i + 1))]}"
done

for DS in $DATASETS; do
    f="$DATA_DIR/$(echo "$DS" | tr '[:upper:]' '[:lower:]').arff"
    if [[ ! -f "$f" ]]; then
        echo "Missing $f — downloading datasets..."
        $PY download_datasets.py --out "$DATA_DIR"
        break
    fi
done

echo "============================================================"
echo " AFS-GAN + BiLSTM-Transformer + Meta-Learner"
echo " Running on: $DATASETS"
echo " Extra args: $*"
echo "============================================================"

for DS in $DATASETS; do
    echo ""
    echo "------------------------------------------------------------"
    echo " Dataset: $DS"
    echo "------------------------------------------------------------"
    $PY run_experiment.py \
        --dataset "$DS" \
        --data_path "$DATA_DIR/$(echo "$DS" | tr '[:upper:]' '[:lower:]').arff" \
        --out_dir "$OUT_DIR" \
        "$@"
done

$PY summarize_results.py --results_dir "$OUT_DIR" --datasets $DATASETS

echo ""
echo "============================================================"
echo " All experiments complete. Results saved to $OUT_DIR/"
echo "============================================================"
