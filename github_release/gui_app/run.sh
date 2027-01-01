#!/usr/bin/env bash
set -euo pipefail
#
# MIR Spectral Prediction System — Local Launch Script
#
# Usage:
#   bash gui_app/run.sh                      # launch with active Python env on port 8501
#   bash gui_app/run.sh --server.port 8502   # custom port
#   CONDA_ENV=my_env bash gui_app/run.sh     # optional conda environment override
#

APP_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$APP_DIR/.." && pwd)"
MODEL_DIR="$APP_DIR/models"

echo "========================================"
echo "  MIR Spectral Prediction System"
echo "  Project: $PROJECT_DIR"
echo "========================================"

if [[ -n "${CONDA_ENV:-}" ]]; then
    PY_CMD=(conda run -n "$CONDA_ENV" python)
    ST_CMD=(conda run -n "$CONDA_ENV" streamlit)
else
    PY_CMD=(python3)
    ST_CMD=(streamlit)
fi

REQUIRED_MODELS=(
    "density_scaler.pkl" "density_base_models.pkl" "density_meta_model.pkl"
    "PP_scaler.pkl" "PP_base_models.pkl" "PP_meta_model.pkl"
)
MISSING=0
for model_file in "${REQUIRED_MODELS[@]}"; do
    if [[ ! -f "$MODEL_DIR/$model_file" ]]; then
        MISSING=1
        echo "[INFO] Missing model artifact: $model_file"
    fi
done

if [[ "$MISSING" -eq 1 ]]; then
    echo "[INFO] Building synthetic demo models for local GUI verification ..."
    "${PY_CMD[@]}" "$PROJECT_DIR/demo_data/build_demo_models.py"
fi

echo "Launching Streamlit GUI ..."
cd "$PROJECT_DIR"
exec "${ST_CMD[@]}" run "$APP_DIR/app.py" "$@"
