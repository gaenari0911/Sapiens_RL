#!/usr/bin/env bash
# Run after the four training processes finish, in the same Python environment.
set -euo pipefail
run=$1
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
checkpoints=()
for arm in A B C D; do
  cmp "$run/A/initial_state.sha256" "$run/$arm/initial_state.sha256"
  checkpoints+=("$run/$arm/model_99.pt")
done
python -u "$script_dir/evaluate_zigzag_ablation.py" "${checkpoints[@]}" \
  --device cuda:0 --output "$run/evaluation"
for arm in A B C D; do
  python -u "$script_dir/export_navigation.py" "$run/$arm/model_99.pt" --output "$run/$arm/policy.onnx"
done
