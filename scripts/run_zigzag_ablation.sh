#!/usr/bin/env bash
# Run from mission/ with the project environment activated.
set -euo pipefail

output=$1
seed=$2
updates=$3
device=${4:-cuda:0}
worlds=${5:-256}
steps=${6:-16}
shift "$(( $# < 6 ? $# : 6 ))"
arms=("$@")
if (("${#arms[@]}" == 0)); then
  arms=(A B C D)
fi
milestones=()
if ((updates == 400)); then
  milestones=(--milestones 100 200)
fi
mkdir -p "$output"

for arm in "${arms[@]}"; do
  case "$arm" in
    A) args=(--stage zigzag) ;;
    B|C) args=(--stage full --spawn-mode coverage --partial-goals --rollout-mix zigzag-only) ;;
    D) args=(--stage full --spawn-mode coverage --partial-goals --rollout-mix zigzag-history) ;;
    *) echo "Unknown arm $arm" >&2; exit 2 ;;
  esac
  python -u "$(dirname "${BASH_SOURCE[0]}")/train_navigation.py" "${args[@]}" --zigzag-ablation "$arm" \
    --reward-mode section_v1 --lap-observations --num-envs "$worlds" --steps-per-env "$steps" \
    "${milestones[@]}" --iterations "$updates" --seed "$seed" --device "$device" --output "$output/$arm" \
    2>&1 | tee "$output/$arm.log"
  cmp "$output/A/initial_state.sha256" "$output/$arm/initial_state.sha256"
  test -f "$output/$arm/model_$((updates-1)).pt"
done
