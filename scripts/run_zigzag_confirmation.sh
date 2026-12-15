#!/usr/bin/env bash
# Confirm the screening candidate against A using three new learning seeds.
set -euo pipefail
screen=$1
output=$2
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
mkdir -p "$output"
python "$script_dir/summarize_zigzag_ablation.py" "$screen/evaluation" > "$output/screening-summary.json"
candidate=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["candidate"])' "$output/screening-summary.json")
echo "Screening candidate: $candidate"
for seed in 42 43 44; do
  run="$output/seed$seed"
  bash "$script_dir/run_zigzag_ablation.sh" "$run" "$seed" 400 cuda:0 256 16 A "$candidate"
  for iteration in 99 199 399; do
    python -u "$script_dir/evaluate_zigzag_ablation.py" \
      "$run/A/model_$iteration.pt" "$run/$candidate/model_$iteration.pt" \
      --device cuda:0 --output "$run/evaluation"
    python "$script_dir/summarize_zigzag_ablation.py" "$run/evaluation" \
      --iteration "$iteration" --arms A "$candidate" > "$run/summary-$iteration.json"
  done
  for arm in A "$candidate"; do
    python -u "$script_dir/export_navigation.py" "$run/$arm/model_399.pt" --output "$run/$arm/policy.onnx"
  done
done

python - "$output" "$candidate" <<'PYTHON'
import json
import statistics
import sys
from pathlib import Path

output, candidate = Path(sys.argv[1]), sys.argv[2]
seeds = (42, 43, 44)
report = {"candidate": candidate, "seeds": seeds, "evaluations": {}}
for iteration in (99, 199, 399):
    results = [json.loads((output / f"seed{seed}/summary-{iteration}.json").read_text())["metrics"]
               for seed in seeds]
    metrics = {}
    for suite, values in results[0]["A"].items():
        metrics[suite] = {}
        for metric in values:
            baseline = [r["A"][suite][metric] for r in results]
            comparison = [r[candidate][suite][metric] for r in results]
            differences = [b - a for a, b in zip(baseline, comparison, strict=True)]
            metrics[suite][metric] = {"A": baseline, candidate: comparison,
                                      "paired_differences": differences,
                                      "mean_paired_difference": statistics.mean(differences)}
    report["evaluations"][iteration + 1] = metrics
(output / "paired-summary.json").write_text(json.dumps(report, indent=2) + "\n")
PYTHON
