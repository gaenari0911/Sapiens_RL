#!/bin/bash
set -eo pipefail
f=$(cd "$(dirname "$0")" && pwd)
d=$(dirname "$f")
root=$(cd "$d/../../.." && pwd)
source "$root/activate-v100.sh"
cd "$root/mission"
export PYTHONPATH="$f:$d/src:$d:$d/prep:$PWD/scripts:${PYTHONPATH:-}" MUJOCO_GL=disable PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
test ! -e "$f/training"
trap 'echo $? > "$f/FAILED"' ERR
(cd "$d"; sha256sum --quiet -c lap.sha256; sha256sum --quiet -c prep.sha256; sha256sum --quiet -c artifacts.sha256)
sha256sum --quiet -c "$d/weights.sha256"
sha256sum --quiet -c "$d/teachers.sha256"
(cd "$f"; sha256sum --quiet -c code.sha256)
date -u > "$f/START"
python -u "$f/refine.py" --train --mix focus --lr 0.00003 --resume "$d/training/plus_400.pt" --align-reference "$d/training/plus_300.pt" --reference-weight 1 --updates 600 --out "$f/training" > "$f/train.log" 2>&1
date -u > "$f/TRAINED"
cd "$f"
for i in 450 500 550 600; do
  python -u "$f/eval90.py" --checkpoint "$f/training/plus_$i.pt" --out "$f/$i/lap" > "$f/eval_$i.log" 2>&1
  python "$d/analyze_integrated_lap.py" "$i/lap" > "$i/analysis.log"
  python "$f/diagnose.py" "$i" --no-plot >> "$i/analysis.log"
  python - "$d" "$i" <<'PY' >> "$i/analysis.log"
import torch,sys
a,b=[torch.load(x+"/lap/initial.pt",map_location="cpu",weights_only=True) for x in sys.argv[1:]]
assert set(a)==set(b)
for k in a:torch.testing.assert_close(a[k],b[k],rtol=0,atol=0)
print("paired",list(a))
PY
done
sha256sum training/* train.log eval_*.log */{analysis.log,attempts.csv,metrics.json,diagnosis.csv,lap/scores.csv,lap/results.json} > results.sha256
date -u > DONE

