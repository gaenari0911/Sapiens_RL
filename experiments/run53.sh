#!/bin/bash
set -eo pipefail
d=$(cd "$(dirname "$0")" && pwd)
project=$(cd "$d/../../.." && pwd)
cd "$d"
test ! -e training && test ! -e START || exit 73
exec 9>"$d/launch.lock"
flock -n 9 || exit 74
trap 'echo $? > "$d/FAILED"' ERR
source "$project/activate-v100.sh"
cd "$d"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum --quiet -c launch.sha256
sha256sum --quiet -c lap.sha256
sha256sum --quiet -c prep.sha256
(cd "$project/mission"; sha256sum --quiet -c "$d/weights.sha256"; sha256sum --quiet -c "$d/teachers.sha256")
date -u +%FT%TZ > QUEUED
for n in {1..360}; do
  if test -s results.sha256; then break; fi
  if grep -q Traceback lap.log; then break; fi
  sleep 5
done
test -s results.sha256
sha256sum --quiet -c results.sha256
python -u analyze_integrated_lap.py lap > analysis.log
python -u diagnose_lap_ball.py . --no-plot >> analysis.log
python - <<'PY'
import csv,json
from pathlib import Path
m=json.loads(Path("metrics.json").read_text())
assert len(list(csv.DictReader(open("diagnosis.csv"))))==m["n"]==m["reached"]["start"]==64
assert m["reached"]["goal"]==m["reached"]["cp3"] and m["reached"]["aligned"]>m["reached"]["goal"]
assert "headless limit" not in m["reasons"]
assert not any("already ended False" in line for line in open("lap.log"))
print("Confirmed", m["reached"],m["reasons"],flush=True)
PY
date -u +%FT%TZ > ANALYZED
date -u +%FT%TZ > START
bash "$d/prepare.sh" --train --updates 400 --out "$d/training" > train.log 2>&1 &
pid=$!
echo "$pid" > train.pid
for n in 100 200 300 400; do
  while ! grep -q '^UPDATE .*"update": '"$n," train.log && kill -0 "$pid" 2>/dev/null; do sleep 12; done
  if ! grep -q '^UPDATE .*"update": '"$n," train.log; then break; fi
  sha256sum "training/plus_$n.pt" > "stage_$n.tmp"
  mv "stage_$n.tmp" "stage_$n.sha256"
done
wait "$pid"
for n in 100 200 300 400; do
  sha256sum --quiet -c "stage_$n.sha256"
done
sha256sum train.log training/* stage_*.sha256 > artifacts.sha256
date -u +%FT%TZ > DONE

