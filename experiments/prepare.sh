#!/bin/bash
set -eo pipefail
d=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$d/../../.." && pwd)
source "$root/activate-v100.sh"
cd "$root/mission"
export PYTHONPATH="$d/src:$d:$d/prep:$PWD/scripts:${PYTHONPATH:-}" MUJOCO_GL=disable PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
(cd "$d"; sha256sum --quiet -c lap.sha256; sha256sum --quiet -c prep.sha256)
sha256sum -c "$d/weights.sha256"
python -u "$d/prep/train_stage53.py" --mix focus "$@"
