source "$(dirname "$0")/env.sh"
cd "$here"
trap 'date -u > TRAIN_FAILED' ERR
test ! -e START
date -u > START
(cd "$f"; grep 'plus_550.pt' training.sha256|sha256sum -c -; sha256sum --quiet -c code.sha256)
cd "$root/mission"
sha256sum --quiet -c "$d/weights.sha256"
sha256sum --quiet -c "$d/teachers.sha256"
pids=()
for arm in A B C D; do
    (python -u "$here/train.py" "$arm" > "$here/$arm.log" 2>&1 || { date -u > "$here/${arm}_FAILED"; exit 1; }) &
    pids+=("$!")
    sleep 2
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
test "$rc" -eq 0
cd "$here"
sha256sum [ABCD]/plus_*.pt > trained.sha256
date -u > TRAINED
trap 'date -u > EVAL_FAILED' ERR
bash "$here/evaluate.sh" > "$here/evaluate.log" 2>&1
date -u > EVAL_DONE

