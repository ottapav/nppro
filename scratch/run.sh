S=$PWD; export OMP_NUM_THREADS=1
one() {  # label, commit, patch
  git worktree add -q --detach /tmp/$1 $2; cd /tmp/$1
  if [ -n "$3" ]; then sed -i "s/kernels::half_digits(kernels::machine_eps<T>())/$3/" cpp/src/predict.hpp; git diff --stat | cat; fi
  uv sync -q --python 3.14 --group test
  echo "== $1"; for i in 1 2; do uv run --no-sync python benchmarks/libraries.py miplib --timeout 60 --only roll3000 --out /tmp/$1.json 2>&1 | grep -E "^roll|Error"; done
  cd $S
}
one before139 ae7fcea ""
one with139 8f6e569 ""
one now origin/main ""
one now_1e4eps origin/main "(1e4 * kernels::machine_eps<T>())"
