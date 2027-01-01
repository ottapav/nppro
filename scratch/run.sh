S=$PWD; export OMP_NUM_THREADS=1
one() {
  git worktree add -q --detach /tmp/$1 $2; cd /tmp/$1
  [ -n "$3" ] && sed -i "s/kernels::half_digits(kernels::machine_eps<T>())/$3/" cpp/src/predict.hpp
  uv sync -q --python 3.14 --group test; echo "== $1"; uv run --no-sync python $S/scratch/perm.py; cd $S
}
one before139 ae7fcea ""
one now origin/main ""
one now_1e4 origin/main "(1e4 * kernels::machine_eps<T>())"
one now_16 origin/main "(16.0 * kernels::machine_eps<T>())"
one now_0 origin/main "0.0"
