S=$PWD; export OMP_NUM_THREADS=1
one() {
  git worktree add -q --detach /tmp/$1 $2; cd /tmp/$1
  [ -n "$3" ] && git apply $S/scratch/$3
  uv sync -q --python 3.14 --group test; echo "== $1"; uv run --no-sync python $S/scratch/perm.py; cd $S
}
one before139 ae7fcea ""
one now 0a25167 ""
one measured 0a25167 sys.patch
