set -e
S=$PWD; export OMP_NUM_THREADS=1
one() {  # label, commit, instrument?
  git worktree add -q --detach /tmp/$1 $2; cd /tmp/$1
  [ "$3" = 1 ] && python3 $S/scratch/instr.py /tmp/$1 > /dev/null
  uv sync -q --python 3.14 --group test
  echo "== $1"; uv run --no-sync python benchmarks/libraries.py miplib --timeout 60 --only roll3000 --out /tmp/$1.json 2>&1 | grep -E "^roll|PROF|Error"
  cd $S
}
one plain_old a94ac67 0
one plain_new origin/main 0
one prof_old a94ac67 1
one prof_new origin/main 1
