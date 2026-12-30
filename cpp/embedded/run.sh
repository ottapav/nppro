#!/bin/sh
# Run a program on an emulated board: run.sh BOARD PROGRAM [ARGUMENT ...]
board=$1 program=$2
shift 2
exec qemu-system-arm -M "$board" -display none -monitor none -serial none -icount shift=0 \
  -semihosting-config enable=on,target=native -kernel "$program" -append "$*"
