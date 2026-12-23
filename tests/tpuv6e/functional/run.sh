#!/usr/bin/env bash
# The tpuv6e example's matrix unit and its two cross-lane units on Spike or QEMU, against a formula, and what it refuses; on tests/tpu/functional's machine
# (also with tpu_mxu_units: 2) and common.h. Called by tests/tpuv6e/run.sh, once for each simulator.
# Usage: [SIM=spike|qemu] [QEMU=<qemu-riscv64>] tests/tpuv6e/functional/run.sh <build-dir> <spike> <pk>
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
[ $# -ge 3 ] || { sed -n '2,4p' "${BASH_SOURCE[0]}" >&2; exit 2; }
source "$HERE/../../../scripts/sim.sh" "$1" "$2" "$3"
SIM=${SIM:-spike}
MODEL="$BUILD/libtpuv6e.so"
OUT="$BUILD/tpuv6e-functional-$SIM"
MACHINE="$HERE/../../tpu/functional"
for needed in "$MODEL" "$MACHINE/machine.yml" "$MACHINE/common.h"; do
  [ -e "$needed" ] || { echo "$needed: not found" >&2; exit 2; }
done
failed=0
rm -rf "$OUT" && mkdir -p "$OUT" || exit 2

# Where kernels.S is linked, and the range Spike runs in every lane.
KERNEL_BASE=0x2000000
KERNEL_RANGE=2000000:2100000

clang --target=riscv64 -march=rv64gcv_xsfvcp -c "$HERE/kernels.S" -o "$OUT/kernels.o" || { echo "FAIL  kernels.S does not build"; exit 2; }
riscv64-unknown-elf-gcc -O1 -Wall -Werror -static -march=rv64gc -mabi=lp64d -Wl,--section-start=pytorchsim_compute_kernel=$KERNEL_BASE \
  -I "$MACHINE" "$HERE/mxu.c" "$OUT/kernels.o" -o "$OUT/mxu" || { echo "FAIL  mxu.c does not build"; exit 2; }
riscv64-unknown-elf-gcc -O1 -Wall -Werror -static -march=rv64gc -mabi=lp64d -Wl,--section-start=pytorchsim_compute_kernel=$KERNEL_BASE \
  -I "$MACHINE" "$HERE/xlu_units.c" "$OUT/kernels.o" -o "$OUT/xlu_units" || { echo "FAIL  xlu_units.c does not build"; exit 2; }

# on_model <name> -- <program> [arguments]: standard output to $OUT/<name>.out, on $MACHINE_YML if set.
on_model() {
  local name=$1; shift 2
  sim_command "$SIM" "$MODEL" "${MACHINE_YML:-$MACHINE/machine.yml}" --kernel-addr=$KERNEL_RANGE || return
  timeout 900 "${SIM_COMMAND[@]}" "$OUT/$1" "${@:2}" < /dev/null > "$OUT/$name.out" 2> "$OUT/$name.err"
}

echo "-- the matrix unit, checked against a formula"
on_model mxu -- mxu; rc=$?
if [ "$rc" = 0 ]; then printf 'PASS'; else printf 'FAIL'; failed=1; fi
echo "  operands as two registers, words of bfloat16, weights staged a half of the depth at a time and latched, each operand's upper half held apart in the v6e's orders, popped a half at a time: $(tail -n1 "$OUT/mxu.out") (exit $rc)"

# refused <which> <text>: the run ends there, with this on standard error.
refused() {
  local rc
  on_model "mxu-$1" -- mxu "$1"; rc=$?
  if [ "$rc" = 1 ] && grep -Fq -- "$2" "$OUT/mxu-$1.err" && ! grep -Fq "it ran" "$OUT/mxu-$1.out"; then printf 'PASS'; else printf 'FAIL'; failed=1; fi
  echo "  refused: $2 (exit $rc)"
}
echo "-- what the matrix unit does not carry out"
refused pop "tpu: vpop: 1 rows asked of the upper half, 0 computed"
refused matmul "tpu: vmatmul: no vmatprep of its upper half came before it"
refused push "tpu: vmatpush: no vmatprep of its upper half came before it"
refused rows "tpu: vmatpush: 2 rows, and the vmatprep before it held 4"
refused weights "tpu: vmatmul: no weight was pushed before it"
refused latch "tpu: vmatmul: no weights were latched before it, and it does not latch"
refused depth "tpu: vmatpush: field 3 names no half of the depth: [4:3] is 1 or 2"
refused push3 "tpu: vmatpush: [4:3] 3 is the v6e's vmatpush3, which is not modelled"
refused lower-upper "tpu: vpop: 2 rows asked of the upper half, 0 computed"
refused prep-weights "cp: vmatprep waits, and nothing in its unit moves any more"
refused prep-inputs "cp: vmatprep waits, and nothing in its unit moves any more"
refused words "tpu: vmatpush: its elements are words of 32 bits, not of 16"
refused pop-array "tpu: vpop: array 1, and the machine has 1 (tpu_mxu_units)"
refused pop-add "tpu: vpop: [3] adds array 1's rows, and the machine has 1 (tpu_mxu_units)"

on_model mxu-int8 -- mxu int8; rc=$?
if [ "$rc" = 0 ]; then printf 'PASS'; else printf 'FAIL'; failed=1; fi
echo "  words of four int8 rows (format 1), a tile pushed four rows at a time and latched, a tile LANES deep, a tile pushed under vmatmuls that compute with the one before, popped as int32 (format 1), bit for bit: $(tail -n1 "$OUT/mxu-int8.out") (exit $rc)"
on_model mxu-xpose -- mxu xpose; rc=$?
if [ "$rc" = 0 ]; then printf 'PASS'; else printf 'FAIL'; failed=1; fi
echo "  weights pushed transposed ([2] of a vmatpush, the v6e's vmatpush.xpose), a lane a depth and a register's rows columns, each half of the columns a slab at a time, against the formula and the same tile pushed as rows: $(tail -n1 "$OUT/mxu-xpose.out") (exit $rc)"
refused pop-singles "tpu: vpop: format 0 writes singles, and its row 0 is of int8 inputs"
refused pop-int32 "tpu: vpop: format 1 writes int32, and its row 0 is of float inputs"
refused pop-format "tpu: vpop: a result is a single or an int32 (format 0 or 1), and format 2 of 32 bits was asked"
refused int8-weights "tpu: vmatmul: inputs of int8, and the weights it computes with are not int8"
refused held-kind "tpu: vmatmul: words of E4M3, and the vmatprep before it held int8"

on_model mxu-lower -- mxu lower; rc=$?
if [ "$rc" = 0 ]; then printf 'PASS'; else printf 'FAIL'; failed=1; fi
echo "  products of weights with lower columns only, whose outputs go to the lower half's queue alone, three of eight rows, only the lower halves popped: $(tail -n1 "$OUT/mxu-lower.out") (exit $rc)"

on_model mxu-masked -- mxu masked; rc=$?
if [ "$rc" = 0 ]; then printf 'PASS'; else printf 'FAIL'; failed=1; fi
echo "  a masked vmatprep (sf.vc.xv, rs1 the rows live) of the upper columns with the bound at 0, inside the register, at its rows and past them: the rows at and past it are zero, as the formula says: $(tail -n1 "$OUT/mxu-masked.out") (exit $rc)"

on_model mxu-e4m3 -- mxu e4m3; rc=$?
if [ "$rc" = 0 ]; then printf 'PASS'; else printf 'FAIL'; failed=1; fi
echo "  words of four E4M3 rows (format 2), a tile pushed four rows at a time and latched: $(tail -n1 "$OUT/mxu-e4m3.out") (exit $rc)"

on_model mxu-e5m2 -- mxu e5m2; rc=$?
if [ "$rc" = 0 ]; then printf 'PASS'; else printf 'FAIL'; failed=1; fi
echo "  words of four E5M2 rows (format 2, rd[4]), a tile pushed four rows at a time and latched: $(tail -n1 "$OUT/mxu-e5m2.out") (exit $rc)"
refused e5m2-format "tpu: vmatprep: rd[4] names E5M2, and format 3 is no 8-bit float"
refused singles-prep "tpu: vmatprep: format 0 (singles) is not an operand format; the matrix unit takes int8, 8-bit floats and bfloat16"
refused singles-push "tpu: vmatpush: format 0 (singles) is not an operand format; the matrix unit takes int8, 8-bit floats and bfloat16"
refused singles-matmul "tpu: vmatmul: format 0 (singles) is not an operand format; the matrix unit takes int8, 8-bit floats and bfloat16"

# A machine whose tpu_mxu_macs_per_pe has no fp8 has no 8-bit float operand: its words are refused.
machine_with "$MACHINE/machine.yml" 'tpu_mxu_macs_per_pe: {bf16: 1, int8: 2}' > "$OUT/machine-no-fp8.yml"
MACHINE_YML="$OUT/machine-no-fp8.yml" refused e4m3 "tpu_mxu_macs_per_pe has no fp8, so the machine has no operand format 2"

echo "-- the matrix unit with tpu_mxu_units: 2"
machine_with "$MACHINE/machine.yml" 'tpu_mxu_units: 2' > "$OUT/machine-mxu2.yml"
MACHINE_YML="$OUT/machine-mxu2.yml" on_model mxu-arrays -- mxu arrays; rc=$?
if [ "$rc" = 0 ]; then printf 'PASS'; else printf 'FAIL'; failed=1; fi
echo "  two arrays, each its own tile and its own held halves, named in sf.vc.iv's rd and sf.vc.v.i's rs2, popped the other way round: $(tail -n1 "$OUT/mxu-arrays.out") (exit $rc)"
for kind in arrays-add arrays-add-int8; do
  MACHINE_YML="$OUT/machine-mxu2.yml" on_model "mxu-$kind" -- mxu "$kind"; rc=$?
  if [ "$rc" = 0 ]; then printf 'PASS'; else printf 'FAIL'; failed=1; fi
  echo "  each array its own tile and input, one vpop of [3] from array 0 their sum (vpop.add of mxu0 and mxu1): $(tail -n1 "$OUT/mxu-$kind.out") (exit $rc)"
done
MACHINE_YML="$OUT/machine-mxu2.yml" refused array "tpu: vmatmul: array 2, and the machine has 2 (tpu_mxu_units)"

echo "-- the cross-lane units, tpu_xlu_units: 2"
on_model xlu_units -- xlu_units; rc=$?
if [ "$rc" = 0 ] && grep -Fxq "xlu_units: all pass" "$OUT/xlu_units.out"; then printf 'PASS'; else printf 'FAIL'; failed=1; fi
echo "  a fold closed at its push on xlu0 and on xlu1 (xlu_push_reduce's field [3] and [4]), popped from each unit (rs2), xlu1 first: $(tail -n1 "$OUT/xlu_units.out") (exit $rc)"

# A machine whose tpu_xlu_units is not the model's two is refused at configure.
for n in 1 3; do
  machine_with "$MACHINE/machine.yml" "tpu_xlu_units: $n" > "$OUT/machine-xlu$n.yml"
  MACHINE_YML="$OUT/machine-xlu$n.yml" on_model "xlu-units-$n" -- xlu_units; rc=$?
  if [ "$rc" != 0 ] && grep -Fq "tpu_xlu_units: '$n' is not 2: the model holds two XLUs" "$OUT/xlu-units-$n.err"; then printf 'PASS'; else printf 'FAIL'; failed=1; fi
  echo "  refused: tpu_xlu_units: $n is not 2, the model's XLUs (exit $rc)"
done

exit $failed
