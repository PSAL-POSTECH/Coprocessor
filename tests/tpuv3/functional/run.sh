#!/usr/bin/env bash
# The functional face of the tpuv3 example, on Spike or QEMU: its matrix unit against a formula on 4 and 8 lanes, libtpuv6e.so
# with one register an operand, what it refuses. Uses tests/tpu/functional's machine and common.h, tests/tpuv6e/functional's kernels.
# Usage: [SIM=spike|qemu] [QEMU=<qemu-riscv64>] tests/tpuv3/functional/run.sh <build-dir> <spike> <pk>
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
[ $# -ge 3 ] || { sed -n '2,4p' "${BASH_SOURCE[0]}" >&2; exit 2; }
source "$HERE/../../../scripts/sim.sh" "$1" "$2" "$3"
SIM=${SIM:-spike}
OUT="$BUILD/tpuv3-functional-$SIM"
MACHINE="$HERE/../../tpu/functional"
KERNELS="$HERE/../../tpuv6e/functional/kernels.S"
for needed in "$BUILD/libtpuv3.so" "$BUILD/libtpuv6e.so" "$MACHINE/machine.yml" "$MACHINE/common.h" "$KERNELS"; do
  [ -e "$needed" ] || { echo "$needed: not found" >&2; exit 2; }
done
failed=0
rm -rf "$OUT" && mkdir -p "$OUT" || exit 2

# Where kernels.S is linked, and the range Spike runs in every lane.
KERNEL_BASE=0x2000000
KERNEL_RANGE=2000000:2100000

clang --target=riscv64 -march=rv64gcv_xsfvcp -c "$KERNELS" -o "$OUT/kernels.o" || { echo "FAIL  kernels.S does not build"; exit 2; }
for width in 4 8; do
  riscv64-unknown-elf-gcc -O1 -Wall -Werror -static -march=rv64gc -mabi=lp64d -Wl,--section-start=pytorchsim_compute_kernel=$KERNEL_BASE \
    -I "$MACHINE" -DWIDTH=$width "$HERE/mxu.c" "$OUT/kernels.o" -o "$OUT/mxu-$width" || { echo "FAIL  mxu.c does not build"; exit 2; }
done
# The machine of tests/tpu/functional, whose matrix unit is the v6e's, with the v3's: an operand one register, a row a
# cycle, one MXU slot, its line 2 x 4 - 1 cycles. With 8 lanes: mxu-8 is built for it.
V3=('tpu_mxu_registers: 1' 'tpu_mxu_issue_slots: 1' 'tpu_mxu_word_a_cycle: 0' 'tpu_mxu_int8_macs_per_pe: 1')
machine_with "$MACHINE/machine.yml" "${V3[@]}" 'tpu_mxu_delay_cycles: 7' > "$OUT/machine.yml"
machine_with "$OUT/machine.yml" 'vpu_num_lanes: 8' 'tpu_mxu_delay_cycles: 15' 'tpu_xlu_bytes_per_cycle: 32' > "$OUT/machine-8.yml"

# on_model <name> <model> <machine.yml> -- <program> [arguments]: standard output to $OUT/<name>.out.
on_model() {
  local name=$1 model=$2 machine=$3; shift 4
  sim_command "$SIM" "$BUILD/lib$model.so" "$machine" --kernel-addr=$KERNEL_RANGE || return
  timeout 900 "${SIM_COMMAND[@]}" "$OUT/$1" "${@:2}" < /dev/null > "$OUT/$name.out" 2> "$OUT/$name.err"
}
# formula <name> <model> <machine.yml> <program> <what>: the run as the formula says, exit 0.
formula() {
  local rc
  on_model "$1" "$2" "$3" -- "$4"; rc=$?
  if [ "$rc" = 0 ]; then printf 'PASS'; else printf 'FAIL'; failed=1; fi
  echo "  $5: $(tail -n1 "$OUT/$1.out") (exit $rc)"
}
# refused <name> <model> <machine.yml> <which> <text>: the run of mxu-4 ends there, with this on standard error.
refused() {
  local rc
  on_model "$1" "$2" "$3" -- mxu-4 ${4:+"$4"}; rc=$?
  if [ "$rc" = 1 ] && grep -Fq -- "$5" "$OUT/$1.err" && ! grep -Fq "it ran" "$OUT/$1.out"; then printf 'PASS'; else printf 'FAIL'; failed=1; fi
  echo "  refused, $2: $5 (exit $rc)"
}

echo "-- the matrix unit, checked against a formula"
formula mxu-4 tpuv3 "$OUT/machine.yml" mxu-4 \
  "4 lanes, an array of 4 x 4: an operand one register, words of int8 (popped as int32) and bfloat16, weights staged and latched"
formula mxu-8 tpuv3 "$OUT/machine-8.yml" mxu-8 "8 lanes, an array of 8 x 8"

echo "-- libtpuv6e.so with tpu_mxu_registers: 1, an array of lanes x lanes: the same program, the same results"
# libtpuv6e.so's machine (the v6e's matrix unit) with an operand of one register, its line 2 x lanes - 1 cycles.
machine_with "$MACHINE/machine.yml" 'tpu_mxu_registers: 1' 'tpu_mxu_delay_cycles: 7' > "$OUT/machine-registers-1.yml"
machine_with "$OUT/machine-registers-1.yml" 'vpu_num_lanes: 8' 'tpu_mxu_delay_cycles: 15' 'tpu_xlu_bytes_per_cycle: 32' \
  > "$OUT/machine-8-registers-1.yml"
formula tpuv6e-registers-1-4 tpuv6e "$OUT/machine-registers-1.yml" mxu-4 "4 lanes, an array of 4 x 4"
formula tpuv6e-registers-1-8 tpuv6e "$OUT/machine-8-registers-1.yml" mxu-8 "8 lanes, an array of 8 x 8"

echo "-- what the matrix unit does not carry out"
refused prep tpuv3 "$OUT/machine.yml" prep "tpu: vmatprep: an operand of an array of lanes x lanes is one register, with no upper half"
refused push2 tpuv3 "$OUT/machine.yml" push2 "tpu: vmatpush: [4:3] 2 names a second half of the depth, which an array of lanes x lanes has not"
refused pop-upper tpuv3 "$OUT/machine.yml" pop-upper "tpu: vpop: [2] names the upper half of the columns, which an array of lanes x lanes has not"
for what in prep:vmatprep push:vmatpush matmul:vmatmul; do
  refused "singles-${what%%:*}" tpuv3 "$OUT/machine.yml" "singles-${what%%:*}" \
    "tpu: ${what##*:}: format 0 (singles) is not an operand format; the matrix unit takes int8, 8-bit floats and bfloat16"
done
refused tpuv6e-registers-1-prep tpuv6e "$OUT/machine-registers-1.yml" prep \
  "tpu: vmatprep: an operand of an array of lanes x lanes is one register, with no upper half"

exit $failed
