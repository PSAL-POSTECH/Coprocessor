#!/usr/bin/env bash
# The tpuv6e example: its timing on gem5, then what it computes on Spike and on QEMU (functional/run.sh). Usage: tests/tpuv6e/run.sh [build-dir [spike [pk [gem5.opt [qemu-riscv64]]]]]
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/../../scripts/sim.sh"
failed=0
declare -A rc
MODEL="$BUILD/libtpuv6e.so"
MACHINE="$REPO/examples/tpuv6e/gem5/machine.py"

report() {
  if [ "$1" = "$2" ]; then echo "PASS  $3 ($1)"; else echo "FAIL  $3 ($1, expected $2)"; failed=1; fi
}

# on_gem5 <run> <program> <machine.yml>
on_gem5() {
  gem5_run "$BUILD/m5out-tpuv6e-$1" "$MODEL" "$3" "$BUILD/tpuv6e-$2" --max-ticks 100000000 > "$BUILD/tpuv6e-$1.gem5.log" 2>&1
  rc[$1]=$?
}

said() {
  local line count=0
  for line in "${@:2}"; do
    [ "$(grep -Fxc "[cp] $line" "$BUILD/tpuv6e-$1.gem5.log")" = 1 ] && count=$((count + 1))
  done
  echo $count
}

lines() { grep -c "^\[cp\] $2 " "$BUILD/tpuv6e-$1.gem5.log"; }

# commits <run> [insn]: every commit as insn:cycles-after-its-issue, in commit order; of one instruction if named
commits() {
  sed -n "s/^\[cp\] commit \(${2:-[a-z_]*}\): \([0-9]*\) cycles after its issue\$/\1:\2/p" "$BUILD/tpuv6e-$1.gem5.log" |
    tr '\n' ' ' | sed 's/ $//'
}

# unit_stat <run> <group> <counter>: the value of cp.<group>.<counter> in the run's one dump
unit_stat() { awk -v want=".cp.$2.$3" 'substr($1, length($1) - length(want) + 1) == want { print $2; exit }' "$BUILD/m5out-tpuv6e-$1/stats.txt"; }

for program in mxu mxu_lower mxu_int8 mxu_fp8 mxu_rate mxu_arrays mxu_slots sfu scratchpad valu wma slots convert xlu_units ../tpu/loads; do
  rv_program "$HERE/$program.S" "$BUILD/tpuv6e-${program##*/}" || { echo "FAIL  $program.S does not build"; exit 2; }
done

echo "-- the counters, with no simulator"
"$BUILD/tpuv6e_ports" "$MODEL" > "$BUILD/tpuv6e-ports.log" 2>&1
rc[ports]=$?
report "exit ${rc[ports]}, $(grep -c '^PASS' "$BUILD/tpuv6e-ports.log") passed" "exit 0, 1 passed" \
  "tpuv6e_ports: the model's counters under the names it gives them, in its order (tpuv6e-ports.log)"

echo "-- matrix unit, 4 lanes: an array of 8 x 8, 15 slots, a word a cycle, queues of 8"
on_gem5 mxu mxu "$HERE/mxu.yml"

pairs=$(said mxu "issue vmatprep: the first, input queue 0, output queues 0 and 0" \
  "issue vmatpush: 0 cycles after the last issue, 1 in flight, input queue 0, output queues 0 and 0" \
  "issue vmatprep: 1 cycles after the last issue, 1 in flight, input queue 0, output queues 0 and 0" \
  "issue vmatmul: 0 cycles after the last issue, 2 in flight, input queue 0, output queues 0 and 0")
report "exit ${rc[mxu]}, lines $pairs, commits $(commits mxu vmatprep) $(commits mxu vmatpush) $(commits mxu vmatmul)" \
  "exit 0, lines 4, commits vmatprep:1 vmatprep:1 vmatpush:2 vmatmul:2" \
  "a vmatprep and the half that follows it enter insns() in one cycle and are carried out a cycle apart, one slot each operand's: the weights' vmatpush goes with the inputs' vmatprep, the vmatmul a cycle later, and neither weights nor a vmatprep enter the array (input queue 0 at every issue)"
pops=$(said mxu "issue vpop: 1 cycles after the last issue, 1 in flight, input queue 0, output queues 0 and 0" \
  "issue vpop: 0 cycles after the last issue, 2 in flight, input queue 0, output queues 0 and 0" \
  "issue vpop: 1 cycles after the last issue, 2 in flight, input queue 8, output queues 0 and 0" \
  "issue vpop: 0 cycles after the last issue, 3 in flight, input queue 8, output queues 0 and 0")
report "lines $pops of $(lines mxu issue), commits $(commits mxu vpop)" "lines 4 of 8, commits vpop:19 vpop:20 vpop:20 vpop:21" \
  "the four vpops enter insns() two a cycle, before any row is out, and wait at the head: eight rows of bfloat16 enter the line two a cycle, so the lower half's first pop commits 1 + 1 + 15 + 1 cycles after the vmatmul is carried out (into the queue, the second word into the line, the line, into the output queue), the upper half's a cycle later (one vpop a cycle per array), the second pair's two later"
report "TPUV6E_MXU rows $(unit_stat mxu TPUV6E_MXU rows), rows_in_flight $(unit_stat mxu TPUV6E_MXU rows_in_flight), active_cycles $(unit_stat mxu TPUV6E_MXU active_cycles)" \
  "TPUV6E_MXU rows 8, rows_in_flight 120, active_cycles 18" \
  "gem5 reports the matrix unit's counters: the eight rows in at the matrix unit two a cycle, a word of two 15 cycles in the line, the line busy 4 + 15 - 1 cycles"

machine_with "$HERE/mxu.yml" 'tpu_mxu_queue_entries: 16' > "$BUILD/tpuv6e-mxu-16.yml"
# 128 lanes: the v6e machine, examples/tpuv6e/machine.yml.
machine_with "$REPO/examples/tpuv6e/machine.yml" > "$BUILD/tpuv6e-128.yml"
on_gem5 mxu_lower mxu_lower "$HERE/mxu.yml"
report "exit ${rc[mxu_lower]}, pops $(lines mxu_lower "commit vpop:")" "exit 0, pops 6" \
  "three products of eight rows whose weights hold lower columns only, so their outputs go to the lower half's queue alone, queues of 8: only the lower halves are popped, and every product leaves the line"

echo "-- matrix unit, 4 lanes, queues of 16: words of four int8 rows, tpu_mxu_macs_per_pe int8 2 (the v6e's) and 1"
on_gem5 mxu_int8 mxu_int8 "$BUILD/tpuv6e-mxu-16.yml"
report "exit ${rc[mxu_int8]}, TPUV6E_MXU rows $(unit_stat mxu_int8 TPUV6E_MXU rows), rows_in_flight $(unit_stat mxu_int8 TPUV6E_MXU rows_in_flight), active_cycles $(unit_stat mxu_int8 TPUV6E_MXU active_cycles)" \
  "exit 0, TPUV6E_MXU rows 8, rows_in_flight 240, active_cycles 18" \
  "mxu.S's four words as int8: sixteen rows enter four a cycle, so the line is busy 4 + 15 - 1 cycles as for mxu.S's eight bfloat16 rows; rows counts an entry as at most tpu_mxu_registers (2), the 16-bit rate the counter's capacity is, so rows over capacity is the same 4 cycles"
machine_with "$BUILD/tpuv6e-mxu-16.yml" 'tpu_mxu_macs_per_pe: {bf16: 1, int8: 1, fp8: 1}' > "$BUILD/tpuv6e-int8-1.yml"
on_gem5 mxu_int8-1 mxu_int8 "$BUILD/tpuv6e-int8-1.yml"
report "exit ${rc[mxu_int8-1]}, TPUV6E_MXU rows $(unit_stat mxu_int8-1 TPUV6E_MXU rows), rows_in_flight $(unit_stat mxu_int8-1 TPUV6E_MXU rows_in_flight), active_cycles $(unit_stat mxu_int8-1 TPUV6E_MXU active_cycles)" \
  "exit 0, TPUV6E_MXU rows 16, rows_in_flight 240, active_cycles 22" \
  "tpu_mxu_macs_per_pe int8 1: the sixteen int8 rows enter two a cycle, a 16-bit format's rate, so the line is busy 8 + 15 - 1 cycles"
machine_with "$BUILD/tpuv6e-128.yml" 'tpu_mxu_macs_per_pe: {bf16: 1, int8: 3, fp8: 1}' > "$BUILD/tpuv6e-int8-3.yml"
on_gem5 int8-3 mxu_int8 "$BUILD/tpuv6e-int8-3.yml"
why=$(grep -Fc "tpuv6e: machine description: tpu_mxu_macs_per_pe.int8: '3' is not a number of multiply-accumulates a cycle" \
  "$BUILD/tpuv6e-int8-3.gem5.log")
report "exit ${rc[int8-3]}, reason given $why" "exit 1, reason given 1" "gem5 stops on tpu_mxu_macs_per_pe int8 3 (two registers: 6 rows a cycle)"

echo "-- matrix unit, 4 lanes, queues of 16: words of four 8-bit floats, tpu_mxu_macs_per_pe fp8 1 (the v6e's) and 2"
on_gem5 mxu_fp8 mxu_fp8 "$BUILD/tpuv6e-mxu-16.yml"
report "exit ${rc[mxu_fp8]}, TPUV6E_MXU rows $(unit_stat mxu_fp8 TPUV6E_MXU rows), rows_in_flight $(unit_stat mxu_fp8 TPUV6E_MXU rows_in_flight), active_cycles $(unit_stat mxu_fp8 TPUV6E_MXU active_cycles)" \
  "exit 0, TPUV6E_MXU rows 16, rows_in_flight 240, active_cycles 22" \
  "mxu_int8.S's words as E4M3: the sixteen rows enter two a cycle, bfloat16's rate, so the line is busy 8 + 15 - 1 cycles"
machine_with "$BUILD/tpuv6e-mxu-16.yml" 'tpu_mxu_macs_per_pe: {bf16: 1, int8: 2, fp8: 2}' > "$BUILD/tpuv6e-fp8-2.yml"
on_gem5 mxu_fp8-2 mxu_fp8 "$BUILD/tpuv6e-fp8-2.yml"
report "exit ${rc[mxu_fp8-2]}, TPUV6E_MXU rows $(unit_stat mxu_fp8-2 TPUV6E_MXU rows), rows_in_flight $(unit_stat mxu_fp8-2 TPUV6E_MXU rows_in_flight), active_cycles $(unit_stat mxu_fp8-2 TPUV6E_MXU active_cycles)" \
  "exit 0, TPUV6E_MXU rows 8, rows_in_flight 240, active_cycles 18" \
  "tpu_mxu_macs_per_pe fp8 2: the sixteen rows enter four a cycle, so the line is busy 4 + 15 - 1 cycles"
machine_with "$BUILD/tpuv6e-mxu-16.yml" 'tpu_mxu_macs_per_pe: {bf16: 1, int8: 2}' > "$BUILD/tpuv6e-no-fp8.yml"
on_gem5 mxu_fp8-none mxu_fp8 "$BUILD/tpuv6e-no-fp8.yml"
why=$(grep -Fc "tpu_mxu_macs_per_pe has no fp8, so the machine has no operand format 2" "$BUILD/tpuv6e-mxu_fp8-none.gem5.log")
report "exit ${rc[mxu_fp8-none]}, reason given $why" "exit 1, reason given 1" "a machine whose tpu_mxu_macs_per_pe has no fp8 refuses an 8-bit float operand"

echo "-- matrix unit: a masked vmatprep (sf.vc.xv, rs1 the rows live) as an ordinary one's slots and cycles"
# masked_trace <name> <format field> <pop field> <masked sf.vc.xv p, or "" for the ordinary vmatprep> <bound>
masked_trace() {
  local prep="sf.vc.iv  0x2, 0x0, v1, $2"
  [ -n "$4" ] && prep="sf.vc.xv  $4, 0x0, v1, a5"
  sed -e "s/@PREP@/$prep/" -e "s/@BOUND@/$5/" -e "s/@F@/$2/" -e "s/@PUSH@/$(($2 + 8))/" -e "s/@INPUTS@/$(($2 + 4))/" \
    -e "s/@LOW@/$3/" -e "s/@HIGH@/$(($3 + 4))/" "$HERE/mxu_masked.S" > "$BUILD/tpuv6e-$1.S"
  rv_program "$BUILD/tpuv6e-$1.S" "$BUILD/tpuv6e-$1" || { echo "FAIL  $1.S does not build"; exit 2; }
  on_gem5 "$1" "$1" "$BUILD/tpuv6e-mxu-16.yml"
}
for format in "bfloat16 3 0 0x2" "int8 1 1 0x3" "float8 2 0 0x1"; do
  read -r name field pop xv <<< "$format"
  masked_trace "plain_$name" "$field" "$pop" "" 0
  for bound in 0 1 100; do
    masked_trace "masked_${name}_$bound" "$field" "$pop" "$xv" "$bound"
    same=$(cmp -s <(grep '^\[cp\]' "$BUILD/tpuv6e-plain_$name.gem5.log") \
      <(grep '^\[cp\]' "$BUILD/tpuv6e-masked_${name}_$bound.gem5.log" | sed 's/vmatprep_msk_[a-z0-9]*/vmatprep/g') && echo same || echo different)
    report "exit ${rc[plain_$name]} and ${rc[masked_${name}_$bound]}, traces $same" "exit 0 and 0, traces same" \
      "$name: the masked vmatprep with its bound $bound (a5) issues and commits as the ordinary one"
  done
done

on_gem5 mxu_rate mxu_rate "$BUILD/tpuv6e-mxu-16.yml"
queues=$(grep -o "input queue [0-9]*" "$BUILD/tpuv6e-mxu_rate.gem5.log" | cut -d' ' -f3 | tr '\n' ' ')
report "exit ${rc[mxu_rate]}, input queue at each issue ${queues% }" "exit 0, input queue at each issue 0 0 0 0 0 0 8 8 6 6 12 10 10 8 6 4" \
  "with queues of 16, a word a cycle enters; an issue's input queue is the rows held as it enters insns(): 0 until the first vmatmul is carried out, 8 then 6 as its words of two rows leave one a cycle, 12 once the second vmatmul's eight rows join the four left, and 10 10 8 6 4 as the six vpops enter while the line takes a word a cycle"
pops=$(sed -n 's/^\[cp\] issue vpop: \([0-9]*\) cycles after .*output queues \([0-9]*\) and \([0-9]*\)$/\1:\2\/\3/p' \
  "$BUILD/tpuv6e-mxu_rate.gem5.log" | tr '\n' ' ')
report "cycles after the last issue:output queues ${pops% }, commits $(commits mxu_rate vpop)" \
  "cycles after the last issue:output queues 1:0/0 1:0/0 0:0/0 1:0/0 1:0/0 1:0/0, commits vpop:16 vpop:16 vpop:17 vpop:17 vpop:17 vpop:17" \
  "the six vpops enter insns() before any row is out (output queues 0 and 0) and wait at the head: the first four rows are two words, out 2 + 15 + 1 cycles after the first vmatmul's rows entered the queue, the next four two cycles behind them in the line, so the pops commit 16 to 17 cycles after their issues, each half's a cycle apart"

echo "-- matrix unit, 4 lanes, tpu_mxu_units: 2: two arrays, each its own queues of 8 and line"
machine_with "$HERE/mxu.yml" 'tpu_mxu_units: 2' > "$BUILD/tpuv6e-mxu-arrays.yml"
on_gem5 mxu_arrays mxu_arrays "$BUILD/tpuv6e-mxu-arrays.yml"
arrays=$(said mxu_arrays "issue vmatmul: 1 cycles after the last issue, 1 in flight, array 0, input queue 0, output queues 0 and 0" \
  "issue vmatmul: 0 cycles after the last issue, 2 in flight, array 1, input queue 0, output queues 0 and 0" \
  "issue vpop: 1 cycles after the last issue, 1 in flight, array 0, input queue 8, output queues 0 and 0" \
  "issue vpop: 0 cycles after the last issue, 2 in flight, array 1, input queue 0, output queues 0 and 0" \
  "issue vpop: 1 cycles after the last issue, 2 in flight, array 0, input queue 6, output queues 0 and 0" \
  "issue vpop: 0 cycles after the last issue, 3 in flight, array 1, input queue 8, output queues 0 and 0")
report "exit ${rc[mxu_arrays]}, lines $arrays of $(lines mxu_arrays issue), commits $(commits mxu_arrays vmatmul) $(commits mxu_arrays vpop); TPUV6E_MXU rows $(unit_stat mxu_arrays TPUV6E_MXU rows), rows_in_flight $(unit_stat mxu_arrays TPUV6E_MXU rows_in_flight)" \
  "exit 0, lines 6 of 12, commits vmatmul:1 vmatmul:2 vpop:18 vpop:19 vpop:18 vpop:19; TPUV6E_MXU rows 16, rows_in_flight 240" \
  "with tpu_mxu_units: 2, each array has its own queues, line and slots: the two vmatmuls enter insns() in one cycle and are carried out a cycle apart (array 1's behind its own inputs' vmatprep, so array 0's rows are in its queue a cycle before array 1's), each array's rows are out 1 + 1 + 15 + 1 cycles after its vmatmul, so array 0's pops commit 18 and array 1's 19 cycles after their issues, and the input port takes 2 x 2 rows a cycle"

timeout 300 "$GEM5" -d "$BUILD/m5out-tpuv6e-mxu_arrays-script" "$MACHINE" \
  -c "$BUILD/tpuv6e-mxu_arrays" --model "$MODEL" --machine-config "$BUILD/tpuv6e-mxu-arrays.yml" \
  > "$BUILD/tpuv6e-mxu_arrays-script.gem5.log" 2>&1
rc[mxu_arrays-script]=$?
slots=$(said mxu_arrays-script "issue vmatprep: 0 cycles after the last issue, 2 in flight, array 1, input queue 0, output queues 0 and 0" \
  "issue vmatpush: 0 cycles after the last issue, 3 in flight, array 1, input queue 0, output queues 0 and 0" \
  "issue vmatmul: 0 cycles after the last issue, 5 in flight, array 0, input queue 0, output queues 0 and 0" \
  "issue vmatmul: 0 cycles after the last issue, 6 in flight, array 1, input queue 0, output queues 0 and 0")
report "exit ${rc[mxu_arrays-script]}, lines $slots of $(lines mxu_arrays-script issue), commits $(commits mxu_arrays-script)" \
  "exit 0, lines 4 of 12, commits vmatprep:1 vmatpush:2 vmatprep:2 vmatpush:3 vmatprep:2 vmatprep:3 vmatmul:3 vmatmul:4 vpop:20 vpop:20 vpop:20 vpop:20" \
  "the v6e machine, whose CPU issues 12 a cycle: insns() takes both arrays' vmatprep and vmatpush in one cycle and both vmatmuls in the next, but the two MXU slots carry out two a cycle over both arrays, each operand's slot one a cycle, so array 1's vmatprep of inputs still waits behind array 0's and array 1's vmatpush: the commits step from 1 to 4 cycles after their issues, and every pop lands 20 after its own"

echo "-- matrix unit, 4 lanes: a vpop and a vmatmul of one array in one cycle, on gem5_se.py and on the v6e machine"
on_gem5 mxu_slots mxu_slots "$HERE/mxu.yml"
timeout 300 "$GEM5" -d "$BUILD/m5out-tpuv6e-mxu_slots-script" "$MACHINE" \
  -c "$BUILD/tpuv6e-mxu_slots" --model "$MODEL" --machine-config "$HERE/mxu.yml" > "$BUILD/tpuv6e-mxu_slots-script.gem5.log" 2>&1
rc[mxu_slots-script]=$?
report "exit ${rc[mxu_slots]}, commits $(commits mxu_slots)" \
  "exit 0, commits vmatprep:1 vmatpush:2 vmatprep:1 vmatmul:2 vmatprep:2 vpop:19 vmatmul:18 vpop:19 vpop:19 vpop:20 vpop:34 vpop:18 vpop:19 vpop:19" \
  "mxu_slots: the first input's lower pop enters insns() a cycle before the second input's vmatmul and commits a cycle more after its issue, so the two are carried out in one cycle, a vpop slot and an inputs' slot; the second input's rows are out 34 cycles after its first pop's issue, its words behind the first input's in the line"
report "exit ${rc[mxu_slots-script]}, commits $(commits mxu_slots-script)" \
  "exit 0, commits vmatprep:1 vmatpush:2 vmatprep:2 vmatmul:2 vmatprep:3 vpop:20 vmatmul:19 vpop:19 vpop:20 vpop:20 vpop:34 vpop:18 vpop:19 vpop:19" \
  "mxu_slots-script: on the v6e machine, whose CPU issues 12 a cycle, insns() takes three a cycle, so the inputs' vmatpreps, the first vmatmul and the first pop enter a cycle earlier and wait a cycle longer at the head; every instruction is carried out in the cycle it is on gem5_se.py, the pop and the vmatmul still in one"

machine_with "$HERE/mxu.yml" 'tpu_mxu_push_cycles: {bf16: 4, int8: 4, fp8: 4}' 'tpu_mxu_pop_cycles: {f32: 2, int32: 1}' \
  > "$BUILD/tpuv6e-mxu-spaced.yml"
on_gem5 mxu_slots-spaced mxu_slots "$BUILD/tpuv6e-mxu-spaced.yml"
report "exit ${rc[mxu_slots-spaced]}, commits $(commits mxu_slots-spaced)" \
  "exit 0, commits vmatprep:1 vmatpush:2 vmatprep:1 vmatmul:4 vmatprep:4 vpop:21 vmatmul:20 vpop:22 vpop:23 vpop:23 vpop:34 vpop:19 vpop:21 vpop:21" \
  "mxu_slots with the v6e's spacing of pushes and pops: the vmatmul that latches is carried out 3 cycles after the vmatpush (a bfloat16 push takes 4), and each half's pop 2 cycles after the one before it, no longer 1; the first pop and the second input's vmatmul still go in one cycle"

echo "-- special-function unit, 4 lanes: an EUP push of eight registers, then their pop"
machine_with "$HERE/mxu.yml" 'tpu_mxu_queue_entries: 256' > "$BUILD/tpuv6e-sfu.yml"
machine_with "$BUILD/tpuv6e-sfu.yml" 'tpu_sfu_latency_cycles: 4' > "$BUILD/tpuv6e-sfu-4.yml"
on_gem5 sfu sfu "$BUILD/tpuv6e-sfu.yml"
on_gem5 sfu-4 sfu "$BUILD/tpuv6e-sfu-4.yml"
eup=$(said sfu "issue sfu_push: the first, input queue 0, output queue 0" \
  "commit sfu_push: 1 cycles after its issue" \
  "issue sfu_pop: 1 cycles after the last issue, 0 in flight, input queue 8, output queue 0" \
  "commit sfu_pop: 19 cycles after its issue")
eup4=$(said sfu-4 "issue sfu_pop: 1 cycles after the last issue, 0 in flight, input queue 8, output queue 0" \
  "commit sfu_pop: 13 cycles after its issue")
report "exit ${rc[sfu]} ${rc[sfu-4]}, lines $eup of 4, $eup4 of 2" "exit 0 0, lines 4 of 4, 2 of 2" \
  "the push queues its eight registers in one cycle (it commits a cycle after its issue; the pop enters insns() the next cycle, input queue 8) and they enter the EUP one a cycle, each leaving tpu_sfu_latency_cycles later, so the pop commits 8 + 10 + 1 cycles after its issue, and 8 + 4 + 1 with a latency of 4"

echo "-- cross-lane units, 128 lanes: folds of eight closed at their push, on xlu0 and xlu1, then both on xlu0"
machine_with "$BUILD/tpuv6e-128.yml" 'cp_trace: 1' > "$BUILD/tpuv6e-xlu.yml"
on_gem5 xlu_units xlu_units "$BUILD/tpuv6e-xlu.yml"
units=$(said xlu_units "issue xlu1_push_reduce: 0 cycles after the last issue, 1 in flight, input queue 0, output queue 0" \
  "issue xlu1_pop: 0 cycles after the last issue, 1 in flight, input queue 8, output queue 0")
report "exit ${rc[xlu_units]}, lines $units, commits $(commits xlu_units '[a-z0-9_]*')" \
  "exit 0, lines 2, commits xlu_push_reduce:1 xlu1_push_reduce:1 xlu_pop:28 xlu1_pop:28 xlu_push_reduce:1 xlu_push_reduce:1 xlu_pop:27 xlu_pop:34" \
  "a fold with [3] goes to xlu1 and one without to xlu0, issued in one cycle, each unit taking its eight elements one a cycle (512 bytes a cycle) through 10 stages: both pops (rs2 0 and 1) commit in one cycle, 28 after their issue; the same folds both on xlu0 are issued a cycle apart and the second's elements enter behind the first's: its pop commits 8 cycles after the first's"

echo "-- the machine PyTorchSim measures on (examples/tpuv6e/gem5)"

# on_machine <program>: runs it on the v6e machine, of 128 lanes
on_machine() {
  timeout 300 "$GEM5" -d "$BUILD/m5out-tpuv6e-machine-$1" "$MACHINE" -c "$BUILD/tpuv6e-$1" --model "$MODEL" \
    --machine-config "$BUILD/tpuv6e-128.yml" \
    > "$BUILD/tpuv6e-machine-$1.gem5.log" 2>&1
  rc[machine-$1]=$?
}

# config <run> <section> <key>, window <run> <dump> <name>: scripts/sim.sh's, of the run on the v6e machine
config() { gem5_config "$BUILD/m5out-tpuv6e-machine-$1" "${@:2}"; }
window() { gem5_window "$BUILD/m5out-tpuv6e-machine-$1" "${@:2}"; }

for program in scratchpad valu wma slots convert loads; do on_machine $program; done
report "exit ${rc[machine-scratchpad]}, ports $(config scratchpad system.spad load_ports) $(config scratchpad system.spad store_ports) $(config scratchpad system.spad access_ports), latency $(config scratchpad system.spad latency); requests $(config scratchpad system.cpu executeLSQRequestsQueueSize); integer units $(grep -c '^opClass=IntAlu$' "$BUILD/m5out-tpuv6e-machine-scratchpad/config.ini"), VALUs $(grep -c '^unit=Vpu$' "$BUILD/m5out-tpuv6e-machine-scratchpad/config.ini")" \
  "exit 0, ports 3 2 4, latency 1; requests 2; integer units 6, VALUs 4" \
  "the v6e machine: a scratchpad of 3 load, 2 store and 4 access ports a cycle, two LSQ requests, six integer units and four VALUs"
report "at most $(window scratchpad 1 system.spad.loadsPerCycle::max_value) loads, $(window scratchpad 1 system.spad.storesPerCycle::max_value) stores, $(window scratchpad 1 system.spad.accessesPerCycle::max_value) accesses a cycle" \
  "at most 3 loads, 2 stores, 4 accesses a cycle" \
  "scratchpad.S's independent loads and stores, three and two in turn: the scratchpad takes 3 loads, 2 stores and 4 accesses in a cycle"
report "$(window loads 2 system.cpu.numCycles) and $(window loads 4 system.cpu.numCycles), at most $(window loads 2 system.spad.loadsPerCycle::max_value) loads a cycle" \
  "40 and 40, at most 3 loads a cycle" \
  "loads.S's 64 loads take the same from lines 128 and 64 bytes apart: the scratchpad has no banks, its ports take any address"
report "busy $(window valu 1 system.cpu.units.Vpu.admitted) of $(window valu 1 system.cpu.numCycles) cycles" "busy 17 of 35 cycles" \
  "valu.S's 64 independent vfadds and vfmuls keep the VALUs busy 17 cycles: 4 a cycle into units 2 deep, whatever the mix"
report "busy $(window wma 1 system.cpu.units.Vpu.admitted) of $(window wma 1 system.cpu.numCycles) cycles" "busy 17 of 35 cycles" \
  "wma.S's 16 vfwmaccbf16 keep the VALUs busy 17 cycles, as valu.S's 64 ops do: a slot for each register of f32 sums, two for a register of bf16 factors"
# slots <window> ...: the cycles the VALUs are busy in each of slots.S's windows
slots() { for n; do window slots "$n" system.cpu.units.Vpu.admitted; done | paste -sd' '; }
report "exit ${rc[machine-slots]}, busy $(slots 1 2) cycles" "exit 0, busy 16 20 cycles" \
  "slots.S: a conversion takes a VALU slot for each register it writes and an sfu_push for each it pushes: sixteen packs of four registers, then four turns of a pack, an unpack_lo, an unpack_hi, an unpack_b11 and an sfu_push of four, whose sfu_pops take none"
report "busy $(slots 3 4) cycles" "busy 12 8 cycles" \
  "slots.S: 24 words in groups of four registers: a pack writes three and may take its slots in two cycles (sixteen in 12), an sfu_push pushes the whole group (four with a vfadd of three registers each in 7, and one more as the VALUs are 2 deep)"
report "busy $(slots 5 6) cycles" "busy 1 10 cycles" \
  "slots.S: a pack squashed with part of its slots leaves none to the next: the packs behind a jump run a cycle, and eleven of three registers at its target 9 cycles more"
report "busy $(slots 7 8 9 10) cycles" "busy 21 21 21 21 cycles" \
  "slots.S: sixteen turns of four vfadds and one pack, one unpack_lo, one sfu_push, or a minimum and a maximum in turn, of one register, take 5 cycles to the vfadds' 4, as on a v6e, and one more as the VALUs are 2 deep"
report "exit ${rc[machine-convert]}, busy $(window convert 1 system.cpu.units.Vpu.admitted) $(window convert 2 system.cpu.units.Vpu.admitted) cycles" \
  "exit 0, busy 37 41 cycles" \
  "convert.S: a register of f32 rounded to bf16, widened and added to takes 0.75 cycles, two through one of bf16 1.25, as on a v6e (48 and 32 steps in 36 and 40, and one more as the VALUs are 2 deep): the VALU slots bound them, not the Misc unit's width"
timeout 300 "$GEM5" -d "$BUILD/m5out-tpuv6e-machine-other" "$MACHINE" -c "$BUILD/tpuv6e-valu" --model "$BUILD/libprint_args.so" \
  --machine-config "$BUILD/tpuv6e-128.yml" > "$BUILD/tpuv6e-machine-other.gem5.log" 2>&1
rc[machine-other]=$?
why=$(grep -Fc "coprocessorSlotInsns names pack, which is no instruction of print_args" "$BUILD/tpuv6e-machine-other.gem5.log")
report "exit ${rc[machine-other]}, reason given $why" "exit 1, reason given 1" \
  "gem5 stops on a model without an instruction the machine gives VALU slots"

for sim in spike qemu; do
  echo "-- what it computes, on $sim"
  SIM=$sim QEMU=$QEMU "$HERE/functional/run.sh" "$BUILD" "$SPIKE" "$PK" || failed=1
done

exit $failed
