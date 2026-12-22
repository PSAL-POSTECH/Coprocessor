#!/usr/bin/env bash
# The tpu example: its timing on gem5, then what it computes on Spike and on QEMU (functional/run.sh). Usage: tests/tpu/run.sh [build-dir [spike [pk [gem5.opt [qemu-riscv64]]]]]
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/../../scripts/sim.sh"
failed=0
declare -A rc

report() {
  if [ "$1" = "$2" ]; then echo "PASS  $3 ($1)"; else echo "FAIL  $3 ($1, expected $2)"; failed=1; fi
}

on_gem5() {
  gem5_run "$BUILD/m5out-tpu-$1" "$BUILD/libtpu.so" "$3" "$BUILD/tpu-$2" --max-ticks 100000000 \
    > "$BUILD/tpu-$1.gem5.log" 2>&1
  rc[$1]=$?
}

said() {
  local line count=0
  for line in "${@:2}"; do
    [ "$(grep -Fxc "[cp] $line" "$BUILD/tpu-$1.gem5.log")" = 1 ] && count=$((count + 1))
  done
  echo $count
}

times() { grep -Fxc "[cp] $2" "$BUILD/tpu-$1.gem5.log"; }

lines() { grep -c "^\[cp\] $2 " "$BUILD/tpu-$1.gem5.log"; }

for program in sfu removed one_cycle xlu xlu_fold xlu_folds xlu_pattern loads addresses; do
  rv_program "$HERE/$program.S" "$BUILD/tpu-$program" || { echo "FAIL  $program.S does not build"; exit 2; }
done
# The test machines: examples/tpu/machine.yml with each overlay's keys.
for overlay in trace xlu xlu_issue xlu_move xlu_wide; do
  machine_over "$REPO/examples/tpu/machine.yml" "$HERE/$overlay.yml" > "$BUILD/tpu-$overlay.yml"
done
machine_with "$BUILD/tpu-trace.yml" 'tpu_sfu_latency_cycles: 4' > "$BUILD/tpu-latency-4.yml"
machine_with "$BUILD/tpu-trace.yml" 'cp_trace: 0' 'tpu_sfu_latency_cycles: 0' > "$BUILD/tpu-latency-0.yml"

echo "-- the counters, with no simulator"
"$BUILD/tpu_ports" "$BUILD/libtpu.so" > "$BUILD/tpu-ports.log" 2>&1
rc[ports]=$?
report "exit ${rc[ports]}, $(grep -c '^PASS' "$BUILD/tpu-ports.log") passed" "exit 0, 7 passed" \
  "tpu_ports: each component's counters count what the cases worked out by hand say (tpu-ports.log)"

echo "-- special-function unit"
on_gem5 sfu sfu "$BUILD/tpu-trace.yml"
on_gem5 latency-4 sfu "$BUILD/tpu-latency-4.yml"

# eup_timing <run> <wait> <step>: the push and pop of sfu.S in a run's log. The pushes are issued one a cycle and commit
# the cycle after; the first two pops wait <wait> cycles for the first rows out of the EUP, the next three find theirs; each
# link of the chain is a pop that commits <step> cycles after its issue, its reader a push issued then.
eup_timing() {
  local log=$1 wait=$2 step=$3
  echo "pushes $(said "$log" "issue sfu_push: the first, input queue 0, output queue 0") and" \
    "$(times "$log" "issue sfu_push: 1 cycles after the last issue, 0 in flight, input queue 1, output queue 0")," \
    "commits: $(times "$log" "commit sfu_push: 1 cycles after its issue") pushes after 1, pops after $wait" \
    "$(times "$log" "commit sfu_pop: $wait cycles after its issue"), after 1 $(times "$log" "commit sfu_pop: 1 cycles after its issue")," \
    "after $step $(times "$log" "commit sfu_pop: $step cycles after its issue"); readers" \
    "$(times "$log" "issue sfu_push: $step cycles after the last issue, 0 in flight, input queue 0, output queue 0") after $step"
}
EUP_TIMING="pushes 1 and 4, commits: 8 pushes after 1, pops after 8 2, after 1 3, after 12 3; readers 2 after 12"
EUP_TIMING_4="pushes 1 and 4, commits: 8 pushes after 1, pops after 2 2, after 1 3, after 6 3; readers 2 after 6"
report "exit ${rc[sfu]}, $(eup_timing sfu 8 12)" "exit 0, $EUP_TIMING" \
  "gem5 issues five sfu_push one per cycle, each committing the cycle after (its row is queued); the pop of the first waits 8 cycles for its row, which enters the EUP the cycle after the queue and leaves 10 later; down a chain of three, a pop commits 1 + 10 + 1 cycles after its issue and its reader, the next push, is issued then"
report "exit ${rc[latency-4]}, $(eup_timing latency-4 2 6)" "exit 0, $EUP_TIMING_4" \
  "gem5 follows tpu_sfu_latency_cycles: 4 from the machine description: each pop of the chain commits 1 + 4 + 1 cycles after its issue"

echo "-- cross-lane unit: a delay line of 3 slots, an input queue of 8, a buffer of any tile, one 32-bit element a cycle in and out"
on_gem5 xlu xlu "$BUILD/tpu-xlu.yml"
on_gem5 xlu-fold xlu_fold "$BUILD/tpu-xlu.yml"
on_gem5 xlu-folds xlu_folds "$BUILD/tpu-xlu.yml"
on_gem5 xlu-wide xlu_fold "$BUILD/tpu-xlu_wide.yml"
on_gem5 xlu-issue xlu_fold "$BUILD/tpu-xlu_issue.yml"
on_gem5 xlu-pattern xlu_pattern "$BUILD/tpu-xlu.yml"
on_gem5 xlu-move xlu_pattern "$BUILD/tpu-xlu_move.yml"
on_gem5 xlu-move-exchange xlu "$BUILD/tpu-xlu_move.yml"
folded=$(said xlu-fold "issue xlu_push_reduce: the first, input queue 0, output queue 0" \
  "issue xlu_pop: 1 cycles after the last issue, 0 in flight, input queue 2, output queue 0")
report "exit ${rc[xlu-fold]}, lines $folded, commits $(times xlu-fold "commit xlu_pop: 9 cycles after its issue")" \
  "exit 0, lines 2, commits 1" \
  "a fold push of 2 (xlu_push_reduce) is timed as xlu_push: its pop is issued the cycle after, with both elements in the input queue; they enter the 3 stages one a cycle from the next, the pop takes the two slots one a cycle, and commits in 9"
closed=$(said xlu-folds "issue xlu_push_reduce: 1 cycles after the last issue, 0 in flight, input queue 2, output queue 0" \
  "issue xlu_pop: 1 cycles after the last issue, 1 in flight, input queue 2, output queue 0")
report "exit ${rc[xlu-folds]}, lines $closed, commits $(times xlu-folds "commit xlu_pop: 8 cycles after its issue") and $(times xlu-folds "commit xlu_pop: 9 cycles after its issue")" \
  "exit 0, lines 2, commits 1 and 1" \
  "two fold pushes of 2 that each close their tile (field [4]) go back to back: the second's elements enter the stages behind the first's, not after its pop; the first pop commits in the cycle xlu_fold.S's lone one does (8 after its issue, a cycle later), the second 2 cycles after it (9 after its own)"
wide=$(said xlu-wide "issue xlu_pop: 1 cycles after the last issue, 0 in flight, input queue 2, output queue 0")
report "exit ${rc[xlu-wide]}, lines $wide, commits $(times xlu-wide "commit xlu_pop: 7 cycles after its issue")" \
  "exit 0, lines 1, commits 1" \
  "with tpu_xlu_bytes_per_cycle: 1024 (two 32-bit elements on 128 lanes) both elements enter the stages in one cycle and the pop takes both slots in one: it ends two cycles sooner, in 7"
issued=$(said xlu-issue "issue xlu_pop: 0 cycles after the last issue, 1 in flight, input queue 0, output queue 0")
report "exit ${rc[xlu-issue]}, lines $issued, commits $(times xlu-issue "commit xlu_pop: 10 cycles after its issue")" \
  "exit 0, lines 1, commits 1" \
  "with tpu_xlu_issue_width: 2 the pop issues in the push's cycle, before the push's elements are in the input queue, and ends in the same cycle as when issued a cycle later: 10 after its own issue"

delay=$(said xlu "issue xlu_push: the first, input queue 0, output queue 0" \
  "issue xlu_pop: 1 cycles after the last issue, 0 in flight, input queue 2, output queue 0")
report "exit ${rc[xlu]}, lines $delay, commits $(times xlu "commit xlu_pop: 9 cycles after its issue")" \
  "exit 0, lines 2, commits 2" \
  "a pop is issued the cycle after its tile's last push, whose two elements are in the input queue; they enter the stages one a cycle from the next, the last is in the buffer 3 later, the tile is taken in the next, its slots leave the line in the next and are taken one a cycle in the next two: both tiles' first pops commit in 9 (the second tile's second pop, behind the first, in 10: the unit's output rate is shared by its pops)"

report "exit ${rc[xlu-pattern]}, sets $(lines xlu-pattern "issue xlu_set_pattern:"), commits $(lines xlu-pattern "commit xlu_pop:")" \
  "exit 0, sets 3, commits 2" \
  "a set pattern is taken by the pushes after it on gem5 too: both tiles' first pops are accepted, the second's with a set between its pushes"

report "commits $(times xlu-pattern "commit xlu_pop: 9 cycles after its issue") and $(times xlu-move "commit xlu_pop: 12 cycles after its issue"), $(times xlu-move-exchange "commit xlu_pop: 9 cycles after its issue")" \
  "commits 2 and 2, 2" \
  "a move's tile passes tpu_xlu_move_latency_cycles (6 in xlu_move.yml): its first pops commit in 12, 3 cycles later than through 3 stages; an exchange's tile passes tpu_xlu_exchange_32bit_latency_cycles (3): xlu.S's two first pops commit in 9, as on xlu.yml"

pushes=("issue xlu_push: 1 cycles after the last issue, 1 in flight, input queue 1, output queue 0" \
  "issue xlu_push: 9 cycles after the last issue, 0 in flight, input queue 1, output queue 0")
for queues in "2 0" "3 0" "4 1" "5 2" "6 3" "7 4"; do
  pushes+=("issue xlu_push: 1 cycles after the last issue, 0 in flight, input queue ${queues% *}, output queue ${queues#* }")
done
report "lines $(said xlu "${pushes[@]}"), waits $(times xlu "commit xlu_push: 8 cycles after its issue") and $(times xlu "commit xlu_push: 2 cycles after its issue")" \
  "lines 8, waits 1 and 1" \
  "the push after the pop is issued behind it and waits at the head until it ends (8 cycles); then pushes of two are issued one per cycle while the input queue has room, the last waiting at the head 2 cycles for it"

full=$(said xlu \
  "issue xlu_pop: 1 cycles after the last issue, 0 in flight, input queue 2, output queue 16" \
  "issue xlu_pop: 1 cycles after the last issue, 1 in flight, input queue 1, output queue 16")
report "lines $full of $(lines xlu issue), commits $(times xlu "commit xlu_pop: 10 cycles after its issue")" "lines 2 of 13, commits 1" \
  "the buffer holds the whole tile, 16 + 2 elements, and the line never stops; the second pop is issued the cycle after the first and waits behind it at the head; the unit's output rate is shared by its pops, so it takes its 2 slots in the two cycles after the first pop's last: it commits in 10, 2 cycles after the first"

echo "-- one-cycle instructions"
on_gem5 one_cycle one_cycle "$BUILD/tpu-trace.yml"

one_cycle=()
for name in vlane_idx compute dma_config_desc dma_index_key mvin mvin2 mvin3 mvout; do
  one_cycle+=("commit $name: 1 cycles after its issue")
done
drained=$(times one_cycle "issue sfu_push: 12 cycles after the last issue, 0 in flight, input queue 0, output queue 0")
commits="$(said one_cycle "${one_cycle[@]}") of $(lines one_cycle commit)"
report "exit ${rc[one_cycle]}, behind an empty model $drained, commits $commits" \
  "exit 0, behind an empty model 1, commits 8 of 11" \
  "gem5 takes each custom-2 and DMA instruction of tpu::Misc and commits it one cycle after its issue (the sfu_push reading the pop's result is issued 12 after it)"

echo "-- the model"
on_gem5 latency-0 sfu "$BUILD/tpu-latency-0.yml"
why=$(grep -Fc "tpu: machine description: tpu_sfu_latency_cycles: '0' is not a pipeline depth: at least 1" \
  "$BUILD/tpu-latency-0.gem5.log")
report "exit ${rc[latency-0]}, reason given $why" "exit 1, reason given 1" "gem5 stops on tpu_sfu_latency_cycles: 0"

for sim in spike qemu; do
  ${sim}_run "$BUILD/libtpu.so" "$HERE/functional/machine.yml" "$BUILD/tpu-sfu" > "$BUILD/tpu-sfu.$sim.log" 2>&1
  report "exit $?" "exit 0" "$sim runs sfu.S to the program's exit"
done

echo "-- a special function that is gone"
spike_run "$BUILD/libtpu.so" "$HERE/functional/machine.yml" "$BUILD/tpu-removed" > "$BUILD/tpu-removed.spike.log" 2>&1
spike_illegal "$BUILD/tpu-removed.spike.log" 2c10345b; report "illegal $?" "illegal 0" "spike: vexp is an illegal instruction, no model owns it"
qemu_run "$BUILD/libtpu.so" "$HERE/functional/machine.yml" "$BUILD/tpu-removed" --trace="$BUILD/tpu-removed.qemu.log.in_asm" > "$BUILD/tpu-removed.qemu.log" 2>&1
qemu_illegal "$BUILD/tpu-removed.qemu.log" 2c10345b; report "illegal $?" "illegal 0" "qemu: vexp is an illegal instruction, no model owns it"
gem5_run "$BUILD/m5out-tpu-removed" "$BUILD/libtpu.so" "$BUILD/tpu-trace.yml" "$BUILD/tpu-removed" > "$BUILD/tpu-removed.gem5.log" 2>&1
gem5_illegal "$BUILD/tpu-removed.gem5.log" 2c10345b; report "illegal $?" "illegal 0" "gem5: vexp is an illegal instruction, no model owns it"

for sim in spike qemu; do
  echo "-- what it computes, on $sim"
  SIM=$sim QEMU=$QEMU "$HERE/functional/run.sh" "$BUILD" "$SPIKE" "$PK" || failed=1
done

echo "-- the machine PyTorchSim measures on (examples/tpu/gem5)"
timeout 300 "$GEM5" -d "$BUILD/m5out-tpu-machine" "$REPO/examples/tpu/gem5/machine.py" -c "$BUILD/tpu-sfu" \
  --model "$BUILD/libtpu.so" --machine-config "$BUILD/tpu-trace.yml" > "$BUILD/tpu-machine.gem5.log" 2>&1
rc[machine]=$?
report "exit ${rc[machine]}, $(eup_timing machine 8 12)" "exit 0, $EUP_TIMING" \
  "machine.py runs sfu.S to the program's exit, the reader of a pop's result issued 12 cycles after the pop"

# misc_per_cycle <run>: the most tpu::Misc instructions issued in one cycle, and how many it issued, from the trace
misc_per_cycle() {
  awk '/^\[cp\] issue / { split($0, part, ": "); name = substr(part[1], 12); split(part[2], after, " ")
      if (after[1] == "the") at = 0; else at += after[1]
      if (name ~ /^(vlane_idx|compute|dma_config_desc|dma_index_key|mvin|mvin2|mvin3|mvout)$/) { n[at]++; all++ } }
    END { for (c in n) if (n[c] > most) most = n[c]; print most + 0, all + 0 }' "$BUILD/tpu-$1.gem5.log"
}

timeout 300 "$GEM5" -d "$BUILD/m5out-tpu-machine-misc" "$REPO/examples/tpu/gem5/machine.py" \
  -c "$BUILD/tpu-one_cycle" --model "$BUILD/libtpu.so" --machine-config "$BUILD/tpu-trace.yml" \
  > "$BUILD/tpu-machine-misc.gem5.log" 2>&1
rc[machine-misc]=$?
report "exit ${rc[machine-misc]}, at most and in all $(misc_per_cycle machine-misc)" "exit 0, at most and in all 2 8" \
  "machine.py issues one_cycle.S's eight tpu::Misc instructions at most two a cycle, though the CPU issues 12"

machine_with "$BUILD/tpu-trace.yml" 'tpu_misc_issue_width: 3' > "$BUILD/tpu-misc-3.yml"
machine_with "$BUILD/tpu-trace.yml" 'cp_trace: 0' 'tpu_misc_issue_width: 0' > "$BUILD/tpu-misc-0.yml"
for width in 3 0; do
  timeout 300 "$GEM5" -d "$BUILD/m5out-tpu-machine-misc-$width" "$REPO/examples/tpu/gem5/machine.py" \
    -c "$BUILD/tpu-one_cycle" --model "$BUILD/libtpu.so" --machine-config "$BUILD/tpu-misc-$width.yml" \
    > "$BUILD/tpu-machine-misc-$width.gem5.log" 2>&1
  rc[machine-misc-$width]=$?
done
report "exit ${rc[machine-misc-3]}, at most and in all $(misc_per_cycle machine-misc-3)" \
  "exit 0, at most and in all 3 8" "gem5 follows tpu_misc_issue_width: 3 from the machine description"
why=$(grep -Fc "tpu: machine description: tpu_misc_issue_width: '0' is not an issue width: at least 1" \
  "$BUILD/tpu-machine-misc-0.gem5.log")
report "exit ${rc[machine-misc-0]}, reason given $why" "exit 1, reason given 1" "gem5 stops on tpu_misc_issue_width: 0"

# window <run> <dump> <name>: the value of the stat named <name> in the dump-th dump, 0 if the dump does not print it
window() {
  awk -v want="$3" -v n="$2" '/Begin Simulation Statistics/ { s++ } s == n && $1 == want { v = $2 } END { print v + 0 }' \
    "$BUILD/m5out-tpu-$1/stats.txt"
}

# data_reads <run> <dump>: each memory's reads of data in the dump-th dump, in the order of config.ini
data_reads() {
  local memory reads=()
  for memory in $(grep -o '^\[system\.mem_ctrls[0-9]*\]$' "$BUILD/m5out-tpu-$1/config.ini" | tr -d '[]'); do
    reads+=("$(window "$1" "$2" "$memory.numReads::cpu.data")")
  done
  echo "${reads[*]}"
}

timeout 300 "$GEM5" -d "$BUILD/m5out-tpu-machine-loads" "$REPO/examples/tpu/gem5/machine.py" \
  -c "$BUILD/tpu-loads" --model "$BUILD/libtpu.so" --machine-config "$BUILD/tpu-trace.yml" > "$BUILD/tpu-machine-loads.gem5.log" 2>&1
report "$(data_reads machine-loads 2); $(data_reads machine-loads 4)" "64 0; 32 32" \
  "loads.S's 64 loads from lines 128 bytes apart all read bank 0; from lines 64 bytes apart, 32 each bank"
report "$(window machine-loads 2 system.cpu.numCycles) and $(window machine-loads 4 system.cpu.numCycles)" "85 and 51" \
  "the 64 loads over both banks take 34 cycles fewer than in one: two of them commit a cycle, not one"

timeout 300 "$GEM5" -d "$BUILD/m5out-tpu-machine-addresses" "$REPO/examples/tpu/gem5/machine.py" \
  -c "$BUILD/tpu-addresses" --model "$BUILD/libtpu.so" --machine-config "$BUILD/tpu-trace.yml" \
  > "$BUILD/tpu-machine-addresses.gem5.log" 2>&1
report "$(window machine-addresses 2 system.cpu.numCycles)" "85" \
  "addresses.S's 64 vector loads, each with the addi that steps its pointer, take 85 cycles (93 with four integer units, 88 with five)"

exit $failed
