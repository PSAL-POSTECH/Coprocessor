# Systolic array (`tpu::Systolic`, unit `SYSTOLIC`)

`examples/tpu/systolic.hpp` models the tpu example's systolic array: an input queue, a pipeline of `2 x lanes - 1`
stages that holds a row for one stage per cycle, and an output queue. It is a `cp::Unit` whose `cycle()` moves the
head instruction and the rows; Spike and QEMU also get the values (`functional()`), gem5 only the timing.
The instructions are SiFive VCIX custom-2 encodings (see SiFive's VCIX specification for the `sf.vc.*` forms):

| name | match | mask |
|---|---|---|
| `systolic input push` | `0x2200305B` | `0xFE00707F` |
| `systolic weight push` | `0x2600305B` | `0xFE00707F` |
| `systolic pop` | `0x0800305B` | `0xFE00707F` |

(`examples/tpu/systolic.hpp:74-77`). The model `libtpu.so` holds it beside `Sfu`, `Misc`, `Xlu` and `Msa`
(`examples/tpu/tpu.cc:13-22`).

## 1. Structure

```
 issue --> insns() (depth 2, 1 a cycle) --head--+
                                                | whole mode: the head works the instruction itself
                                                | command mode: it hops into commands_ (N slots), whose head works
                                                v
 input push --in_ (rows a cycle)--> input_queue --1 row a cycle--> array (Pipeline, 2L-1 stages) --> output_queue
 weight push --in_ (beats a cycle)--> weights                                   pop <--pop_ (rows a cycle)--+
```

Blocks (`examples/tpu/systolic.hpp:437-444`): widths `in` (default unlimited) and `pop`; queues `commands`,
`input_queue`, `output_queue`; pipeline `array`. They are behaviour, not statistics.

Keys (`examples/tpu/systolic.hpp:87-112`, `:429-435`):

| key | default | meaning |
|---|---|---|
| `vpu_num_lanes` | 128 | lanes; the array has `2 x lanes - 1` stages. Under 1 is a `ParamError`. |
| `tpu_systolic_queue_entries` | 256 | capacity, in rows, of the input and of the output queue. Under 1 is a `ParamError`. |
| `tpu_systolic_command_queue` | 0 | 0: whole mode. N: command mode, N command slots. |
| `tpu_systolic_in_rows_per_cycle` | unlimited | rows or beats an input or weight push moves a cycle (command mode). |
| `tpu_systolic_pop_rows_per_cycle` | queue entries | rows a pop takes a cycle. In whole mode the width is the queue size. |
| `tpu_systolic_weight_waits` | 0 | 1: a weight push moves only while the input queue is empty and the array idle. |

The last three need a command queue: a description that names the in or pop key, or sets waits, with
`tpu_systolic_command_queue: 0` is refused with "tpu_systolic_command_queue: '0' is no queue: what moves at issue
moves whole, and waits for nothing" (`:98-103`).

## 2. Instruction path

- gem5 asks `can_accept` before it issues; the model answers `valid()` and room in `insns()`
  (`src/cp.cc:339-343`; gem5 `src/cpu/minor/execute.cc:821`). `insns()` is depth 2 with one push a cycle
  (`src/cp.cc:253`). A row or instruction pushed in cycle t is visible from t + 1 (`include/cp/queue.hpp:16-19`), so
  the head sees an instruction one cycle after its issue.
- `valid()` is flow control only (`include/cp/unit.hpp:39-41`). In whole mode it is always true. In command mode it is
  true only while `insns()` holds nothing and `commands_` has a free slot (`examples/tpu/systolic.hpp:123-125`).
- A wrong instruction is accepted and faulted when it reaches the head, with the first rule it breaks
  (`wrong()`, `:210-226`):
  1. a pop, or any instruction with `vl > 0`, whose format names no element of its width:
     `systolic: format %u names no element of %u bits`;
  2. an input push before any weight push of at least one beat: `systolic input push: no weight was pushed before it`;
  3. a pop to bfloat16: `systolic pop: a pop to bfloat16 is not modeled`.

  The checks run at the head because the instructions ahead of it in `insns()` have changed `weighted_` by then
  (`:217`, `:229-231`). A fault completes the instruction as failed: Spike exits 1 as its `execute` returns, gem5
  prints the reason and exits when the instruction commits (`include/cp/unit.hpp:56-61`, `src/cp.cc:459-466`; gem5
  `src/cpu/minor/execute.cc:1246` is the commit call).
- Element format, from `rs1` and the element width (`:186-202`): code 0 is the width's own (8 bits int8, 16 half,
  32 single, 64 zeros); 1 and 2 are E4M3 and E5M2 at 8 bits; 3 is bfloat16 at 16 bits; every other pair is none.

## 3. `cycle()`

In this order (`examples/tpu/systolic.hpp:130-175`):

1. Spike only: the weight beats taken last cycle land (`land()`), held from this cycle's array step on.
2. `enable = !output_.full()`, read before anything moves: the output queue had room as the cycle began. A pop in this
   cycle does not give room back until the next one (`include/cp/queue.hpp:88-91`).
3. Head work.
   - Whole mode: the head of `insns()`. A wrong one leaves; otherwise `work()` runs and, once it completed, the
     instruction leaves.
   - Command mode: the head of `commands_` works; then the visible head of `insns()`, if `commands_` is not full,
     leaves `insns()`, is checked by `wrong()` and enters `commands_` (`enter()`). An instruction with `vl` 0 completes at
     that hop and never enters (`:233-242`).
4. Array step. If `enable` and the array's head is finished, it leaves, is summed (Spike) and goes into the output
   queue. If `enable` and the input queue has a visible row and the array takes it, the row enters and `rows` counts
   it. The array takes a row when it is not blocked and one cycle has passed since the last push
   (`include/cp/pipeline.hpp:75-77`).
5. `rows_in_flight` adds the array's size after the pop and the push.

`Pipeline` ages every row each cycle, and none while its finished head waits; a finished head is visible, to be
taken, from `op_lat` cycles after its push (`include/cp/pipeline.hpp:15-17`, `:129-152`). So the array holds still only
while its finished head cannot move: when the output queue had no room, rows also cannot enter.

### Per instruction (`work()`, `:246-307`)

- **Input push.** Moves `n = min(vl - done, in_.available(), input_.available())` rows into `input_queue`; Spike makes
  each row's values (`pushed()`). Whole mode moves all `vl` or none. Complete when `vl` rows have moved.
- **Weight push.** With `tpu_systolic_weight_waits` it first waits for an empty input queue and an idle array. It takes
  `n = min(vl - done, in_.available())` beats. Spike keeps them in `landing_`. Complete at `vl`. No row enters the array.
- **Pop.** Takes `n = min(vl - done, pop_.available(), output_.length())` visible rows; Spike writes row i to element
  i of `vd`. Whole mode takes all `vl` or none. If it asks more rows than the unit holds anywhere (input queue empty,
  array idle and `output_.size() < vl - done`: nothing behind it can add rows) it faults
  `systolic pop: %u elements asked, %llu computed`, the count being `done + output_.size()` (`:279-287`).
  A pop that can still be satisfied waits at the head.

A pop that waits blocks the instructions behind it in the unit, in program order; `insns()` holds two, so one more
instruction is accepted behind it (`tests/tpu/ports.cc:340`, `:361`; visibility and blocks: `docs/design/ENGINE.md` §3, §4).

### Latency, nothing ahead

Let an input push be carried out at cycle c (issued at c - 1). Its row k is visible in the input queue at c + 1, enters
the array at c + 1 + k, finishes at c + 1 + k + S (S = `2 x lanes - 1`), is in the output queue the same cycle and is
visible a cycle later: poppable from c + k + S + 2. At 4 lanes (S = 7), a pop of 4 issued in cycle c commits 12 cycles
after its issue (`tests/tpu/run.sh:69-78`, `tests/tpu/systolic_full.S`).

With rows queued: pushes of two are issued one a cycle while the input queue has room, then one every two cycles
(`tests/tpu/run.sh:80-90`, `systolic_stream.S`). With the output queue full the array stops; a pop of four takes its
rows at the head the cycle after its issue and the array moves again the cycle after that (`tests/tpu/run.sh:92-97`).

## 4. Which weights a row meets

- **Whole mode.** A row carries the weights landed when it is pushed (`pushed()`, `:340-349`: `whole_ && landed_.size()
  ? landed_.back().weights : nullptr`), a shared, never-modified snapshot. A later weight push does not change rows
  already in the array.
- **Command mode.** A row records the array step count it entered at (`advances_`, `:164`, `:172-174`). At stage k it
  meets the weights held at step `entered + k` (`met()`, `:329-337`), so a weight push lands on rows still in the
  array. Beats land in the cycle after they are taken, and a version no row can still meet is dropped (`land()`,
  `:363-384`).

Spike's `sum()` (`:312-326`): stage k adds, for lane L, `input[k - L] x W[L][k - L]`; the last stage also does the
anti-diagonals of a host with more lanes than `vpu_num_lanes`. A lane keeps its last `lanes` weights, oldest dropped
(`LaneWeights`, `:33-54`). A pop narrows to int8, half, E4M3 or E5M2 (by `frm`, CSR 0x002), else writes
singles (`:387-412`).

## 5. Counters

Group `cp`, as gem5 prints them: `cp.SYSTOLIC.rows` and `cp.SYSTOLIC.rows_in_flight`, then one `cp.committed.<encoding>`
per encoding (`include/cp/instance.hpp:205-266`, `docs/design/ENGINE.md` §6; gem5 `src/cpu/minor/coprocessor_model.cc:44-91`, where a counter with a
capacity is described as "at most N a cycle").

| counter | capacity | counts |
|---|---|---|
| `rows` | 1 | rows entering the array |
| `rows_in_flight` | none | rows in the array, summed over cycles; each row adds S |
| `committed.systolic_input_push`, `committed.systolic_weight_push`, `committed.systolic_pop` | none | commits |

`tests/tpu/ports.cc:117-139` pins the list and its order; `:143-157` one row (rows 1, capacity 1, rows_in_flight 7 at
4 lanes); `tests/stats/run.sh:69` three pushes of four and three pops (12 rows, 3, 3).

`trace_queues` prints `, input queue N, output queue M` at an issue, `size()` of each queue: the rows held, visible or not
(`examples/tpu/systolic.hpp:177-181`).

## 6. Why it is built this way

- **A pop is accepted before its rows exist.** `valid()` is flow control, not a scoreboard; the pop waits at the head
  and blocks what follows. A pop that can never fill faults rather than waiting forever
  (`include/cp/unit.hpp:39-41`).
- **Every wait is queue, pipeline or port motion** (`push`, `pop`, `utilize`, pipeline aging), so on Spike, which runs
  each instruction to its end, a wait nothing can end is reported: "cp: <instruction> waits, and nothing in its unit
  moves any more" (`src/cp.cc:233-248`). A push when the output queue is full and no pop follows ends this way.
- **The array stops only while its finished head waits** (the `Pipeline` rule), not as a whole whatever it holds.
- **State is plain members and blocks**, so a squash that restores a copy of the model loses nothing
  (`tests/tpu/ports.cc:253-273`).
