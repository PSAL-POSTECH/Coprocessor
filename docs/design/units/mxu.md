# Matrix unit (`tpu::Mxu<Shape>`)

A unit of the tpu example, a `cp::Unit` whose `cycle()` carries out the head of `insns()` and moves rows through queues
and a pipeline. Spike and QEMU also get the values (`functional()`); gem5 gets the timing. It uses SiFive VCIX custom-2
encodings (see SiFive's VCIX specification for the `sf.vc.*` forms).

- `tpu::Mxu<Shape>` (`examples/tpu/mxu.hpp`) is in `libtpuv3.so` as `TPUV3_MXU` and in `libtpuv6e.so` as `TPUV6E_MXU`
  (`examples/tpuv3/tpuv3.cc`, `examples/tpuv6e/tpuv6e.cc`). The two models hold the same `Sfu`, `Misc`, `Xlu` and the
  `Mxu`; they differ in `Shape`.

Framework terms used here (`docs/design/ENGINE.md`): `insns()` and visibility, §3; `Port`, `Queue`, `Pipeline`, §4;
statistics, §6.

## 1. MXU

### Shape and keys

An array is `tpu_mxu_registers x lanes` columns by as many depths; an operand is that many registers. With two
registers an operand is an upper half, brought by `vmatprep` and held, and a lower half, brought by the `vmatpush` or
`vmatmul` that takes the held one. With one register (the v3, or `tpu_mxu_bound_to_lanes: 1`) there is no `vmatprep`.

`Shape` (`examples/tpuv3/tpuv3.cc:19-24`, `examples/tpuv6e/tpuv6e.cc:18-23`):

| | REGISTERS | SLOTS | WORD_A_CYCLE | INT8_MACS |
|---|---|---|---|---|
| v3 | 1 | 1 | false | 1 |
| v6e | 2 | 2 | true | 2 |

The v3's SLOTS and INT8_MACS are placeholders (no source gives the v3 either; `examples/tpuv3/tpuv3.cc:1-6`). The v3's
second MXU is TOGSim's array split, so `tpu_mxu_units` stays 1.

Keys (`examples/tpu/mxu.hpp:81-156`); each outside its range is a `ParamError`:

| key | default | range, effect |
|---|---|---|
| `vpu_num_lanes` | 128 | at least 1 |
| `tpu_mxu_queue_entries` | 256 | at least 4 ("a word of four rows needs 4"); capacity, in rows, of each input and output queue |
| `tpu_mxu_units` | 1 | 1 to 16, the arrays `rd[3:0]` can name |
| `tpu_mxu_bound_to_lanes` | 0 | 0, or 1: an array of lanes x lanes (one register) |
| `tpu_mxu_registers` | Shape (1 when bound) | 1 or 2; not 2 when bound |
| `tpu_mxu_issue_slots` | Shape SLOTS | at least 1 |
| `tpu_mxu_word_a_cycle` | Shape | 0 a row a cycle, 1 a word a cycle |
| `tpu_mxu_int8_macs_per_pe` | Shape | 1 or 2 |
| `tpu_mxu_delay_cycles` | `2 x registers x lanes - 1` | line length, at least 1 |

### Instructions

The `rs1` field `[4:0]` and the array number (`rd[3:0]`, or `rs2` for `vpop`, `array_of`, `:72-74`) (`:56-64`):

| instruction | match | what it does |
|---|---|---|
| `vmatprep` | `0x2A00305B` | holds the upper half of an operand: `[2]` 0 weights, 1 inputs. Nothing enters the array. |
| `vmatpush` | `0x2600305B` | stages one weight per row in every column, in the half of the depth `[4:3]` names (1 first, 2 second); clears the held weights' half. |
| `vmatmul` | `0x2200305B` | with `[2]` set first makes the staged weights active; then puts `vl x rows_in_word` input rows in the input queue; clears the held inputs' half. |
| `vpop` | `0x0800305B` | takes `vl` rows of the lower (`[2]` 0) or upper (1) half of the columns into `vd`; `[3]` adds the next array's row; format 0 writes singles, 1 int32. |

(mask `0xFE00707F`, `:199-203`). `[1:0]` is the format of a word: 1 four int8, 2 four 8-bit floats (E5M2 when
`rd[4]` is set, else E4M3), 3 two bfloat16; `rows_in_word` is 4, 4, 2 (`:66-70`). Format 0, a single, is no operand format
(the matrix unit takes no fp32): a `vmatprep`, `vmatpush` or `vmatmul` of it faults. A `vpop`'s format is another field: 0 writes
singles, 1 int32. A word is 32 bits.

### Structure

```
 issue --> insns() (2W, W a cycle; W = SLOTS + arrays) --heads in program order-->
   vmatprep / vmatpush: the array's state and values only
   vmatmul: vl x rows_in_word rows --> array<i>_input --one word a cycle--> array<i>_line --> array<i>_lower, array<i>_upper
   vpop: vl rows <-- one of the output queues
```

Blocks (`:252-327`, `:719-727`): per unit the widths `input`, `issue`, `pop`; per array `weight_issue`, `input_issue`,
`pop_issue` (width 1 each), the queues `array<i>_input`, `array<i>_lower`, `array<i>_upper`, and the pipeline
`array<i>_line` (`delay` stages, interval 1). With one register the single output queue is `array<i>_output`, and there is
no upper queue. No block is a statistic.

### `cycle()` (`:168-178`)

1. Each array flows (`Array::flow`, `:285-311`):
   - The line's finished word leaves into **every** output queue of its array if each has room for all of its rows
     (`available() >= rows`). Every row goes to both halves' queues, and a `vpop` takes from one; so a program that
     never pops the other half fills it and stops the line.
   - Then the input queue's next word, if the line takes it and the shared `input` width has room for its rows, enters
     the line; `rows` counts `min(word rows, 2 or 1)`.
2. The head of `insns()` is carried out, and the next, in program order, until one cannot: `while (insns().length() &&
   start(insns().front()))`. So several instructions complete in one cycle.
3. `rows_in_flight` adds the rows in all lines; `active_cycles` adds 1 if any line holds a row.

### Carrying out an instruction (`start`, `:486-560`)

First `can_start()` runs the checks below. A failed check with a reason is a fault; a failed check with no reason (a
`vmatprep` whose operand's half is held) makes the instruction wait.

- **`vpop`.** Waits for `out.length() >= vl` (and the next array's with `[3]`), `pop` width of `vl` rows, and each array's
  `pop_issue`. Completes in the cycle. If its queue holds fewer than `vl` rows while the array's input queue is empty and its
  line idle (nothing behind can add rows) it faults `vpop: %u rows asked of the %s half, %zu computed`. A row of the wrong
  kind faults `vpop: format %u writes %s, and its row %u is of %s inputs`.
- **`vmatprep`, `vmatpush`.** Take one MXU `issue` slot and the array's `weight_issue` (`vmatpush`, weights' `vmatprep`) or
  `input_issue` (inputs' `vmatprep`), and complete in the cycle. A `vmatpush` keeps the weights staged; none enter the
  array.
- **`vmatmul`.** Takes an `issue` slot and the array's `input_issue`, waits until `input.available() >= vl x rows_in_word`,
  puts all its rows in the input queue, the first of each entry tagged with the entry's rows (`rows_a_cycle`, `:354-359`):
  a word under `tpu_mxu_word_a_cycle`, else one row; int8 `tpu_mxu_int8_macs_per_pe` times a 16-bit entry. Completes in the
  cycle. Spike makes the outputs of all its rows when it is carried out, after the latch.

Checks, in order (`can_start()`, `:390-481`):

1. the array is named: `%s: array %u, and the machine has %zu (tpu_mxu_units)`;
2. a `vpop`: a 32-bit element of format 0 or 1; `[3]` needs a next array; `[2]` needs two registers (messages at `:406-418`);
3. a `vmatprep`, `vmatpush` or `vmatmul` of format 0 faults: `%s: format 0 (singles) is not an operand format; the matrix unit
   takes int8, 8-bit floats and bfloat16`;
4. a `vmatprep` whose operand's half is held waits; a `vmatprep` with one register faults; the element width is 32 bits;
   `rd[4]` (E5M2) needs format 2 (`:422-436`);
5. a `vmatpush`'s `[4:3]` is 1, or 2 with two registers (not 0, not 3: `vmatpush3` is not modelled) (`:441-452`);
6. with two registers a `vmatpush` or `vmatmul` needs its operand's held half, of the same rows and the same kind
   (`:454-464`);
7. a `vmatmul` that latches needs a pushed weight; one that does not needs a latched one; its inputs' int8-ness must equal
   the weights' (`:469-480`).

The checks run at the head because the instructions ahead have changed the array's state by then; `valid()` is flow
control only, so a wrong program is accepted and faulted when it reaches the head (`include/cp/unit.hpp:39-41`). Spike
exits 1 as the instruction's `execute` returns, gem5 as it commits (`include/cp/unit.hpp:56-61`, `src/cp.cc:459-466`).
A wait nothing can end on Spike reports `cp: <instruction> waits, and nothing in its unit moves any more`
(`src/cp.cc:233-248`); for example a second `vmatprep` of a held operand.

### Slots and ports

- The MXU `issue` width is `SLOTS` (or `tpu_mxu_issue_slots`), shared by the arrays: `vmatprep`, `vmatpush` and `vmatmul`
  spend one each; `vpop` does not.
- Each array takes in a cycle one weights' instruction, one inputs' instruction and one `vpop` (`weight_issue`,
  `input_issue`, `pop_issue`); a `vpop` with `[3]` spends the next array's `pop_issue` too.
- The `pop` width is the queue size, shared by all arrays: rows popped a cycle.
- The `input` width, widest word times the arrays, is shared by the arrays' lines (`:140-146`, `:299`); each line takes one
  word a cycle.
- `insns()` is `2W` deep and takes `W = SLOTS + arrays` a cycle, the most that can be carried out in one (`:140`), so
  acceptance does not depend on the CPU's issue width beyond W (`tests/tpuv3/run.sh:144`).

### Latency, nothing ahead

A `vmatmul` carried out at c puts its rows in the queue at c + 1; word k enters the line at c + 1 + k and is visible in
both output queues from c + k + D + 2 (D = the line's `delay`). At 4 lanes: v3 (D 7, a row a cycle) pops 4 rows at c + 12,
that is 13 cycles after the pop's issue in `tests/tpuv3/mxu.S`; v6e (D 15, two rows a word) pops 4 rows (two words) at
c + 18 (`tests/tpuv3/run.sh:51-54`, `tests/tpuv6e/run.sh:64-67`). At 128 lanes D is 255 (v3) and the first pop commits 261
cycles after its issue (`tests/tpuv3/run.sh:73`).

### Counters

Group `cp`: `cp.<UNIT>.rows`, `.rows_in_flight`, `.active_cycles`, with `<UNIT>` `TPUV3_MXU` or `TPUV6E_MXU`, and the commit
counts `cp.committed.vmatprep`, `vmatpush`, `vmatmul`, `vpop` (`include/cp/instance.hpp:205-266`, `docs/design/ENGINE.md`
§6; gem5 `src/cpu/minor/coprocessor_model.cc:44-91`).

| counter | capacity | counts |
|---|---|---|
| `rows` | `(WORD_A_CYCLE ? 2 : 1) x arrays` | rows entering the lines, a word counted as at most 2 (`:146`, `:304`) |
| `rows_in_flight` | none | rows in the lines, summed over cycles; each adds `delay` |
| `active_cycles` | none | cycles some line holds a row |

Rows over capacity is the number of cycles the lines took entries, whatever the format. Pinned:

| run | rows / rows_in_flight / active_cycles |
|---|---|
| v3 `mxu.S`, 4 lanes | 8 / 56 / 14 (`tests/tpuv3/run.sh:54`) |
| v3 `mxu_int8.S`, queues of 16 | 16 / 112 / 22 (`:68`) |
| v6e `mxu.S` | 8 / 120 / 18 (`tests/tpuv6e/run.sh:67`) |
| v6e `mxu_int8.S`, `int8_macs` 2 and 1 | 8 / 240 / 18 and 16 / 240 / 22 (`:74`, `:79`) |
| v6e `mxu_arrays.S`, 2 arrays | 16 / 240 (`:107`) |

The list and order are pinned by `tests/tpuv3/ports.cc:43-45` and `tests/tpuv6e/ports.cc:43-45`.

`trace_queues` prints `, array i` (several arrays only), `, input queue N` and the output queue or `, output queues L and U`,
each the rows held, visible or not, as the instruction entered `insns()` (`:181-197`).

## 2. Why it is built this way

- **Every instruction is carried out whole at the head, in program order**, and waits there, blocking those behind it,
  until its slots, rows and room allow. A `vmatmul` and a `vpop` put and take all their rows in one cycle.
- **The checks live at the head**, as above.
- **Output queues take a word whole**: a word of two rows enters both halves' queues only if both have room for both
  rows, so a `vmatmul`'s rows never split across a stall (`Queue::available()`).
- **Values are made as the rows enter**: a `vmatmul`'s rows' outputs are computed when its rows are pushed into the input queue
  (`mxu.hpp:675`), a latch before the `vmatmul`'s rows (`mxu.hpp:667-669`).
- **The line stops only while its finished head cannot move** (`Pipeline`, `include/cp/pipeline.hpp:15-17`, `:129-152`).
