# Unit Xlu, and what the TPU model shares: machine.hpp, tpu.cc, cp_trace

`examples/tpu/xlu.hpp` (`tpu::Xlu`) is the cross-lane unit: it moves a tile across the lanes or folds it over them. It
is timed as a black box: only how many elements go in and come out is timed. `examples/tpu/machine.hpp` holds the
fault-text helper the TPU units share; `examples/tpu/tpu.cc` assembles the units into a model. The framework's exact
semantics are in `docs/design/ENGINE.md` (§2 timing, §3 per-cycle order and visibility, §4 blocks, §5 functional host,
§6 statistics, §7 trace). Every rule cites the code (`path:line`) and, where a test pins a number, the test.

## 1. Structure

```
 issue ─► insns() Queue<Insn> (2W, W pushes a cycle)   in order; only the head works; a start spends 1 of issue_
              │ push / push_reduce (vl elements, once input_ has room for all)      │ xlu_pop
              ▼                                                                     │
        input_  Queue<Element>  (tpu_xlu_input_entries)                             │
              │ the head's group of gcd(vl, rate) elements, one group a cycle (rate: tpu_xlu_bytes_per_cycle; a fold's tpu_xlu_fold_elements_per_cycle)
              ▼                                                                     │
        buffer_ Queue<Elements> (65535)      stages_, moves_, exchanges_, exchanges16_  Pipeline<Group>
              │                              (the kind's latency, 1): the group, as it enters buffer_; once a push's first
              │                              group is past them, the push's elements are counted in passed_
              │ make(): a closed tile all in buffer_, with room for its slots in output_
              │ transform() on the functional host
              ▼
        made_       one Result: slot i leaves once passed_ covers element i (past the elements, the last)
              ▼
        output_    Queue<Column>  (65535)  ── each pop takes its vl slots at once into vd
```

Plain members: `box_` (the tile: kind, fold, operation, element and pattern-entry counts, the patterns), `pop_` (the
started head pop), `left_` (result slots no pop has taken), `pattern_` and
`pattern_width_` (the set pattern), `made_` (the result whose slots are leaving), `staged_` (elements in
the stages), `passed_` (of the pushes past them, not yet out) (`xlu.hpp`). Blocks are sized in
`configure` (`xlu.hpp`); the unit's state is all plain data, so the framework's copy and restore apply
(ENGINE §2.1).

Order inside `cycle()` (`xlu.hpp`):
1. the groups past their stages leave their lines, and a push whose first group does is counted in `passed_`;
2. one group from the head of `input_` enters `buffer_` and its kind's line, when that line may take it;
3. the oldest closed tile's result is made when it can be, and its slots whose pushes have passed enter `output_`;
4. the head of `insns()` is stepped, and each completed one leaves, until the head waits or `issue_` is used up;
5. `elements_in_flight_.add(staged_)`.

A push passes its line once its first group has, taken in the cycle it is visible unless a push that entered before it is still in
another line: the pushes pass in order. `buffer_` holds the most one result does, 65535 (`MAX_SLOTS`, `xlu.hpp`), and a result
is made only when `output_` has room for all of it.

## 2. Each instruction's path

Everything is in program order: only the head of `insns()` works, and a pop at the head holds up what is behind it
(`xlu.hpp`). Fields are checked first, for every head instruction (`xlu.hpp`).

- **`xlu_push`** (field `rs1`, bits 19:15: `[4:3]` shuffle before, `[2]` exchange, `[1:0]` shuffle after;
  `[4:3] = 3` loads the "after" pattern, `xlu.hpp`) and **`xlu_push_reduce`** (field `[2:0]` = fold: 0 max, 1 sum,
  2 min, 3 argmax, 4 argmin; `[3]` its unit, xlu0 or xlu1, on a machine of numbered units; `[4]` closes its tile, as
  `rd[4]` does an `xlu_push`'s, so the next fold can be pushed while this one's result waits in `output_`):
  - A push that never fits the tile is a `fail()`: a tile of another kind or fold width, or more than 65535 elements
    held (`fits`, `xlu.hpp`).
  - Otherwise it waits at the head while `input_.available() < vl`, then spends 1 of `issue_`
    (`xlu.hpp`).
  - It leaves a result popped in part as it is: the next pops take the rest before any new tile, as those of the v6e's
    transpose FIFO, which only an explicit clear empties. A tile whose result finds no room in `output_` waits in
    `buffer_` until the pops make it.
  - It updates `box_`, records pattern entries, pushes `vl` `Element` rows into `input_` (filled from `rs2` on the
    functional host) and completes in the same cycle (`xlu.hpp`). Issued at t, the head works at t + 1, so the
    rows are in `input_` from t + 2.
  - The first push of a tile decides whether the tile goes through `moves_` (not a fold, no exchange bit) or a fold's or
    an exchange's line
    (`xlu.hpp`). The tile's last push decides the operation applied (`xlu.hpp`).
- **`xlu_push` with `[4:3] = 3`** loads the "after" pattern: it spends 1 `issue_`, adds `vl` to `box_.after_entries`,
  reads the pattern from `rs2` on the functional host, and completes. No room in `input_` is needed
  (`xlu.hpp`).
- **`xlu_set_pattern`** spends 1 `issue_`, records `pattern_width_` = `vl`, loads the lane numbers from `rs2` on the
  functional host, and completes (`xlu.hpp`). Each non-fold push after it takes it, so a set between
  pushes of one tile changes the later ones (`xlu.hpp`).
- **`xlu_pop`** (`xlu.hpp`):
  - A pop starts only when `issue_` has room, and then spends 1; a started pop needs no more. It is a first pop when
    `left_` is 0: `pushed = box_.elements` and `out = pushed`, or `vpu_num_lanes` for an exchange
    (`xlu.hpp`).
  - A first pop of a shuffle needs, for each ARBITRARY shuffle, one pattern entry per column: `before_entries ==
    pushed` and `after_entries == out`. If not, `fail(in, why, 201)`: `XLU ERROR: the pre stage walks N columns but
    lane 0 carries M pattern entries (SIMM5 S)` (`post` for the after stage; `xlu.hpp`). The entries are plain
    counts, so this fault occurs on both hosts. It does not spend `issue_`.
  - At the start the pop updates `left_` and `box_`
    (`xlu.hpp`).
  - The latency is each push's own, as libtpu's of an XLU op to its pop (123 cycles for a transpose of 32-bit elements,
    97 of 16-bit, on a v6e): slot i of the result may be popped once the push of element i has passed the stages and
    the tile is closed and all in `buffer_`. So the first pop of a transpose of 128 rows pushed 8 every 4 cycles does
    not wait for the last push's latency.
  - Every pop then waits until its `vl` slots are all in `output_`, takes them at once (writing `vd` on the functional
    host, at element width 8, 16 or 32) and completes (`xlu.hpp`): one cycle, the latency libtpu gives a v6e XLU's
    result pop. The output passes `tpu_xlu_bytes_per_cycle` bytes a cycle (`out_bytes_`: what the pops took that it has
    not passed yet), and a pop starts taking only in a cycle that has some of them left: the pop after one of eight
    32-bit elements takes its own 4 cycles later at 1024 bytes a cycle, libtpu's spacing of two result pops of one XLU,
    and the core goes on meanwhile. Once the line is idle and `output_`
    holds fewer than `vl` slots, nothing can add any: `fail`, exit 1,
    `tpu: xlu pop: <vl> elements asked, <output_.size()> left` (`xlu.hpp`). The count includes slots not yet
    visible.

Timing of a pop that is already started: if the first element of the push of its last slot enters `buffer_` in cycle e and
the tile's last element in cycle f, that slot enters `output_` at max(e + L, f + 1) (L = the line's latency) and the pop
completes the cycle after (this follows from `xlu.hpp` and
`include/cp/pipeline.hpp`). Tests that pin it, with a push of 2 followed by its pop, L = 3, one element a
cycle in and out (`tpu_xlu_bytes_per_cycle: 512` on 128 lanes): the pop commits 5 cycles after its issue; with
`tpu_xlu_bytes_per_cycle: 1024` (two 32-bit elements) 5; with `tpu_xlu_move_latency_cycles: 6` for a move 8, an exchange 5 (`tests/tpu/run.sh`). With `tpu_xlu_issue_width: 2` the pop is issued in the
push's cycle, with the input queue still 0, and commits 6 after its own issue (`tests/tpu/run.sh`).

The push after a pop waits at the head until the pop ends (4 cycles in `tests/tpu/run.sh`); pops behind a pop
wait in `insns()` and complete from what is left (`tests/tpu/run.sh`).

### Faults and refusals

All are `fail()` calls made as the instruction reaches the head. A `fail` ends the instruction as a wrong program: the
text is printed and the process exits with the code when it commits on gem5, or when its execute returns on the
functional host (`src/cp.cc`).

| case | where | text | exit |
|---|---|---|---|
| fold above 4 | `check_fields()` | `tpu: xlu push_reduce: fold %u, which is none of max (0), sum (1), min (2), argmax (3), argmin (4)` (`xlu.hpp`) | 1 |
| fold of a width it lacks (not f32; bf16 only for max and min) | `check_fields()` | `tpu: xlu push_reduce: fold %u of %u-bit elements; every fold takes f32, max and min also bf16` (`xlu.hpp`; `tests/tpu/functional/run.sh`) | 1 |
| `xlu_set_pattern` not 32-bit | `check_fields()` | `tpu: xlu set_pattern: lane numbers are words of 32 bits, not of %u` (`xlu.hpp`) | 1 |
| tile of another kind | `check_fit()` | `tpu: xlu push: a tile of one kind takes a push of another (fold %u, or another width)` (`xlu.hpp`) | 1 |
| more than 65535 elements held | `check_fit()` | `tpu: xlu push: %llu elements held, and a result holds at most 65535; a pop must take them first` (`xlu.hpp`) | 1 |
| pattern entries missing | `check_pattern()` | `XLU ERROR: the pre stage walks ...` (`xlu.hpp`; `tests/tpu/functional/run.sh`) | 201 |
| pop of more than is left | started pop, line idle | `tpu: xlu pop: 8 elements asked, 3 left` (`xlu.hpp`; `tests/tpu/functional/run.sh`) | 1 |

A wait that can never end is reported by the functional host's stall check as `cp: <name> waits, and nothing in its unit
moves any more: ...`, exit 1 (`src/cp.cc`).

### What it computes (functional host only)

- **Move or exchange** (`transform`, `xlu.hpp`): the tile is shuffled by the "before" field, optionally
  exchanged, and shuffled by the "after" field. `BYPASS` keeps each lane's row, `REPLICATE` makes every lane read lane
  0, `ARBITRARY` reads the lane the pattern names, and a missing entry reads 0 (`xlu.hpp`). The exchange makes
  column k lane k's row, and only as many lanes as the tile has columns receive anything (`xlu.hpp`).
- **Fold** (`xlu.hpp`): each of the `out` slots is the max, sum, min, argmax or argmin of that element over the
  lanes, in lane order; a NaN wins max, min and sum, and argmax / argmin keep the first lane that holds the result.
  Every lane of the slot holds the value; bf16 folds widen to f32 and narrow back. `maximum` and `minimum` give a NaN
  when either side is one and order -0 below +0 (`xlu.hpp`).
- `examples/tpu/README.md` ("What it computes", "Folding across the lanes") tabulates the results.

### Keys (`xlu.hpp`)

Every key but the conflict cycles is required: a machine description that leaves one out is refused at `configure` ("is required"), through
`examples::required` (`examples/required.hpp`). `tpu_xlu_units` is read only on a numbered unit.

| key | accepted | meaning |
|---|---|---|
| `tpu_xlu_fold_latency_cycles` | 1 to `UINT32_MAX` | `stages_` depth |
| `tpu_xlu_move_latency_cycles` | 1 to `UINT32_MAX` | `moves_` depth |
| `tpu_xlu_exchange_32bit_latency_cycles` | 1 to `UINT32_MAX` | `exchanges_` depth, an exchange of 32-bit elements |
| `tpu_xlu_exchange_16bit_latency_cycles` | 1 to `UINT32_MAX` | `exchanges16_` depth, an exchange of 16-bit elements |
| `tpu_xlu_input_entries` | 1 to `UINT32_MAX` | `input_` capacity |
| `tpu_xlu_output_entries` | `vpu_num_lanes` to 65535 | `output_` capacity, in slots |
| `vpu_num_lanes` | 1 to 65535 | result slots of an exchange |
| `tpu_xlu_bytes_per_cycle` | at least `vpu_num_lanes x 4`, one 32-bit element | rate = `bytes / (vpu_num_lanes * bits / 8)` elements a cycle, into the stages and out to the pops; group size is `gcd(vl, rate)` |
| `tpu_xlu_fold_elements_per_cycle` (`.f32`, `.bf16`) | 1 to that rate | elements of a fold into the stages a cycle; a fold's group is `gcd(vl, it)` |
| `tpu_xlu0_conflict_cycles`, `tpu_xlu1_conflict_cycles` (`.<before>_<after>` over `fold`, `move`, `exchange32`, `exchange16`) | optional, all twelve or none; numbered units only | cycles from the last group into one line to the first into another; unstated, a line takes elements once the others are empty |
| `tpu_xlu_issue_width` | at least 1 | width of `issue_`, and `insns()` is 2W deep taking W a cycle |
| `tpu_xlu_units` | 2 | numbered units only (libtpuv6e.so), unread on the single-XLU models: a `ParamError` at `configure` unless it is the model's `Xlu::UNITS`, 2 |

A refused value is a `cp::ParamError` thrown by `configure` (`src/cp.cc`), which stops the run before anything is
issued.

### Statistics

`XLU` has two counters, printed `cp.<unit>.<name>` (ENGINE §6):

- `bytes_in`, capacity `tpu_xlu_bytes_per_cycle`: the bytes of the elements entering the stages, counted as a group enters
  (`xlu.hpp`);
- `elements_in_flight`, capacity 0 (a plain count): elements in the stages, summed over cycles (`xlu.hpp`).
  An element is counted for L cycles.

A push of 5 32-bit elements on 4 lanes through 3 stages reads 80 and 15 (`tests/tpu/ports.cc`). `tests/stats/run.sh` lists them; the
names are `TPUV3_XLU` and `TPUV6E_XLU` and `TPUV6E_XLU1` on those machines, pinned at `tests/tpuv3/ports.cc` and
`tests/tpuv6e/ports.cc`. `issue_` limits starts a cycle; no queue, port or pipeline is a statistic.

### Behaviour worth knowing

- A refusal that no later instruction can cure is a fault at the head, not a hang: on gem5 the process prints the text
  and exits as the instruction commits (`src/cp.cc`).
- Plain-state copies: a squashed push leaves every statistic as a run without it (ENGINE §2.1).
- `buffer_` and `output_` hold one vector per element or slot, up to 65535 each, and gem5 copies the model at every issue
  (`include/cp/instance.hpp`). This matters only near the 65535 limits (a cost hypothesis, not measured).

## 3. machine.hpp, tpu.cc and the trace

- `examples/tpu/machine.hpp` holds `tpu::message(format, ...)`: the text of a fault as `fail()` would print it, with the
  prefix `tpu: ` (`machine.hpp`). Sfu, Xlu, Misc and the MXU use it for their refusals.
- `examples/tpu/tpu.cc` builds one `cp::Model` named `tpu` of three units, `SFU`, `MISC` and `XLU`, and registers it
  (`tpu.cc`). tpuv3 and tpuv6e assemble their own with names prefixed `TPUV3_` and `TPUV6E_`
  (`examples/tpuv3/tpuv3.cc`, `examples/tpuv6e/tpuv6e.cc`); tpuv6e has two numbered XLUs, `TPUV6E_XLU` and `TPUV6E_XLU1`.
- **The trace** (ENGINE §7) is in the framework. `cp_trace: 1` makes `Model::issue` print
  `[cp] issue <name>: the first` or `<N> cycles after the last issue, <M> in flight`, then the owning unit's
  `trace_queues` fragment (`src/cp.cc`). `Model::commit` prints
  `[cp] commit <name>: <N> cycles after its issue` (`src/cp.cc`) and prints nothing while a squash
  replays commits (`src/cp.cc`, `include/cp/instance.hpp`). The functional host's `execute` never prints.
- Xlu's fragment is `, input queue <input_.size()>, output queue <buffer_.size()>` (`xlu.hpp`). At gem5's issue
  in t these are the sizes after `tick(t)` (`include/cp/model.hpp`). Sfu prints a fragment for `sfu_push` and
  `sfu_pop`; Misc, which keeps the default, prints none.
