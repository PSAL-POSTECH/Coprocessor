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
              │ the head's group of gcd(vl, tpu_xlu_elements_per_cycle) elements, one group a cycle
              ▼                                                                     │
        stages_ Pipeline<Group> (tpu_xlu_fold_latency_cycles, 1)   a fold's / exchange's tile
        moves_  Pipeline<Group> (tpu_xlu_move_latency_cycles, 1)   a move's tile (the tile's first push decides)
              │ taken the cycle they are visible
              ▼                                                                     │
        buffer_ Queue<Elements> (65535)  ◄── the first pop takes the whole tile (box_.elements) at once
              │ transform() on the functional host: one Result of `out` slots
              ▼
        pipeline_   Pipeline<Result> (1, 1)
              ▼
        output_    Queue<Column>  (65535)  ── each pop takes exactly vl slots into vd
```

Plain members: `box_` (the tile: kind, fold, operation, element and pattern-entry counts, the patterns), `pop_` (the
started head pop), `left_` (result slots no pop has taken), `keep_` (a move's leftover survives a push), `pattern_` and
`pattern_width_` (the set pattern), `staged_` (elements in the stages) (`xlu.hpp:649-667`). Blocks are sized in
`configure` (`xlu.hpp:149-159`); the unit's state is all plain data, so the framework's copy and restore apply
(ENGINE §2.1).

Order inside `cycle()` (`xlu.hpp:175-218`):
1. `pipeline_`'s finished result enters `output_`, one slot per entry of the result;
2. each of `stages_` and `moves_` hands its finished group to `buffer_`;
3. one group from the head of `input_` enters its line (`moves_` if the element is a move's, else `stages_`);
4. the head of `insns()` is stepped, and each completed one leaves, until the head waits or `issue_` is used up;
5. `elements_in_flight_.add(staged_)`.

Neither pipeline stalls: a finished group is taken in the cycle it is visible and `buffer_` and `output_` are sized to
the most one result holds, 65535 (`MAX_SLOTS`, `xlu.hpp:641`).

## 2. Each instruction's path

Everything is in program order: only the head of `insns()` works, and a pop at the head holds up what is behind it
(`xlu.hpp:214-216`). Fields are checked first, for every head instruction (`xlu.hpp:253-256`).

- **`xlu_push`** (field `rs1`, bits 19:15: `[4:3]` shuffle before, `[2]` exchange, `[1:0]` shuffle after;
  `[4:3] = 3` loads the "after" pattern, `xlu.hpp:242-244`) and **`xlu_push_reduce`** (field = fold: 0 max, 1 sum, 2
  min, 3 argmax, 4 argmin):
  - A push that never fits the tile is a `fail()`: a tile of another kind or fold width, or more than 65535 elements
    held (`fits`, `xlu.hpp:299-311`).
  - Otherwise it waits at the head while `input_.available() < vl`, then spends 1 of `issue_`
    (`xlu.hpp:341`).
  - If a fold's or an exchange's result is left over (`left_ && !keep_`), the push drops it: it pops every visible
    `output_` row (`xlu.hpp:344-349`). A move's leftover stays, and the next pop takes it before any new tile.
  - It updates `box_`, records pattern entries, pushes `vl` `Element` rows into `input_` (filled from `rs2` on the
    functional host) and completes in the same cycle (`xlu.hpp:350-388`). Issued at t, the head works at t + 1, so the
    rows are in `input_` from t + 2.
  - The first push of a tile decides whether the tile goes through `moves_` (not a fold, no exchange bit) or `stages_`
    (`xlu.hpp:350-352`, `200`). The tile's last push decides the operation applied (`xlu.hpp:357-359`, `525`).
- **`xlu_push` with `[4:3] = 3`** loads the "after" pattern: it spends 1 `issue_`, adds `vl` to `box_.after_entries`,
  reads the pattern from `rs2` on the functional host, and completes. No room in `input_` is needed
  (`xlu.hpp:319-335`).
- **`xlu_set_pattern`** spends 1 `issue_`, records `pattern_width_` = `vl`, loads the lane numbers from `rs2` on the
  functional host, and completes (`xlu.hpp:263-269`, `394-405`). Each non-fold push after it takes it, so a set between
  pushes of one tile changes the later ones (`xlu.hpp:361-373`).
- **`xlu_pop`** (`xlu.hpp:410-494`):
  - A pop starts only when `issue_` has room, and then spends 1; a started pop needs no more. It is a first pop when
    `left_` is 0: `pushed = box_.elements` and `out = pushed`, or `vpu_num_lanes` for an exchange
    (`xlu.hpp:246-248`, `411-437`).
  - A first pop of a shuffle needs, for each ARBITRARY shuffle, one pattern entry per column: `before_entries ==
    pushed` and `after_entries == out`. If not, `fail(in, why, 201)`: `XLU ERROR: the pre stage walks N columns but
    lane 0 carries M pattern entries (SIMM5 S)` (`post` for the after stage; `xlu.hpp:587-604`). The entries are plain
    counts, so this fault occurs on both hosts. It does not spend `issue_`.
  - At the start the pop updates `left_`, `keep_` (a move keeps, a fold or exchange does not) and `box_`
    (`xlu.hpp:427-436`).
  - A first pop with `pushed > 0` waits until `buffer_.length() >= pushed`, takes the whole tile, computes the result
    on the functional host and pushes one `Result{out}` into `pipeline_` (`xlu.hpp:439-457`).
  - Every pop then waits for `pipeline_.idle()` and `output_.length() >= vl`, takes `vl` slots (writing `vd` on the
    functional host, at element width 8, 16 or 32) and completes (`xlu.hpp:459-493`). Once the line is idle and `output_`
    holds fewer than `vl` slots, nothing can add any: `fail`, exit 1,
    `tpu: xlu pop: <vl> elements asked, <output_.size()> left` (`xlu.hpp:459-464`). The count includes slots not yet
    visible.

Timing of a first pop that is already started when its tile completes: if the last group enters the stages in cycle e,
the tile is visible in `buffer_` from e + L + 1 (L = the pipeline's latency), the pop takes it that cycle, and its
slots are poppable and the pop complete at e + L + 3 (this follows from `xlu.hpp:175-212`, `439-494` and
`include/cp/pipeline.hpp:15-17`). Tests that pin it, with a push of 2 followed by its pop, L = 3, one element a
cycle: the pop commits 8 cycles after its issue; with `tpu_xlu_elements_per_cycle: 2` 7; with `tpu_xlu_move_latency_cycles: 6`
for a move 11, an exchange 8 (`tests/tpu/run.sh:117-143`). With `tpu_xlu_issue_width: 2` the pop is issued in the
push's cycle, with the input queue still 0, and commits 9 after its own issue (`tests/tpu/run.sh:126-129`).

The push after a pop waits at the head until the pop ends (7 cycles in `tests/tpu/run.sh:145-152`); pops behind a pop
wait in `insns()` and complete from what is left (`tests/tpu/run.sh:154-160`).

### Faults and refusals

All are `fail()` calls made as the instruction reaches the head. A `fail` ends the instruction as a wrong program: the
text is printed and the process exits with the code when it commits on gem5, or when its execute returns on the
functional host (`src/cp.cc:275-278`, `450-466`).

| case | where | text | exit |
|---|---|---|---|
| fold above 4 | `check_fields()` | `tpu: xlu push_reduce: fold %u, which is none of max (0), sum (1), min (2), argmax (3), argmin (4)` (`xlu.hpp:284-288`) | 1 |
| fold of a width it lacks (not f32; bf16 only for max and min) | `check_fields()` | `tpu: xlu push_reduce: fold %u of %u-bit elements; every fold takes f32, max and min also bf16` (`xlu.hpp:289-293`; `tests/tpu/functional/run.sh:165`) | 1 |
| `xlu_set_pattern` not 32-bit | `check_fields()` | `tpu: xlu set_pattern: lane numbers are words of 32 bits, not of %u` (`xlu.hpp:278-280`) | 1 |
| tile of another kind | `check_fit()` | `tpu: xlu push: a tile of one kind takes a push of another (fold %u, or another width)` (`xlu.hpp:302-305`) | 1 |
| more than 65535 elements held | `check_fit()` | `tpu: xlu push: %llu elements held, and a result holds at most 65535; a pop must take them first` (`xlu.hpp:306-309`) | 1 |
| pattern entries missing | `check_pattern()` | `XLU ERROR: the pre stage walks ...` (`xlu.hpp:419-423`, `587-604`; `tests/tpu/functional/run.sh:163`) | 201 |
| pop of more than is left | started pop, line idle | `tpu: xlu pop: 8 elements asked, 3 left` (`xlu.hpp:459-464`; `tests/tpu/functional/run.sh:164`) | 1 |

A wait that can never end is reported by the functional host's stall check as `cp: <name> waits, and nothing in its unit
moves any more: ...`, exit 1 (`src/cp.cc:233-248`).

### What it computes (functional host only)

- **Move or exchange** (`transform`, `xlu.hpp:567-582`): the tile is shuffled by the "before" field, optionally
  exchanged, and shuffled by the "after" field. `BYPASS` keeps each lane's row, `REPLICATE` makes every lane read lane
  0, `ARBITRARY` reads the lane the pattern names, and a missing entry reads 0 (`xlu.hpp:608-625`). The exchange makes
  column k lane k's row, and only as many lanes as the tile has columns receive anything (`xlu.hpp:628-637`).
- **Fold** (`xlu.hpp:534-565`): each of the `out` slots is the max, sum, min, argmax or argmin of that element over the
  lanes, in lane order; a NaN wins max, min and sum, and argmax / argmin keep the first lane that holds the result.
  Every lane of the slot holds the value; bf16 folds widen to f32 and narrow back. `maximum` and `minimum` give a NaN
  when either side is one and order -0 below +0 (`xlu.hpp:30-52`).
- `examples/tpu/README.md` ("What it computes", "Folding across the lanes") tabulates the results.

### Keys (`xlu.hpp:113-160`, `639-647`)

| key | default | accepted | meaning |
|---|---|---|---|
| `tpu_xlu_fold_latency_cycles` | 10, a placeholder (`xlu.hpp:8-9`) | 1 to `UINT32_MAX` | `stages_` depth |
| `tpu_xlu_move_latency_cycles` | `tpu_xlu_fold_latency_cycles` | 1 to `UINT32_MAX` | `moves_` depth |
| `tpu_xlu_input_entries` | 256 | 1 to `UINT32_MAX` | `input_` capacity |
| `vpu_num_lanes` | 128 | 1 to 65535 | result slots of an exchange |
| `tpu_xlu_elements_per_cycle` | 1 | 1 to `tpu_xlu_input_entries` | width of `elements`; group size is `gcd(vl, width)` |
| `tpu_xlu_issue_width` | 1 | at least 1 | width of `issue_`, and `insns()` is 2W deep taking W a cycle (`xlu.hpp:151`) |

A refused value is a `cp::ParamError` thrown by `configure` (`src/cp.cc:48-49`), which stops the run before anything is
issued.

### Statistics

`XLU` has two counters, printed `cp.<unit>.<name>` (ENGINE §6):

- `elements`, capacity `tpu_xlu_elements_per_cycle`: elements entering the stages, counted as a group enters
  (`xlu.hpp:206`, `649`);
- `elements_in_flight`, capacity 0 (a plain count): elements in the stages, summed over cycles (`xlu.hpp:217`, `650`).
  An element is counted for L cycles.

A push of 5 through 3 stages reads 5 and 15 (`tests/tpu/ports.cc:205-212`). `tests/stats/run.sh:48` lists them; the
names are `TPUV3_XLU` and `TPUV6E_XLU` on those machines, pinned at `tests/tpuv3/ports.cc:41-42` and
`tests/tpuv6e/ports.cc:41-42`. `issue_` limits starts a cycle; no queue, port or pipeline is a statistic.

### Behaviour worth knowing

- A refusal that no later instruction can cure is a fault at the head, not a hang: on gem5 the process prints the text
  and exits as the instruction commits (`src/cp.cc:354-358`).
- Plain-state copies: a squashed push leaves every statistic as a run without it (ENGINE §2.1).
- `buffer_` and `output_` hold one vector per element or slot, up to 65535 each, and gem5 copies the model at every issue
  (`include/cp/instance.hpp:76`). This matters only near the 65535 limits (a cost hypothesis, not measured).

## 3. machine.hpp, tpu.cc and the trace

- `examples/tpu/machine.hpp` holds `tpu::message(format, ...)`: the text of a fault as `fail()` would print it, with the
  prefix `tpu: ` (`machine.hpp:13-21`). Sfu, Xlu, Misc and the arrays use it for their refusals.
- `examples/tpu/tpu.cc` builds one `cp::Model` named `tpu` of five units, `SFU`, `MISC`, `SYSTOLIC`, `XLU` and `MSA`,
  and registers it (`tpu.cc:14-28`). tpuv3 and tpuv6e assemble their own with names prefixed `TPUV3_` and `TPUV6E_`
  (`examples/tpuv3/tpuv3.cc:31-33`, `examples/tpuv6e/tpuv6e.cc:30-32`).
- **The trace** (ENGINE §7) is in the framework. `cp_trace: 1` makes `Model::issue` print
  `[cp] issue <name>: the first` or `<N> cycles after the last issue, <M> in flight`, then the owning unit's
  `trace_queues` fragment (`src/cp.cc:319`, `347-349`, `473-489`). `Model::commit` prints
  `[cp] commit <name>: <N> cycles after its issue` (`src/cp.cc:354-357`, `491-500`) and prints nothing while a squash
  replays commits (`src/cp.cc:494`, `include/cp/instance.hpp:98-105`). The functional host's `execute` never prints.
- Xlu's fragment is `, input queue <input_.size()>, output queue <buffer_.size()>` (`xlu.hpp:221-225`). At gem5's issue
  in t these are the sizes after `tick(t)` (`include/cp/model.hpp:43`). Sfu prints a fragment for `sfu_push` and
  `sfu_pop`; Misc, which keeps the default, prints none.
