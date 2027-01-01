# Units Sfu, Misc and Dma

`examples/tpu/sfu.hpp` (`tpu::Sfu`), `examples/tpu/misc.hpp` (`tpu::Misc`) and `examples/tpu/dma.hpp` (`tpu::Dma`, a
value-only helper that Misc owns). All three are written on the framework in `include/cp/*.hpp` and `src/cp.cc`: a
unit is a `cp::Unit` whose `cycle()` works the head of `insns()`; its waits are `Queue`, `Pipeline` and `Port`
blocks; `complete()` ends an instruction and `fail()` ends a wrong one.

Every rule below cites the code that implements it (`path:line`) and, where a test pins a number, the test. The framework's exact semantics are in `docs/design/ENGINE.md` (§2 timing, §3 per-cycle order and visibility, §4 blocks, §5 functional host, §6 statistics, §7 trace).

## 0. Framework rules these units rely on

- **Clock.** In one cycle the simulator calls `tick`, then `ready`, then `commit`, then `can_accept` and `issue`
  (`include/cp/model.hpp:43`). gem5 makes these calls once a cycle: `tick` (`execute.cc:603` on branch `cp-abi14`),
  the result-ready check (`execute.cc:630`), `commit` (`execute.cc:1246`), `can_accept` (`execute.cc:821`) and
  `issue` (`execute.cc:831`). A squash restores the model from a copy (`execute.cc:664`, `include/cp/instance.hpp:80`).
  The functional host calls `Model::execute`, which ticks until the unit accepts, enters the instruction, and ticks
  until it completes (`src/cp.cc:323-337`).
- **Tick order.** `Model::tick` runs every unit's `cycle()`, then every block's `cycle()` (`src/cp.cc:361-369`), so a
  `Pipeline` row pushed in cycle t is at its head from t + latency (`include/cp/pipeline.hpp:15-17`).
- **Queue visibility.** A row pushed in t is visible from t + 1; a slot a pop frees in t is free from t + 1
  (`include/cp/queue.hpp:16-19`). `available()` is the free slots and the pushes left this cycle (`queue.hpp:87-91`).
- **`insns()`.** The framework gives every unit `insns()` with capacity 2 and one push a cycle
  (`src/cp.cc:253`); a unit may reconfigure it. `can_accept` is `valid()` (default true) and `!insns().full()`
  (`src/cp.cc:339-343`). An instruction enters `insns()` at issue in cycle t and is first visible to `cycle()` in
  t + 1.
- **Completion and faults.** `complete(insn)` makes `ready(id)` true from that cycle (`src/cp.cc:270-273`). `fail(insn,
  why, code)` records the fault and completes the instruction (`src/cp.cc:275-278`); the process prints `why` and
  exits with `code` when the instruction retires: at gem5's commit (`src/cp.cc:354-358`, `450-466`) or when the
  functional host's `execute` returns (`src/cp.cc:331`). A squashed instruction never commits, so it never exits.
- **Counters.** A `cp::Counter` is a statistic `<unit>.<name>`; capacity > 0 marks a unit that does at most that many
  a cycle, 0 a plain count (`include/cp/counter.hpp:10-11`). gem5 prints it as `cp.<unit>.<name>`
  (`coprocessor_model.cc:44-109`). The tpu example names its units `SFU` and `MISC` (`examples/tpu/tpu.cc:17-18`);
  tpuv3 and tpuv6e name them `TPUV3_SFU`, `TPUV3_MISC` and `TPUV6E_SFU`, `TPUV6E_MISC`
  (`examples/tpuv3/tpuv3.cc:30-31`, `examples/tpuv6e/tpuv6e.cc:29-30`).
- **Stall check.** On the functional host a tick that moves nothing in the instruction's unit ends the run
  (`src/cp.cc:233-248`). Queue pushes and pops, pipeline aging and `Port` use count as motion
  (`queue.hpp:107-111`, `pipeline.hpp:141-153`, `src/cp.cc:195-209`), so a unit that waits only on its blocks is
  never judged stuck while they drain.
- **Trace.** With `cp_trace: 1` every issue prints `[cp] issue <name>: ...` and the unit's `trace_queues` adds a
  fragment (`src/cp.cc:473-489`).

## 1. Sfu

The special-function unit is the v6e's EUP: two instructions, `sfu_push` and `sfu_pop` (`sfu.hpp:55-57`), and one
pipeline that takes one register a cycle. Every transcendental is a push of `f(vs2)` and a pop of the result; no
instruction of the unit writes `vd` but the pop. The unit is input queue, EUP pipeline, output queue, pop.

### Blocks

| block | kind | sized by | role |
|---|---|---|---|
| `insns()` | `Queue<Insn>` | capacity 2W, W pushes a cycle, W = `tpu_sfu_issue_width` | W instructions accepted a cycle |
| `instructions` | `Counter`, capacity W | -- | counted when an instruction leaves `insns()` (`sfu.hpp:108`) |
| `eup_input` | `Queue<Register>` | `tpu_sfu_queue_registers` (16) | registers `sfu_push` has queued (`sfu.hpp:253`) |
| `eup` | `Pipeline<Register>` | latency `tpu_sfu_latency_cycles` (10), interval 1 | the EUP; one register enters a cycle (`sfu.hpp:254`) |
| `eup_output` | `Queue<Register>` | `tpu_sfu_queue_registers` | registers `sfu_pop` takes (`sfu.hpp:255`) |
| `moved_` | plain member | -- | registers the head has moved so far; 0 when the head leaves |

`compute()` forms f(vs2) of a register at issue, into a `Register` (`count` elements a lane at element
`[lane * stride + k]`, in one flat byte buffer of 32-bit elements), and the buffer is moved, never copied, through the
queue and the pipeline. `store()` writes a buffer to `vd`.

```
 issue ──► insns() ── head ──┬─ sfu_push ──► eup_input ──1/cycle─► eup ──► eup_output ──┐
                             └─ sfu_pop  ◄───────────────────────────────────────────────┘ takes, writes vd
```

### Order inside `cycle()` (`sfu.hpp:91-111`)

1. The EUP's finished head moves into `eup_output` if it has room; if not it stays, and the pipeline holds.
2. The front of `eup_input` enters the EUP, if the EUP takes it.
3. The head of `insns()` works (`issue_head()`); when it returns true the instruction leaves, is counted, `moved_` is
   cleared, and the next works, up to W a cycle and one push.

Because the EUP pops before it pushes, a full pipeline still takes one row in and one out in the same cycle.

### Per instruction (`sfu.hpp:119-168`)

- **`sfu_push`** (32-bit elements). The head pushes its group's registers into `eup_input` one row each, as many as
  fit in this cycle, and completes when the last is in. Each row holds `f(vs2)` for the function named by the field at
  bits 11:7 of the instruction, `PUSHED[field]` (`sfu.hpp:243-245`):

  | field | f | field | f | field | f |
  |---|---|---|---|---|---|
  | 0 | 2^x (`exp2f`; `exp` is a push of x * log2(e)) | 3 | `sinf` | 6 | `atanf` |
  | 1 | `erff` | 4 | `cosf` | 7 | `log2f` |
  | 2 | `tanhf` | 5 | `logf` | 8 | 1 / x, a plain float division |
  | 9 | 1 / sqrt(x), `std::sqrt` and a division | | | | |

  With room for the group it completes in the cycle after its issue (`tests/tpuv6e/run.sh:149-152`: "commit
  sfu_push: 1 cycles after its issue"). The EUP then takes one register a cycle. A one-register push issued at t is
  in `eup_input` at t + 1, enters the EUP at t + 2 and leaves L cycles later.
  On x86-64 the functions with a libmvec symbol (`_ZGVdN8v_*`, linked through libm) compute eight lanes a call, the
  tail of a row with libm; arm64 stays scalar libm, since glibc has no AArch64 libmvec before 2.38. `1 / x` needs no
  libm.
  On gem5 it also takes `tpu_sfu_push_valu_slots` VALU slots of the CPU for each register of its group, before its
  issue (`examples/tpu/gem5/machine.py`, `VALU_SLOTS`); the unit does not see them, and a pop takes none.
- **`sfu_pop`** (32-bit elements). Always accepted. As the head it takes every visible row of `eup_output` it still
  needs, each cycle, writes register j of `vd`'s group up to `vl`, and completes with its last.
  With 8 registers pushed, L = 10, and the pop issued the cycle after the push, the pop commits 19 cycles after its
  issue, and 13 with L = 4 (`tests/tpuv6e/run.sh:149-156`); the pop's trace line shows `input queue 8, output queue 0`.
  A one-register pop issued the cycle after its push commits 12 cycles after its issue (L + 2), 6 with L = 4
  (`tests/tpu/run.sh`, the chain of `sfu.S`).
- **Refusals.** All are `fail()` calls made as the instruction reaches the head, exit code 1:
  - an element width the unit does not compute: `tpu: <name>: an element of <sew> bits is not supported`. `sfu_push`
    and `sfu_pop` compute 32 bits only, whatever `vl` (pinned for `sfu_push` at 16 and 64 bits in
    `tests/tpu/functional/run.sh`);
  - `sfu_push` with a function field of 10 or more: `tpu: sfu_push: function <n> is none of the 10 it computes`
    (`tests/tpu/functional/run.sh`);
  - `sfu_pop` while the input queue, the EUP and the output queue are all empty and registers are still owed:
    `tpu: sfu_pop: lane 0 has no pushed result left`. The text always names lane 0.
- **Removed.** `verf`, `vtanh`, `vsin`, `vcos`, `vlog`, `vatan` and `vexp` (sf.vc.v.iv on custom-2, writing `vd` at
  issue) are no encoding of the unit: no model owns them, and they are illegal instructions (`tests/tpu/run.sh`,
  `removed.S`, on Spike, QEMU and gem5).
- **Stall.** The EUP holds while its finished head cannot move because `eup_output` is full. No test pins this
  back-pressure.
- **Counter.** `SFU.instructions` has capacity W (1 in the tests) and counts an instruction when it leaves `insns()`: a push as its last
  register is queued, a pop as it takes its last register. 16 pushes, one issued each cycle, are all accepted and the
  counter reads 15 in the last cycle (the last is never ticked), then 16 (`tests/tpu/ports.cc`).
- **Trace.** The issue line of both instructions adds `, input queue N, output queue M` from `eup_input.size()` and
  `eup_output.size()` (`sfu.hpp:113-117`). At gem5's issue in t those are the sizes after `tick(t)`.

### Keys (`sfu.hpp:67-87`, `246-248`)

Each is required: a machine description that leaves one out is refused at `configure` ("is required",
`examples/required.hpp`).

- `tpu_sfu_latency_cycles`: the EUP depth, at least 1. `0` stops with
  `tpu_sfu_latency_cycles: '0' is not a pipeline depth: at least 1` (`tests/tpu/run.sh:132-135`).
- `tpu_sfu_queue_registers`: the capacity of both queues, 1 to `UINT32_MAX`.
- `tpu_sfu_issue_width`: W, the instructions the unit starts a cycle, 1 to `UINT32_MAX`; one of them a push.

## 2. Misc

Instructions with no timing of their own: `vlane_idx`, `compute`, `pack`, `pack_interleaved`, `unpack_lo`, `unpack_hi`, `unpack_b11`, `minimum`,
`maximum`, and the DMA's six (`dma_config_desc`, `dma_index_key`, `mvin`, `mvin2`, `mvin3`, `mvout`): 15 encodings
(`misc.hpp:34-46`). Each completes `tpu_misc_latency_cycles` after its issue. The DMA's time is not here: TOGSim counts it.

### Blocks

| block | kind | sized by |
|---|---|---|
| `insns()` | `Queue<Insn>` | capacity 2W, W pushes a cycle, W = `tpu_misc_issue_width`, required (`misc.hpp:67`) |
| `issue` | `Port` | W instructions a cycle (`misc.hpp:65`) |
| `instructions` | `Counter`, capacity W | `MISC.instructions`, counted where `issue` is taken (`misc.hpp:87`) |
| `dma_` | plain `tpu::Dma` | built afresh and configured on each `configure` (`misc.hpp:68-69`); `reset()` clears its descriptor (`misc.hpp:76`) |

### Per instruction (`misc.hpp:81-107`)

While `insns()` has a visible row and `issue` has room, the head is popped, counted, and either faulted or given its
values and completed. Issued at t, it completes at t + 1 where `tpu_misc_latency_cycles` is 1; with a latency L on gem5
it waits in `waiting_` and completes at t + L. At 1, all W accepted in a cycle complete together. Eight Misc
instructions commit 1 cycle after their issue (`tests/tpu/run.sh:125-129`).

- **Values** (`apply`, `misc.hpp:123-144`; only on the functional host): `vlane_idx` writes each element's lane number as
  64 bits; `pack` rounds f32 to bf16 and packs two to a word; `pack_interleaved` puts `vs1`'s in the low
  halves and `vs2`'s in the high ones; `unpack_lo` / `unpack_hi` widen them back; `unpack_b11` widens bytes read as E4M3B11FNUZ; `minimum` /
  `maximum` return a quiet NaN if either input is NaN and order -0 below +0; the DMA instructions go to `dma_`.
  `compute` and `dma_index_key` write nothing: `apply` has no case for them.
- **Transfers without a scratchpad.** `mvin`, `mvin2`, `mvin3` and `mvout` on a machine with no
  `vpu_spad_size_kb_per_lane` are `fail()`ed as they leave `insns()`, on every host:
  `tpu: mvin: the machine description has no vpu_spad_size_kb_per_lane`, naming `mvout` for `mvout` and `mvin` for the
  other three (`misc.hpp:88-95`).
- **Scratchpad overflow.** `Dma::mvin` / `Dma::mvout` return why a transfer left the lane's scratchpad (empty if it did
  not); a non-empty why is `fail(in, why, Dma::INVALID_SPAD_ACCESS)`, exit code 200 (`misc.hpp:96-105`,
  `dma.hpp:46`). The text is `MVIN ERROR: Scratchpad address overflow: 0x<address>` (or `MVOUT ERROR`; `dma.hpp:50-58`),
  pinned at `tests/tpu/functional/run.sh:168`. Values never run on gem5, so neither does this check there.
- **Width.** `tpu_misc_issue_width` must be at least 1: `tpu_misc_issue_width: '0' is not an issue width: at least 1`
  (`misc.hpp:61-64`, `tests/tpu/run.sh:184`). On the generic gem5 machine, whose CPU issues up to 12 instructions a
  cycle, at most W Misc instructions issue a cycle: 2 with `tpu_misc_issue_width: 2`, 3 with `tpu_misc_issue_width: 3`
  (`tests/tpu/run.sh:164-183`).
- **Latency.** `tpu_misc_latency_cycles` must be at least 1: `tpu_misc_latency_cycles: '0' is not a latency: at least 1`.
- **VALU slots.** On gem5 a `pack`, `pack_interleaved`, `unpack_lo`, `unpack_hi`, `unpack_b11`, `minimum` or `maximum` also takes
  `tpu_misc_valu_slots` VALU slots of the CPU for each register it writes, before its issue
  (`examples/tpu/gem5/machine.py`, `VALU_SLOTS`); the unit does not see them.
- **Counter.** `MISC.instructions` has capacity W. Ten independent instructions are accepted two a cycle for five
  cycles; the counter reads 10 and all 10 commit (`tests/tpu/ports.cc:153-174`).
- **Trace.** Misc adds nothing to the issue line (the default `trace_queues`, `include/cp/unit.hpp:45-46`).

## 3. Dma (values only, no timing)

`tpu::Dma` moves a tensor of up to four dimensions between memory and the lane scratchpads, one slice of the split axis
per lane. It has no clock; Misc calls it from `cycle()` on the functional host (`dma.hpp:1-6`).

- **Descriptor.** `dma_config_desc` stores `x[rs1]` (`dma.hpp:60-62`). `mvin` and `mvout` read the 160 bytes of the
  descriptor from guest memory at that address in one `read_mem`: four `dim_size`, `dim_low`, `dim_high` (32-bit), four
  `mm_stride` and `spad_stride` (64-bit), element size, lane stride, split axis, flags (bit 0 indirect, 1 masked, 2
  accumulate, 3 accumulate in float, 4-7 skip axes, honoured by `mvin` only), the indirect index parameters, a fill
  value, and a memory window (`dma.hpp:148-175`). `rs1` is the memory address and `rs2` the scratchpad address of the
  transfer (`dma.hpp:151-152`).
- **Addresses.** An element's address is computed from its coordinates when it is moved (`dma_address`). `mvin` and
  `mvout` are nested loops, `outer` to `lane` to `n` to `c` to `h` to `w`: each level adds its stride to the position
  and the scratchpad index, a lane's first coordinates are located once, and an element's are those plus the loop
  variables (located again only when a lane's block runs past an axis). There is no table of one address per element.
  A position past the tensor and inside the buffer's
  rounding has address 0 and is not moved; one past the buffer faults.
- **`mvin`** writes the lane scratchpads. A lane beyond the used lanes, a masked-out element, or an address outside the
  memory window writes the fill value; an element on a skipped axis is not written (`dma.hpp:506-590`).
- **`mvout`** writes memory. An element with no address, or outside the memory window, is not written; an accumulating
  `mvout` adds to what memory holds, in float for the float flag, NaN taken from the scratchpad side first
  (`dma.hpp:592-666`).
- **Blocks and runs.** The elements of an outer loop are moved in one piece (`move_block`): runs along the axis whose
  elements are adjacent in memory (a lane's axis, or the lanes), and runs along the one adjacent in the scratchpad,
  each run one `read_mem` or `write_mem` (4096 bytes at most), grown by every axis that lies behind it in both, the
  plane of the two transposed between when they differ, for every other axis in turn. Under a mask, an `mvin` fills
  the block (along a skipped axis only inside its bounds) and then moves the part inside the mask's box; an `mvout`
  moves that part alone. Indices, a memory window, an accumulating `mvout`, a block past the split axis or the
  scratchpad, one at address 0, and one with two elements at the same address are not moved so: what is contiguous
  along the last axis then goes run by run (`contiguous`, `mvin_contiguous`, `mvout_contiguous`), the rest element by
  element, so a fault or an overflow names the same element. A block or run that traps is moved again from its first
  element.
- **Fills.** What an `mvin` fills is written in runs of the scratchpad, each grown by every axis that lies behind it
  (`fill_box`), 4096 bytes a `write_mem` from one buffer: the part of a block outside a mask's box (`move_block`), and
  the lanes past the tensor, however the other lanes are moved (`fill_idle_lanes`).
- **Scratchpad range.** A transfer whose lane-relative scratchpad address reaches `vpu_spad_base_vaddr +
  vpu_spad_size_kb_per_lane * 1024` returns the overflow why and ends (`dma.hpp:563`, `644`).
- **Descriptor faults.** A descriptor that splits axis 4 or more, has an element size or lane stride of 0, a dimension
  of 0, an index of an unsupported size, or reaches past its tensor ends the run at once with `tpu: <instruction>:
  ...` and exit code 1 (`dma.hpp:183-192`, `262`, `700`; `tpu::fail`, `examples/tpu/values.hpp:20-28`). This exit
  does not wait for the instruction to commit.
- **Retry after a memory trap.** `Dma` keeps how far a transfer got in a `Progress` shared by every copy of the model
  (`std::shared_ptr`, `dma.hpp:107-113`, `754`). When the functional host runs a trapped instruction again, the
  framework restores the model from its copy (`include/cp/instance.hpp:52-66`); the shared `Progress` is not restored,
  so the retry resumes from the element it stopped at (the start of its run or tile, which is moved again) with the
  same descriptor (`dma.hpp:116-132`). Each element moves once and an accumulating `mvout` adds once. A finished or
  faulted transfer clears it (`dma.hpp:135-138`).
- **Keys** (`dma.hpp:42`, `683`): `vpu_spad_size_kb_per_lane` (absent: no scratchpad, transfers fault, `scratchpad()`
  false) and `vpu_spad_base_vaddr` (hex, default `0xD0000000`).
- **`dma_index_key`** is accepted and does nothing. A run that names it first, under a base path, moves the same data
  and writes no file (`tests/tpu/functional/run.sh:116-123`).

## 4. Accepting one a cycle, or W a cycle

`Queue::configure(capacity, per_cycle)` bounds the pushes a cycle (`include/cp/queue.hpp:25-27`). A slot a pop frees
is free only from the next cycle, so a queue of depth d sustains d / 2 a cycle, and 2W deep with W a cycle sustains W.

- Sfu configures 2W and W a cycle, W = `tpu_sfu_issue_width`, 1 in the tests. Five `sfu_push` issue on five consecutive cycles
  (`tests/tpu/run.sh`, `sfu.S`).
- Misc configures `insns().configure(2 * width, width)` (`misc.hpp:67`). With W = 2 it accepts exactly 2 a cycle, with
  W = 3 exactly 3 (`tests/tpu/run.sh:164-183`, `tests/tpu/ports.cc:153-174`).

Neither unit overrides `valid()`.

## 5. Statistics

A unit's statistics are its counters. gem5 prints them as `cp.<unit>.<name>`, with the unit name of section 0:

```
cp.SFU.instructions    # capacity 1
cp.MISC.instructions   # capacity W
```

`tests/stats/run.sh:48` lists them among the model's counters; `tests/tpuv3/ports.cc:39-40` and
`tests/tpuv6e/ports.cc:39-40` pin the names and capacities (1 and 2) of the other two machines. Ports, queues and
pipelines are behaviour and no statistic.

## 6. Timing pinned by tests

| what | number | test |
|---|---|---|
| `sfu_push` issued one a cycle, five of them | each commits 1 after its issue | `tests/tpu/run.sh:47-64` |
| their five pops, issued next | the first two commit 8 after their issue (2 with L = 4), the next three 1 after | `tests/tpu/run.sh:47-64` |
| a chain of push and pop, each reading the last pop | pop commits 12 after its issue, the next push issued then (6 with L = 4) | `tests/tpu/run.sh:47-64` |
| `sfu_push` of 8 registers | commits 1 after its issue | `tests/tpuv6e/run.sh:149-156` |
| its `sfu_pop`, issued the next cycle | commits 19 after its issue (13 with L = 4) | `tests/tpuv6e/run.sh:149-156` |
| 8 Misc instructions | each commits 1 after its issue | `tests/tpu/run.sh:125-129` |
| Misc per cycle | at most 2 with width 2, 3 with width 3 | `tests/tpu/run.sh:164-183` |
| 16 `sfu_push`, one a cycle | `SFU.instructions` 15, then 16 | `tests/tpu/ports.cc:127-140` |
| 10 Misc instructions | 2 a cycle for 5 cycles, `MISC.instructions` 10 | `tests/tpu/ports.cc:153-174` |
| refusals and the overflow exit | texts and exit codes above | `tests/tpu/functional/run.sh:156-168` |
