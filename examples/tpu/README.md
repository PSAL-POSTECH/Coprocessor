# tpu

`libtpu.so` (model name `tpu`) is a TPU's vector-side units on the two custom
opcodes. It is three `cp::Unit`s in one `cp::Model`. Each unit
writes one `cycle()` over its blocks (ports, queues, pipelines) and says,
per instruction, what it computes. gem5 runs that `cycle` for the timing;
Spike runs the same `cycle` for the values. How the cp engine works
(`cp::Port`, `cp::Queue`, `cp::Pipeline`, a unit's `insns()`,
`complete`, `fail`) is in the [root README](../../README.md). This page is
about the tpu units.

```mermaid
flowchart LR
  I["custom-2 / custom-1<br>instruction"] --> M{"Tpu (cp::Model)<br>tpu.cc"}
  M -->|"sfu_push, sfu_pop"| S["tpu::Sfu<br>SFU"]
  M -->|"vlane_idx, compute, pack, unpack,<br>dma_config_desc, mvin, mvout ..."| C["tpu::Misc<br>MISC"]
  M -->|"xlu_push, xlu_set_pattern,<br>xlu_push_reduce, xlu_pop"| X["tpu::Xlu<br>XLU"]
```

- [tpu.cc](tpu.cc) lists the units and the names their
  statistics use: `SFU`, `MISC`, `XLU`. An instruction goes
  to the first unit whose encoding matches it
  (`cp::Model::decode`, [src/cp.cc](../../src/cp.cc)). Nothing on
  custom-3 is owned.
- [machine.hpp](machine.hpp) holds `tpu::message`, the text of a fault. The
  trace key, `cp_trace` ([below](#reading-cp_trace)), is `cp::Model`'s; a unit
  adds its queues to it by overriding `cp::Unit::trace_queues`.
- [mxu.hpp](mxu.hpp) is in this directory, but `libtpu.so` does not hold it.
  It is the matrix unit of [tpuv6e](../tpuv6e/README.md) and
  [tpuv3](../tpuv3/README.md) (`tpuv6e.cc`, `tpuv3.cc`), which also use
  `Sfu`, `Misc` and `Xlu` from here.
- [values.hpp](values.hpp) holds the number formats every unit uses.
  [dma.hpp](dma.hpp) is the DMA that `tpu::Misc` carries out.

Contents: [Encodings](#encodings) · [Sfu](#sfu-special-functions-and-the-eup) ·
[Misc](#misc-one-cycle-instructions-and-the-dma) ·
[Xlu](#xlu-the-cross-lane-unit) · [When a run ends](#when-the-model-ends-a-run) ·
[Keys](#keys-read-from-the-machine-description) · [Statistics](#statistics-each-units-counters) ·
[cp_trace](#reading-cp_trace) · [Where the values come from](#where-the-values-come-from) ·
[The gem5 machine](#the-gem5-machine) · [Running the examples](#running-the-examples-on-this-page)

## Encodings

Each line is an instruction as a test program writes it, the word the
assembler made of it (`objdump` of the built program), and the unit that owns
it. In `sf.vc.*`, the first operand is the 2-bit opcode field (bits 27:26) and
the last immediate is the field at bits 19:15.

```
custom-2 (opcode 0x5B)
  sf.vc.vv   0x3, 0x0, v8, v8     0x2e84005b   sfu_push               Sfu
  sf.vc.v.x  0x3, 0x0, v24, zero  0x0c004c5b   sfu_pop                Sfu
  sf.vc.v.i  0x0, 0, v1, 0        0x000030db   vlane_idx              Misc
  sf.vc.i    0x1, 0, 0, 4         0x0602305b   compute                Misc
  sf.vc.v.vv 0x2, v16, v8, v9     0x2884885b   pack                   Misc
  sf.vc.v.vv 0x3, v16, v8, v9     0x2c84885b   pack_interleaved       Misc
  sf.vc.v.iv 0x2, v16, v8, 8      0x2884385b   unpack_lo (field 8)    Misc
  sf.vc.v.iv 0x2, v17, v8, 9      0x2884b8db   unpack_hi (field 9)    Misc
  sf.vc.v.iv 0x2, v16, v8, 10     0x2885385b   unpack_b11 (field 10)  Misc
  sf.vc.v.vv 0x0, v16, v8, v9     0x2084885b   minimum                Misc
  sf.vc.v.vv 0x1, v17, v8, v9     0x248488db   maximum                Misc
  sf.vc.iv   0x3, 0, v4, 4        0x2e42305b   xlu_push               Xlu
  sf.vc.ivv  0x3, v1, v1, 0       0xae1030db   xlu_set_pattern        Xlu
  sf.vc.ivv  0x2, v2, v4, 1       0xaa40b15b   xlu_push_reduce        Xlu
  sf.vc.v.i  0x1, 0, v5, 4        0x040232db   xlu_pop                Xlu
custom-1 (opcode 0x2B): .insn r 0x2b, 3, <funct7>, x0, a0, a1
  funct7 7                        0x0eb5302b   dma_config_desc        Misc
  funct7 8                        0x10b5302b   dma_index_key          Misc
  funct7 2                        0x04b5302b   mvin                   Misc
  funct7 1                        0x02b5302b   mvin2                  Misc
  funct7 14                       0x1cb5302b   mvin3                  Misc
  funct7 3                        0x06b5302b   mvout                  Misc
```

The match words and masks are each unit's `cp::Encoding` constants, registered
in its constructor: [sfu.hpp](sfu.hpp),
[misc.hpp](misc.hpp), [xlu.hpp](xlu.hpp). Most masks
are `0xFE00707F`: funct6, vm, funct3 and the opcode. unpack_lo, unpack_hi
and unpack_b11
also match the field (`0xFE0FF07F`). sfu_push and
xlu_push differ only in funct3 (`0x2E00005B` and `0x2E00305B`).

<details><summary>Reproduce</summary>

The programs are `tests/tpu/{sfu,one_cycle,xlu,xlu_fold}.S`,
[eup.S](#running-the-examples-on-this-page), and the `k_pack`/`k_unpack` kernels
of `tests/tpu/functional/kernels.S`, built as `scripts/sim.sh`'s `rv_program`
builds them. For example:

```
riscv64-unknown-elf-objdump -d build/tpu-xlu | awk '/<main>:/,/ret/' | grep -E 'sf\.vc|\.insn'
```
</details>

## Sfu: the EUP

`tpu::Sfu` is the v6e's EUP: an input queue, `eup`, a `cp::Pipeline` of
`tpu_sfu_latency_cycles` stages that takes one register a cycle, and an
output queue. Its two instructions are `sfu_push`, which sends registers in,
and `sfu_pop`, which takes the results back later. Every transcendental is a
push of `f(vs2)` and a pop of its result: no instruction of the unit writes a
vector register but the pop. Work placed between them hides the latency.

```
 insns() ──head, one a cycle──► counted: SFU.instructions
    │ sfu_push                                    ▲ sfu_pop
    ▼                                             │
 eup_input ──1 a cycle──► eup, tpu_sfu_latency_cycles stages ──► eup_output
```

An instruction is accepted into `insns()` at its issue (2 x `tpu_sfu_issue_width` deep,
that many a cycle; 1 here).
`cycle` is one function: the EUP's finished register moves into `eup_output`
(if it has room, else the pipeline holds), the front of `eup_input` enters
the EUP, then the head instruction works (`issue_head()`), and the ones behind it as
each completes, up to `tpu_sfu_issue_width` a cycle and one push:

- **`sfu_push`** (`sf.vc.vv 3`): at the head it computes `f(vs2)` of each
  register of its group (Spike) into `eup_input`, as many as fit a cycle, and
  completes with the last. `f` is named by the immediate at bits 11:7; the
  ten are listed below. A field of 10 or more is a `fail`.
- **`sfu_pop`** (`sf.vc.v.x 3`): accepted at once; at the head it takes every
  visible register of `eup_output` it still needs, each cycle, writes it to
  `vd` and completes with the last. A pop with nothing left anywhere (input
  queue, EUP and output queue empty) is a `fail`:
  `tpu: sfu_pop: lane 0 has no pushed result left`.
- Widths: singles (e32) and bf16 (e16), for both; a register either way, as the
  v6e's `vexp2.f32` and `vexp2.bf16`. A bf16 element is computed as a single and
  rounded to nearest-even. Another width is a `fail` as the instruction reaches
  the head: a push on doubles ends the run
  ([below](#when-the-model-ends-a-run)). So is a pop of another width than its push's.

| field | f | field | f | field | f |
|---|---|---|---|---|---|
| 0 | `2^x` | 3 | `sin` | 6 | `atan` |
| 1 | `erf` | 4 | `cos` | 7 | `log2` |
| 2 | `tanh` | 5 | `log` | 8 | `1 / x` |
| 9 | `1 / sqrt(x)` | | | | |

`exp` is a push of `x * log2(e)` with field 0, as on the v6e (`vpow2`). On
x86-64 the functions with a libmvec symbol (`_ZGVdN8v_*`) compute eight lanes
a call and the tail of a row with libm; `1 / x` and `1 / sqrt(x)` are plain arithmetic; arm64
stays scalar libm.

A push issued at t is in `eup_input` at t + 1 (it commits then), enters the EUP
at t + 2 and leaves `tpu_sfu_latency_cycles` later; a pop that waits for it
commits one cycle after that. A group of m registers enters one a cycle.

`tests/tpu/sfu.S` issues five pushes of `2^x`, their five pops, then three
links of a chain: a push of `1/x`, `log2` and `erf`, each of what the pop
before it returned, and its pop. On gem5 with `build/tpu-trace.yml`:

```
[cp] issue sfu_push: the first, input queue 0, output queue 0
[cp] commit sfu_push: 1 cycles after its issue
[cp] issue sfu_push: 1 cycles after the last issue, 0 in flight, input queue 1, output queue 0
...                                                   (four times in all)
[cp] issue sfu_pop: 1 cycles after the last issue, 0 in flight, input queue 1, output queue 0
[cp] issue sfu_pop: 1 cycles after the last issue, 1 in flight, input queue 0, output queue 0
[cp] commit sfu_pop: 8 cycles after its issue         (the first two pops, waiting for their rows)
[cp] commit sfu_pop: 8 cycles after its issue
[cp] issue sfu_pop: 8 cycles after the last issue, 0 in flight, input queue 0, output queue 1
[cp] commit sfu_pop: 1 cycles after its issue         (the next three find their rows)
...
[cp] issue sfu_push: 1 cycles after the last issue, 0 in flight, input queue 0, output queue 0
[cp] commit sfu_push: 1 cycles after its issue
[cp] issue sfu_pop: 1 cycles after the last issue, 0 in flight, input queue 1, output queue 0
[cp] commit sfu_pop: 12 cycles after its issue
[cp] issue sfu_push: 12 cycles after the last issue, 0 in flight, input queue 0, output queue 0
...                                                   (each link of the chain the same)
```

A link of the chain is 1 + 12 cycles: the pop commits 1 + 10 + 1 cycles after
its issue, and its reader is issued then. With `tpu_sfu_latency_cycles: 4`
the first two pops commit 2 cycles after their issue and every 12 above is 6.

<details><summary>Reproduce</summary>

`sfu.S` on `build/tpu-trace.yml`, and on that description with
`tpu_sfu_latency_cycles: 4`, as [Running the examples](#running-the-examples-on-this-page)
runs a program on gem5.
</details>

[eup.S](#running-the-examples-on-this-page), two pushes of a group of eight
registers and their two pops, on gem5 with `build/tpu-trace.yml`:

```
[cp] issue sfu_push: the first, input queue 0, output queue 0
[cp] commit sfu_push: 1 cycles after its issue
[cp] issue sfu_push: 1 cycles after the last issue, 0 in flight, input queue 8, output queue 0
[cp] commit sfu_push: 1 cycles after its issue
[cp] issue sfu_pop: 1 cycles after the last issue, 0 in flight, input queue 15, output queue 0
[cp] issue sfu_pop: 1 cycles after the last issue, 1 in flight, input queue 14, output queue 0
[cp] commit sfu_pop: 18 cycles after its issue
[cp] commit sfu_pop: 25 cycles after its issue
```

The first push's eight registers enter the EUP one a cycle from cycle 2; the
eighth is out, visible to the pop, at cycle 20: the first pop, issued at 2 and
waiting at the head, completes 18 cycles after its issue. The second pop's
registers follow one a cycle, so it completes 8 cycles later. What the EUP
computes, and a one-push trace, are in
[tpuv6e: the EUP](../tpuv6e/README.md#the-eup-sfu_push-and-sfu_pop). The EUP's
keys are [below](#keys-read-from-the-machine-description).

## Misc: one-cycle instructions and the DMA

`tpu::Misc` owns every instruction with no timing of its own: `vlane_idx`,
`compute`, `pack`, `pack_interleaved`, `unpack_lo`, `unpack_hi`, `unpack_b11`, `minimum`, `maximum`, and the DMA's six.
`minimum` and `maximum` are the f32 least and greatest that carry a NaN, as the
v6e's `vmin.f32` and `vmax.f32` (XLA's `minimum`, `maximum`) do in one
instruction where RISC-V's `vfmin` and `vfmax` return the operand that is not a NaN. Its `insns()`
takes `tpu_misc_issue_width` a cycle, 2 x that deep
([misc.hpp](misc.hpp)); at the next `cycle` each pops, spends
one slot of the `issue` port, writes its values (Spike) and completes
([misc.hpp](misc.hpp)). So each is done one cycle after its
issue where `tpu_misc_latency_cycles` is 1, as here, and that many cycles
after it on gem5 where it is more (2 on the v6e, its vector arithmetic's latency).
What a conversion, a `minimum` or a `maximum` costs the CPU's vector ALU
besides is a key of the [gem5 machine](#the-machines-keys), `tpu_misc_valu_slots`.

`tests/tpu/one_cycle.S` runs an `sfu_push`, its `sfu_pop`, then the
eight Misc instructions. On gem5 (`examples/gem5_se.py`, `build/tpu-trace.yml`)
they go two a cycle. "0 cycles after the last issue" is the second of a pair:

```
[cp] issue vlane_idx: 0 cycles after the last issue, 1 in flight
[cp] commit vlane_idx: 1 cycles after its issue
[cp] issue compute: 1 cycles after the last issue, 0 in flight
[cp] issue dma_config_desc: 0 cycles after the last issue, 1 in flight
[cp] commit compute: 1 cycles after its issue
[cp] commit dma_config_desc: 1 cycles after its issue
[cp] issue dma_index_key: 1 cycles after the last issue, 0 in flight
[cp] issue mvin: 0 cycles after the last issue, 1 in flight
...
[cp] issue mvout: 1 cycles after the last issue, 0 in flight
[cp] commit mvout: 1 cycles after its issue
```

The width is a key. On the [generic gem5 machine](#the-gem5-machine), whose CPU
issues up to 12 instructions a cycle, the same program gives:

- `tpu_misc_issue_width: 2` (`build/tpu-trace.yml`): at most 2 Misc
  instructions a cycle; `MISC.instructions` 8, of
  capacity 2.
- `tpu_misc_issue_width: 3`: 3 a cycle (`vlane_idx`, `compute` and
  `dma_config_desc` issue together); `MISC.instructions` of capacity 3.
- `tpu_misc_issue_width: 0`: gem5 stops with
  `tpu: machine description: tpu_misc_issue_width: '0' is not an issue width: at least 1`.

<details><summary>Reproduce</summary>

`one_cycle.S` on `build/tpu-trace.yml`, on `examples/gem5_se.py` and on
`examples/tpu/gem5/machine.py`; for the widths, `build/tpu-trace.yml` with the
key in place of its `tpu_misc_issue_width`. The count is
`MISC.instructions` of `m5out/stats.txt`; its capacity is the model's descriptor
entry ([Statistics](#statistics-each-units-counters)).
</details>

### What the Misc instructions compute

- `vlane_idx`: every element of `vd` is its lane's number, written as 64 bits
  whatever the element width ([misc.hpp](misc.hpp)).
- `compute`: nothing.
- `pack` (the v6e's `vpack.c.bf16`): `vd` gets `vl` 32-bit words. Their bf16
  halves are `vs2`'s `vl` singles, then `vs1`'s, rounded to nearest even;
  element `2w` goes in the low half of word `w` ([misc.hpp](misc.hpp)).
- `pack_interleaved` (the v6e's `vpack.i.f32.bf16`): word `w` of `vd` is `vs1`'s
  single `w` rounded to bf16 in its low half and `vs2`'s in its high half; with a
  `vs1` of zeros, `vs2`'s singles rounded in place ([misc.hpp](misc.hpp)).
- `unpack_lo` / `unpack_hi` (the v6e's `vunpack.c.l/h.bf16`): the other way.
  `vs2`'s `vl` words hold `2 vl` bf16; `vd` gets elements `0 .. vl-1` (lo) or
  `vl .. 2vl-1` (hi) as singles, widened exactly ([misc.hpp](misc.hpp)).

A pack of four singles, `vl` = 2:

```
vs2 = 0x3f808000  0x3f818000        vs1 = 0x7f800001  0x3f808001
          │           │                       │           │
        0x3f80      0x3f82                  0x7fc0      0x3f81
     (tie: stays  (tie: up to            (NaN: made   (above half:
      even)        even)                  quiet)       up)

vd  = word 0: 0x3f82 3f80          word 1: 0x3f81 7fc0
              high low                     high low
```

<details><summary>Reproduce</summary>

`show pack` ([show.c](#running-the-examples-on-this-page)) on Spike prints
`pack of 0x3f808000 0x3f818000 (vs2) and 0x7f800001 0x3f808001 (vs1): words 0x3f823f80 0x3f817fc0`.
`tests/tpu/functional/run.sh` checks pack and unpack on every lane against the
formula.
</details>

### The DMA

The DMA moves a tensor of up to four dimensions between memory and the
scratchpad, one slice of its split axis per lane ([dma.hpp](dma.hpp)). It has
no timing of its own (TOGSim counts its time): on gem5 its instructions are the
one-cycle slots above. On Spike its values are carried out as the instruction
leaves `insns()`, one cycle after its issue.

- `unpack_b11` (the v6e's `vunpack.c.0.f8e4m3b11`): `vd` gets `vl` singles from `vs2`'s first `vl` bytes, byte `i`
  element `i`, each an E4M3B11FNUZ (bias 11, no infinity, `0x80` the only NaN, written as `0x7FC00000`), widened
  exactly. XLA widens an E4M3FN this way: the B11 unpack of its bits, then a multiply by 16 and two selects for its -0
  and its NaN.
- `dma_config_desc` takes the descriptor's address from `x[rs1]`. `mvin`,
  `mvin2`, `mvin3` and `mvout` read the descriptor when they run: `x[rs1]` is
  the memory address, `x[rs2]` the scratchpad address.
- The descriptor ([dma.hpp](dma.hpp)): `dim_size[4]` at byte 0,
  `dim_low[4]` at 16, `dim_high[4]` at 32 (int32 each); `mm_stride[4]` at 48,
  `spad_stride[4]` at 80 (uint64 each); `element_size` at 112, `vlane_stride`
  at 114, `split_axis` at 116, `flags` at 118 (indirect, masked, accumulate,
  accumulate as float; skip axes in [7:4]); the indirect source at 120 to 134;
  `fill` at 136; `memory_base` at 144 and `memory_bytes` at 152.
- `dma_index_key` is accepted and does nothing: an indirect transfer writes no
  file of the indices it read. TOGSim takes those offsets from the runtime
  attributes the compiler records.
- A transfer needs `vpu_spad_size_kb_per_lane`. Without it the transfer is a
  `fault` as it leaves `insns()`, on both simulators
  ([misc.hpp](misc.hpp)): Spike ends with
  `tpu: mvin: the machine description has no vpu_spad_size_kb_per_lane`
  (exit 1); gem5 issues and commits the instruction, prints the same line and
  exits 1.
- A transfer that leaves a lane's scratchpad is a `fault` with exit code 200,
  `MVIN ERROR: Scratchpad address overflow: 0x...` ([misc.hpp](misc.hpp),
  [dma.hpp](dma.hpp)). Only Spike reaches it: gem5 runs no values.

<details><summary>Reproduce</summary>

[mvin.S](#running-the-examples-on-this-page), one `mvin`, with no machine
description:
`spike --extlib=build/libtpu.so --isa=rv64gcv_zfh_xcoprocessor --varch=vlen:256,elen:64 pk mvin`
(exit 1), and on gem5 with a description of `cp_trace: 1` only (exit 1):

```
[cp] issue mvin: the first
[cp] commit mvin: 1 cycles after its issue
tpu: mvin: the machine description has no vpu_spad_size_kb_per_lane
```
</details>

## Xlu: the cross-lane unit

### A black box

The cross-lane unit moves a tile across the lanes, or folds it across them. It
is timed as a black box: only how many elements go in and come out is timed,
not how the tile moves inside. Its blocks ([xlu.hpp](xlu.hpp)):

```
xlu_push ─► queue ───► buffer ══ closed tile ══► result ─► out ─► xlu_pop
            tpu_xlu_   holds     computes it     slot i    tpu_xlu_   takes vl at once,
            input_     any tile                  leaves    output_    the next pop once
            entries                              then      entries    the rate passed them
              └──────► [ stages | moves | exchanges ] ──────┘
                       a push's latency, from its first element
            tpu_xlu_bytes_per_cycle bytes enter the buffer a cycle, and leave to the pops
```

Instructions wait in `insns()` in order; only the head works, and a start
spends one slot of `issue` (`tpu_xlu_issue_width` a cycle;
[xlu.hpp](xlu.hpp)).

- A push of `vl` elements, of any kind, waits at the head for room for all of
  them in the input queue ([xlu.hpp](xlu.hpp)), then puts them in
  and completes. They enter the buffer in groups of `gcd(vl, rate)`, one group
  a cycle, where the rate is `tpu_xlu_bytes_per_cycle / (vpu_num_lanes
  * bits / 8)` elements, a fold's `tpu_xlu_fold_elements_per_cycle` of its width, and the push passes the stages of
  its kind (a fold's, a move's, an exchange's) from its first element on
  ([xlu.hpp](xlu.hpp)).
- A tile closes at a push that says so, or at the first pop after pushes. Once
  it is all in the buffer its result is computed (Spike): one slot per element,
  or `vpu_num_lanes` slots for an exchange ([xlu.hpp](xlu.hpp)).
- Slot i leaves once the push of element i has passed the stages: the latency
  is each push's own, as libtpu states a v6e's. A pop takes its `vl` in one cycle once they
  are all there; the next takes its own when the output has passed them, the
  rate a cycle ([xlu.hpp](xlu.hpp)).
- A push after a pop leaves the slots of its result no pop has taken in the
  output queue ([xlu.hpp](xlu.hpp)), and the next pop takes them before any
  new tile.
- A pop is accepted at once and waits at the head, and so does everything
  behind it. A pop of more than is left, once nothing is on its way, is a
  `fault` ([xlu.hpp](xlu.hpp)):
  `tpu: xlu pop: 8 elements asked, 3 left`.

How long the stages are on hardware is not known to this model: the machine
description states it, and the 10 of the tests' `tpu_xlu_fold_latency_cycles`
is a placeholder.
[tpuv6e](../tpuv6e/README.md) gives what was measured on a v6e.

### One tile, cycle by cycle

`tests/tpu/xlu.S` on gem5 with `build/tpu-xlu.yml` (3 stages, an input queue of
8, one 32-bit element a cycle in and out): a push of 2 and its pop of 2, then
the first push of the next tile,
accepted behind the pop:

```
[cp] issue xlu_push: the first, input queue 0, output queue 0
[cp] commit xlu_push: 1 cycles after its issue
[cp] issue xlu_pop: 1 cycles after the last issue, 0 in flight, input queue 2, output queue 0
[cp] issue xlu_push: 1 cycles after the last issue, 1 in flight, input queue 1, output queue 1
[cp] commit xlu_pop: 5 cycles after its issue
[cp] commit xlu_push: 4 cycles after its issue
```

```
cycle    0      1      2      3      4      5      6
         push   pop
elem 0          queue  buffer
elem 1                 queue  buffer
the push               ── stages ────────  slots  pop takes both and commits
```

The push's two elements are in the input queue at 1 (the pop's issue line
shows them). From there: 1 cycle for each element to enter the buffer (2 and
3), the push in the stages from the first of them for 3, its slots in the
output queue at 5, visible at 6, where the pop takes both: 5 cycles after the
pop's issue. The second tile's first push waits at the head behind the pop the
whole time (`1 in flight`, commit 4 after its issue).

The two keys of the box, on `tests/tpu/xlu_fold.S` (a fold push of 2 and its
pop, timed as `xlu_push`; with `build/tpu-xlu.yml` its pop issues 1 cycle after the push
and commits 5 cycles after its issue, as above):

- `build/tpu-xlu_wide.yml` (`tpu_xlu_bytes_per_cycle: 1024`, two 32-bit
  elements on 128 lanes): both elements enter in one cycle, and the pop still
  commits 5 cycles after its issue: the latency is the push's.
- `build/tpu-xlu_issue.yml` (`tpu_xlu_issue_width: 2`): the pop issues in
  the push's cycle, and both start at the head in the next:

```
[cp] issue xlu_push_reduce: the first, input queue 0, output queue 0
[cp] issue xlu_pop: 0 cycles after the last issue, 1 in flight, input queue 0, output queue 0
[cp] commit xlu_push_reduce: 1 cycles after its issue
[cp] commit xlu_pop: 6 cycles after its issue
```

Then `xlu.S` pushes eight more of 2 with no pop. The first waited behind the
pop (above); the second is accepted as it leaves, 5 cycles after it. Then the
input queue fills by one a cycle (2 in, 1 out), and the buffer (the trace's
"output queue") by one. The eighth finds room for 1
and waits a cycle at the head:

```
[cp] issue xlu_push: 5 cycles after the last issue, 0 in flight, input queue 1, output queue 1
[cp] issue xlu_push: 1 cycles after the last issue, 0 in flight, input queue 2, output queue 2
[cp] issue xlu_push: 1 cycles after the last issue, 0 in flight, input queue 3, output queue 3
[cp] issue xlu_push: 1 cycles after the last issue, 0 in flight, input queue 4, output queue 4
[cp] issue xlu_push: 1 cycles after the last issue, 0 in flight, input queue 5, output queue 5
[cp] issue xlu_push: 1 cycles after the last issue, 0 in flight, input queue 6, output queue 6
[cp] issue xlu_push: 1 cycles after the last issue, 0 in flight, input queue 7, output queue 7
[cp] commit xlu_push: 2 cycles after its issue
```

The buffer holds the whole tile, 16 elements. A push more adds 2. The first
tile was an exchange, whose result has 126 slots left in the output queue: the
two pops take 4 of them, the second when the output has passed the first's 2:

```
[cp] issue xlu_push: 356 cycles after the last issue, 0 in flight, input queue 0, output queue 16
[cp] commit xlu_push: 1 cycles after its issue
[cp] issue xlu_pop: 1 cycles after the last issue, 0 in flight, input queue 2, output queue 16
[cp] commit xlu_pop: 1 cycles after its issue
[cp] issue xlu_pop: 1 cycles after the last issue, 0 in flight, input queue 1, output queue 17
[cp] commit xlu_pop: 2 cycles after its issue
```

<details><summary>Reproduce</summary>

`xlu.S` on `build/tpu-xlu.yml`; `xlu_fold.S` on `build/tpu-xlu.yml`, `build/tpu-xlu_wide.yml` and
`build/tpu-xlu_issue.yml`. The 356 is the program's `nop`s.
</details>

### What it computes

The push's field (bits 19:15) is the operation:

```
 bit    4    3        2             1    0
     ┌─────────┬────────────┬────────────┐
     │ before  │  exchange  │   after    │
     └─────────┴────────────┴────────────┘
 [4:3]  shuffle before: 0 none, 1 every lane reads lane 0, 2 every lane reads the lane a pattern names,
        3: this push only loads the "after" pattern, from rs2
 [2]    exchange: column k becomes lane k's row
 [1:0]  shuffle after: 0 none, 1 every lane reads lane 0, 2 by pattern
```

The pattern of the shuffle before is set by `xlu_set_pattern` (`sf.vc.ivv 0x3`):
`vl` words of `vs2` in each lane, a lane number each, kept until the next set
([xlu.hpp](xlu.hpp)). Each push takes it as it is carried
out, its element i reading entry i mod the pattern's width, so a set between
two pushes of one tile changes only the pushes after it. This is the v6e's
`vset.pattern.permute` before its `vperm`s: one set serves every register a
pattern moves, and no register holds the pattern while they push. The tile is
shuffled, exchanged and shuffled by `transform`
([xlu.hpp](xlu.hpp)). Elements are raw 8, 16 or 32 bits.

A 4-lane tile, pushed and popped with four different fields, on Spike:

```
tile: element k of lane L is 10 L + k     field 4 (exchange)
  lane 0: 0 1 2 3                           lane 0: 0 10 20 30
  lane 1: 10 11 12 13                       lane 1: 1 11 21 31
  lane 2: 20 21 22 23                       lane 2: 2 12 22 32
  lane 3: 30 31 32 33                       lane 3: 3 13 23 33

field 8 (shuffle before:                  field 16 (shuffle before by pattern:
         every lane reads lane 0)                    lane L reads lane 3 - L)
  lane 0: 0 1 2 3                           lane 0: 30 31 32 33
  lane 1: 0 1 2 3                           lane 1: 20 21 22 23
  lane 2: 0 1 2 3                           lane 2: 10 11 12 13
  lane 3: 0 1 2 3                           lane 3: 0 1 2 3
```

Field 0 gives the tile back unchanged.

A shuffle by a pattern needs a lane number for every column it walks. Without
one, the first pop is a `fault` with exit code 201
([xlu.hpp](xlu.hpp)): Spike exits 201, and so does gem5 as
the pop commits:

```
XLU ERROR: the pre stage walks 1 columns but lane 0 carries 0 pattern entries (SIMM5 16)
```

<details><summary>Reproduce</summary>

`show xlu` ([show.c](#running-the-examples-on-this-page)) on Spike with
`tests/tpu/functional/machine.yml`. The exit 201 is the `pattern` case of
`tests/tpu/functional/refused.c`. All 24 operations are checked against the
Spike these units came from by `tests/tpu/functional/run.sh` (`cross_lane.c`);
the set pattern, kept across pops, read i mod its width and changed between
pushes, by `xlu_pattern.c`.
</details>

### Folding across the lanes: xlu_push_reduce

`xlu_push_reduce` (`sf.vc.ivv 0x2`) pushes a tile to be folded across the
lanes. Its field is the fold: 0 max, 1 sum, 2 min, 3 argmax, 4 argmin, of f32
(e32); max, min and sum also of bf16 (e16), popped at 16 bits. The first pop after it
returns, in every lane, each column's fold over the lanes in lane order; argmax
and argmin return the first lane holding the answer, as a 32-bit index. These
are the v6e's `v{max,add,min}.xlane.f32`, `v{max,min}.index.xlane.f32`,
`v{max,add,min}.xlane.bf16` and `vpop.xlane`. A bf16 sum is taken in f32 and
rounded once, to nearest-even, a choice of the model. Every fold is timed as `xlu_push`.

The same tile as singles, lane L holding `10 L + k` in column k:

```
xlu_push_reduce field 0 (max)            xlu_push_reduce field 1 (sum)
  lane 0: 30 31 32 33                      lane 0: 60 64 68 72
  lane 1: 30 31 32 33                      lane 1: 60 64 68 72
  lane 2: 30 31 32 33                      lane 2: 60 64 68 72
  lane 3: 30 31 32 33                      lane 3: 60 64 68 72

xlu_push_reduce field 2 (min)            field 3 (argmax)     field 4 (argmin)
  lane 0: 0 1 2 3                          lane 0: 3 3 3 3      lane 0: 0 0 0 0
  lane 1: 0 1 2 3                          lane 1: 3 3 3 3      lane 1: 0 0 0 0
  lane 2: 0 1 2 3                          lane 2: 3 3 3 3      lane 2: 0 0 0 0
  lane 3: 0 1 2 3                          lane 3: 3 3 3 3      lane 3: 0 0 0 0
```

- Max and min are the v6e's `vmax.f32` / `vmin.f32` ([xlu.hpp](xlu.hpp)):
  a NaN in any lane is the column's answer, and -0 is below +0. For argmax and
  argmin a NaN's lane wins over any number ([xlu.hpp](xlu.hpp)).
- A tile is one kind and one width. A move pushed into a fold, or a fold of
  another kind or width, is a `fault` at the head (`check_fit`,
  [xlu.hpp](xlu.hpp)):
  `tpu: xlu push: a tile of one kind takes a push of another (fold 2, or another width)`.
- A fold the hardware has no form of is a `fault` too (`check_fields`,
  [xlu.hpp](xlu.hpp)): a field above 4, or a bf16 argmax or argmin. For a
  bf16 argmax:
  `tpu: xlu push_reduce: fold 3 of 16-bit elements; every fold takes f32, max, min and sum also bf16`.

<details><summary>Reproduce</summary>

The values: `show xlu`. `tests/tpu/functional/xlu_fold.c` checks every fold
against C: max, sum, min, argmax and argmin of f32, max, min and sum of bf16, tiles of
one or two pushes, NaNs, signed zeros and argmax / argmin ties
(`xlu_fold: all pass`). The bf16 argmax message is the `bf16-argmax` case of
`refused.c`; the kind message is `show xlu-kind`, exit 1. Its gem5 timing is in
[One tile, cycle by cycle](#one-tile-cycle-by-cycle).
</details>

### The 65535 limits

The result leaves as one entry, and an entry holds at most 65535 slots
(`MAX_SLOTS`, [xlu.hpp](xlu.hpp); the buffer and the output queue are
sized to it, [xlu.hpp](xlu.hpp)). So:

- The box holds at most 65535 elements between two pops; a push past that is
  a `fault` ([xlu.hpp](xlu.hpp)). Pushing 64 elements at a
  time, the 1024th push finds 65472 held:
  ```
  tpu: xlu push: 65472 elements held, and a result holds at most 65535; a pop must take them first
  ```
- `vpu_num_lanes` is at most 65535, the slots of an exchange
  ([xlu.hpp](xlu.hpp)). gem5 stops on 65536:
  ```
  tpu: machine description: vpu_num_lanes: '65536' is more than 65535 lanes: an exchange's result of that many slots does not fit one entry
  ```

<details><summary>Reproduce</summary>

`show xlu-65535` ([show.c](#running-the-examples-on-this-page)) on Spike, exit 1.
`examples/gem5_se.py` running `tests/tpu/sfu.S` with a description of
`cp_trace: 1` and `vpu_num_lanes: 65536`, exit 1.
</details>

## When the model ends a run

An instruction the model cannot carry out has no trap to take. The unit
`fail`s it at the head of `insns()` with a reason and an exit code
(`cp::Unit::fail` and `cp::Model::execute`, [src/cp.cc](../../src/cp.cc)): Spike prints the reason on
standard error and exits as the instruction's execute returns; gem5 prints it
and exits when the instruction commits
(`cp::Model::commit`), so a squashed
one never does. Only the DMA's checks of what it reads (the descriptor, an
index, an address) call `fail` ([values.hpp](values.hpp))
directly and are Spike's alone: gem5 sees no values.

`tests/tpu/functional/refused.c` runs each of these, and `run.sh` checks the
exit code and the text:

```
exit 1    tpu: sfu_push: an element of 64 bits is not supported
exit 201  XLU ERROR: the pre stage walks 1 columns but lane 0 carries 0 pattern entries (SIMM5 16)
exit 1    tpu: xlu pop: 8 elements asked, 3 left
exit 1    tpu: xlu push_reduce: fold 3 of 16-bit elements; every fold takes f32, max, min and sum also bf16
exit 200  MVIN ERROR: Scratchpad address overflow: 0xd0080000
```

Four more come from runs of [show.c](#running-the-examples-on-this-page) and
[mvin.S](#running-the-examples-on-this-page). `show sfu-pop`, a pop with nothing
pushed, ends with `tpu: sfu_pop: lane 0 has no pushed result left` (exit 1).
The sections above show the other three: the XLU's mixed kinds and its 65535
elements, and a transfer with no scratchpad.

Other reasons in the code: `sfu_push` or `sfu_pop` on
elements of other than 32 bits ([sfu.hpp](sfu.hpp)); an
`xlu_push_reduce` fold above 4 ([xlu.hpp](xlu.hpp)); an
`xlu_set_pattern` of other than 32 bits ([xlu.hpp](xlu.hpp)); a
descriptor that splits axis 4 or more, has an element size or a lane stride of
0, has a dimension of 0, or reaches past its tensor; an index of other than 1,
2, 4 or 8 bytes ([dma.hpp](dma.hpp)).

<details><summary>Reproduce</summary>

`tests/tpu/functional/run.sh`, or `refused <case>` on Spike with
`tests/tpu/functional/machine.yml`, built as `run.sh` builds it; the cases are
named in `refused.c`.
</details>

## Keys read from the machine description

Each key and what it changes. Every key is required but `cp_trace`, the
DMA's two and the XLUs' conflict cycles: a machine description that leaves one out is refused at `configure`
("is required", [examples/required.hpp](../required.hpp)). The sections above
show most of them at work.

Sfu
- `tpu_sfu_latency_cycles`: the EUP's stages, a push's latency; at least 1. 0 stops gem5 with
  `tpu_sfu_latency_cycles: '0' is not a pipeline depth: at least 1`.
- `tpu_sfu_queue_registers`: registers the EUP's input queue and output
  queue each hold. A push of a larger group puts in what fits and waits at the
  head for the rest. At least 1.
- `tpu_sfu_issue_width`: the instructions the unit starts a cycle, of which one push; at
  least 1. The v6e takes a push and a pop in one cycle: 2.

Misc and the DMA
- `tpu_misc_issue_width`: Misc instructions a cycle, the width of `issue`
  and of `insns()` (2 x the width deep); at least 1.
- `tpu_misc_latency_cycles`: cycles from a Misc instruction's issue to its
  completion on gem5; at least 1.
- `vpu_spad_size_kb_per_lane` (optional): one lane's scratchpad. A transfer
  without it is a `fault`.
- `vpu_spad_base_vaddr` (`0xD0000000`): where the scratchpad starts, written `0x...`.

Xlu
- `vpu_num_lanes`: the lanes, and the slots of an exchange; 1 to 65535.
- `tpu_xlu_fold_latency_cycles`: its stages for a tile whose first
  push is a fold; at least 1.
- `tpu_xlu_move_latency_cycles`: its stages for a tile
  whose first push is a move; at least 1.
- `tpu_xlu_exchange_32bit_latency_cycles`, `tpu_xlu_exchange_16bit_latency_cycles`:
  its stages for an exchange's tile of 32-bit and of 16-bit elements; at least 1.
- `tpu_xlu_input_entries`: its input queue; at least 1. The buffer holds 65535.
- `tpu_xlu_output_entries`: the slots its output queue holds; `vpu_num_lanes`
  to 65535.
- `tpu_xlu_bytes_per_cycle`: bytes entering the buffer a cycle, and leaving to
  the pops; at least one 32-bit element, `vpu_num_lanes x 4`. An element is
  `vpu_num_lanes` values, so `bytes / (vpu_num_lanes * bits / 8)` elements
  enter a cycle, and the pops of a cycle take as many slots together. A group
  carries as many as divide `vl`.
- `tpu_xlu_fold_elements_per_cycle`, a mapping of `f32` and `bf16`: the elements of a fold
  that enter the stages a cycle; 1 to what `tpu_xlu_bytes_per_cycle` carries.
- `tpu_xlu_issue_width`: XLU instructions accepted a cycle, and starts
  a cycle at the head; at least 1.
- `tpu_xlu_units`: the XLUs the machine has. Required where XLUs
  are numbered (libtpuv6e.so), and 2 there; the single-XLU models (libtpu.so,
  libtpuv3.so) do not read it.
- `tpu_xlu0_conflict_cycles`, `tpu_xlu1_conflict_cycles` (optional, read where XLUs are
  numbered): each a mapping of twelve members `<before>_<after>` over the stage lines `fold`,
  `move`, `exchange32` and `exchange16`: the cycles from the last elements that entered one line
  to the first that enter another. A mapping states all its members. Without it, elements enter a line once the
  others are empty.

All
- `cp_trace` (optional, 0 unless stated): not 0, a line at every issue and every commit.

Each unit reads its keys in `configure`: [sfu.hpp](sfu.hpp),
[misc.hpp](misc.hpp), [xlu.hpp](xlu.hpp),
[dma.hpp](dma.hpp). A refused value
is a `cp::ParamError`, which stops the run before anything is issued.

## Statistics: each unit's counters

A unit's statistics are its `cp::Counter`s; gem5 prints each as
`cp.<UNIT>.<name>`, then each encoding's commits as `committed.<name>`
(`cp::Model::counters`, [src/cp.cc](../../src/cp.cc)). Its
widths, `insns()`, queues and pipelines are behavior and no statistic. A counter
of a capacity is a unit TOGSim times; the others are plain counts.

```
counter                    capacity                   counts
SFU.instructions           1                          instructions leaving insns()
MISC.instructions          tpu_misc_issue_width       instructions issued
XLU.bytes_in               tpu_xlu_bytes_per_cycle    bytes into the buffer
XLU.elements_in_flight     0                          elements in the stages, summed over cycles
```


From the `sfu.S` run above (gem5 prefixes each line with
`system.cpu.executeFuncUnits.funcUnits8.`): its eight pushes and eight pops
each leave `insns()` once.

```
cp.SFU.instructions                    16
cp.committed.sfu_push                  8
cp.committed.sfu_pop                   8
```

## Reading cp_trace

With `cp_trace: 1` the model prints a line at every issue and every commit
(`cp::Model::trace_issue` and `trace_commit`, [src/cp.cc](../../src/cp.cc)):

```
[cp] issue xlu_pop: 1 cycles after the last issue, 0 in flight, input queue 2, output queue 0
           └──┬──┘  └─────────────┬─────────────┘  └────┬────┘  └─────────────┬─────────────┘
      the encoding's   cycles since the previous   issued and       the unit's queues as
            name          issue, of any unit      not committed  this instruction is accepted
[cp] commit xlu_pop: 8 cycles after its issue
```

- The queues are counted as the instruction is accepted into `insns()`: every
  row they hold after that cycle's tick. The instruction's own rows are never
  among them (it is worked a cycle later at the earliest); the rows of the
  instruction before it, worked in that same cycle, are.
- Which units add the queue fields (`trace_queues`, of a `cp::Unit`,
  [cp/unit.hpp](../../include/cp/unit.hpp)): `Xlu`, its input queue and its buffer as
  "output queue" ([xlu.hpp](xlu.hpp)); `Sfu`, the EUP's two queues ([sfu.hpp](sfu.hpp)).
  `Misc` does not override it and adds nothing.
- The lines do not change what the model answers, and Spike prints none: its
  execute runs the model's `execute` (`cp::Model::execute`, [src/cp.cc](../../src/cp.cc)).
  `tests/tpu/run.sh` checks the timing of all three units with them.

## Where the values come from

The units compute what the Spike they came from computes: riscv-isa-sim branch
`spike-multi-precision-sa` at ea9ec10 (which holds `spike-fp8`), and its DMA
as of 9f555b4, without the element type `spike-fp8` adds to the descriptor. [values.hpp](values.hpp) holds the conversions: halves,
bfloat16, the two 8-bit floats and how a single narrows to them, and an
operation's NaN as that Spike's x86 build gives it.

Where the model differs from that Spike:

- No `SPIKE_DEBUG` or `SPIKE_XLU_DEBUG` prints, and no list of all-zero tiles
  under `SPIKE_DUMP_SPARSE_TILE`.
- `sfu_push` and `sfu_pop` compute singles only.

`tests/tpu/functional/run.sh` checks the values on Spike:

- Byte for byte against what that Spike printed (`from-old-spike.sha256`):
  `vlane_idx` and 300 DMA descriptors. The same descriptors under
  `dma_index_key` and a `--base-path` move the same data and write no file.
- Within 4 ulps of what it printed (`special.from-old-spike.xz`): six of the
  EUP's functions (erf, tanh, sin, cos, log, atan) on 4096 singles a lane;
  `2^x`, `log2` and `1/x` within 4 ulps of the same inputs' values in double
  precision.
- Against a formula: the EUP (exact), pack, unpack, the f32 minimum and
  maximum, and the XLU fold and set pattern.
- The seven refusals of `refused.c` [above](#when-the-model-ends-a-run).

Given that Spike as a fourth argument, `run.sh` also runs it and compares the
outputs byte by byte.

## The gem5 machine

`gem5/` is the CPU and memory PyTorchSim measures its cycle binaries on:
`gem5_script/vpu_config.py` (the functional unit pool and the CPU `RiscvVPU`)
and `gem5_script/script_systolic.py` of `PSAL-POSTECH/PyTorchSim` 4b2555a, on
the gem5 of branch `vcix`.

```
gem5.opt -d m5out examples/tpu/gem5/machine.py -c <binary> --model libtpu.so \
    --machine-config machine.yml
```

- `-c`, `--cmd`: the program; `-o`, `--options`: its arguments.
- `--model`: the model library; required.
- `--machine-config`: the machine description, the only source of the machine's
  values; required. Every key goes to the model, read as `examples/gem5_se.py`
  reads it. The machine's own values are its keys too, each required, the
  lanes (`vpu_num_lanes`) and the CPU's VLEN (`vpu_vector_length_bits`) among them: a key
  left out stops the script (exit 1) with
  `machine.py: <file>: <key> is required: <what it sets>`.
  `examples/tpu/machine.yml` states them for this machine
  ([The machine's keys](#the-machines-keys)).
- `--cpu`: `RiscvVPU` by default. The parser accepts nine names (ten entries, `RiscvMinorCPU`
  twice), but `machine()`
  builds only `RiscvVPU`, `RiscvMinorCPU` and `RiscvDerivO3CPU`
  ([machine.py](gem5/machine.py)); the
  description's core and pool are `RiscvVPU`'s, the other two are gem5's
  classes with their own values. Another
  name stops the script: `--cpu RiscvTimingSimpleCPU` gives
  `KeyError: 'RiscvTimingSimpleCPU'`.

PyTorchSim reads `system.cpu.numCycles` of every dump in `m5out/stats.txt` but
the last.

This is the generic machine, a stand-in. Run as gem5's script, it says so on
stderr before it builds anything; nothing in `m5out` changes with it:

```
warning: examples/tpu/gem5 is the generic machine; time a model with its own machine, examples/<model>/gem5 (e.g. examples/tpuv6e/gem5)
```

[examples/tpuv6e/gem5](../tpuv6e/README.md) loads this script and calls its
`arguments`, `machine`, `multiport_scratchpad` and `simulate`; its CPU's pool
is `vliw_pool` of this `vpu_config.py`. It gets no warning. `machine` takes the
pool (`split_pool` or `vliw_pool`) and the scratchpad (`banked_scratchpad` or
`multiport_scratchpad`); every value of both is the description's.

### The machine's keys

Each sets one gem5 parameter; every opLat is a unit's latency in cycles.

```
vpu_num_lanes                      the lanes (checked a number; the model reads it)
vpu_vector_length_bits             system.cpu.ArchISA.vlen
core_freq_mhz                      system.clk_domain.clock (MHz)
vpu_bus_clock_mhz                  the memory bus's clock (MHz)
vpu_bus_width_bytes                width of the memory bus (SpmXBar width)
vpu_bus_header_latency_cycles      its header_latency
vpu_bus_frontend_latency_cycles    its frontend_latency
vpu_bus_forward_latency_cycles     its forward_latency
vpu_bus_response_latency_cycles    its response_latency
vpu_cache_line_bytes               system.cache_line_size
vpu_memory_size_gb                 system.mem_ranges: one range from address 0 (GiB, as gem5 reads GB); the scratchpad's
vpu_icache_size_kb                 size of the instruction cache (KiB)
vpu_icache_ways                    its assoc
vpu_icache_tag_latency_cycles      its tag_latency
vpu_icache_data_latency_cycles     its data_latency
vpu_icache_response_latency_cycles its response_latency
vpu_icache_mshr_entries            its mshrs
vpu_icache_targets_per_mshr        its tgts_per_mshr
vpu_fetch_lines_in_flight          fetch1FetchLimit
vpu_fetch_backward_delay_cycles    fetch1ToFetch2BackwardDelay
vpu_fetch_buffer_entries           fetch2InputBufferSize
vpu_decode_buffer_entries          decodeInputBufferSize
vpu_decode_width                   decodeInputWidth
vpu_execute_buffer_entries         executeInputBufferSize
vpu_execute_width                  executeInputWidth
vpu_issue_width                    executeIssueLimit
vpu_commit_width                   executeCommitLimit
vpu_memory_issue_width             executeMemoryIssueLimit
vpu_memory_commit_width            executeMemoryCommitLimit
vpu_memory_accesses_in_flight      executeMaxAccessesInMemory
vpu_lsq_request_entries            executeLSQRequestsQueueSize
vpu_store_buffer_entries           executeLSQStoreBufferSize
vpu_store_buffer_stores_per_cycle  executeLSQMaxStoreBufferStoresPerCycle
vpu_lsq_transfer_entries           executeLSQTransfersQueueSize
vpu_vset_stall_cycles              vsetStallCycles: a vset decode resolves (vsetivli; vsetvli with rs1 = x0) is applied
                                   at decode, and a vector instruction after it waits this many cycles
vpu_vset_same_cycle                vsetSameCycle: 1, that vector instruction may issue in the vset's own cycle, and the
                                   stall has no effect; 0, from the next cycle on
vpu_scalar_units                   scalar groups of the pool
vpu_extra_int_units                IntAlu units last in the pool
vpu_scalar_<fp|int|int_mul|int_div|pred|mem|misc>_latency_cycles   opLat of each scalar unit
vpu_vector_<config|load_store>_latency_cycles                      opLat of the vector Config and LdStore units
tpu_misc_valu_slots                slots of the vector ALU that a pack, pack_interleaved, unpack_lo, unpack_hi, unpack_b11, minimum or
                                   maximum takes for each register it writes (coprocessorSlotsPerRegister)
tpu_sfu_push_valu_slots            those an sfu_push takes for each register it pushes
split_pool:
vpu_vector_alus                    ALUs of Adder, Multiplier, Divider, Reduce, half in each vector group
vpu_vector_<add|mul|div|reduce|misc>_latency_cycles                opLat of those units and of Misc
vliw_pool:
vpu_valu_slots                     MinorVALUs, half in each vector group
vpu_valu_latency_cycles            select, move, compare and mask operations, issue to their reader's issue: from 1 to
                                   vpu_valu_arith_latency_cycles. Less, and the reader issues before the result and
                                   commits after it
vpu_valu_arith_latency_cycles      opLat of a MinorVALU: every other vector operation, issue to its reader's issue
vpu_vector_load_latency_cycles     a vector load, issue to its reader's issue: from 1 to vpu_vector_load_store_latency_cycles
                                   + vpu_spad_latency_cycles, what Minor takes by itself. Less, and the reader issues
                                   before the response and commits after it
banked_scratchpad:
vpu_spad_banks                     SimpleMemory banks
vpu_spad_bank_interleave_bytes     bytes of a bank before the next
vpu_spad_bandwidth_gb_per_s        bandwidth of all banks, shared evenly (GB/s)
vpu_spad_bank_latency_ns           latency of a bank (ns)
multiport_scratchpad:
vpu_spad_<load|store|access>_ports load_ports, store_ports, access_ports. An unmasked strided load is one access a
                                   register, of as many load ports as elements in its fullest sublane (a 32-bit word of
                                   VLEN): one at an odd stride in words
vpu_spad_latency_cycles            latency
```

This machine's (`examples/tpu/machine.yml`): 128 lanes, VLEN 256; 1000 and 8000 MHz; a bus 64 bytes wide, latencies 0, lines of 64 bytes, 16 GiB of memory; an instruction cache of 8192 KiB, 8 ways,
latencies 0, 16 MSHRs of 20 targets; fetch 8 lines, delay 0, buffers 8; decode
8 wide, buffer 8; execute buffer 128, 12 wide, issue and commit 12; memory
issue and commit 8, 8 accesses, 2 requests, store buffer 8 and 8 a cycle, 8
transfers; 2 scalar groups, 2 more IntAlu, 4 ALUs; every opLat 1; no VALU
slots for Misc instructions and pushes; 2 banks of 64 bytes, 64 GB/s, 1 ns.

### The functional unit pool

```
funcUnits  0- 7  scalar: FP, Int, Int, IntMul, IntDiv, Pred, Mem, Misc       (IntAlu at 1, 2)
           8-15  scalar: the same                                             (IntAlu at 9, 10)
          16     MinorCoprocessorFU: every custom-1 and custom-2 instruction, handed to the model
          17-44  vector: two groups of Config x2, Misc x2, LdStore x2, then two ALUs of
                 Adder, Multiplier, Divider, Reduce each
          45-46  two more IntAlu units ("Two more integer units" below)
```

Where it differs from PyTorchSim's pool ([vpu_config.py](gem5/vpu_config.py)):

- One `MinorCoprocessorFU` sits where PyTorchSim's pool has `SystolicArray`.
  It hands the model the instructions of PyTorchSim's `SystolicArray`
  (`CustomMatMul*`), `SpecialFunctionUnit` (`CustomV*`) and `CustomVlaneIdx`,
  and of the cross-lane units of the fork `student-Jungmin/PyTorchSim`
  (`develop-npu`, 84fec6e). This gem5 has none of those op classes.
- The model is configured from the machine description (`--model`,
  `--machine-config`), not by a unit's `systolicArrayWidth` and
  `systolicArrayHeight`.
- The op classes of gem5 25.1 have a unit of their kind: `Bf16Cvt` in
  `MinorFPUnit`; `SimdBf16Add` and `SimdBf16Cmp` in `MinorVecAdder`;
  `SimdDotProd`, `SimdBf16Mult`, `SimdBf16MultAcc`, `SimdBf16MatMultAcc` and
  `SimdBf16DotProd` in `MinorVecMultiplier`; `SimdBf16Cvt` in `MinorVecMisc`;
  the segmented and fault-only-first loads and stores in `MinorVecLdStore`.
- No unit takes `SimdAes`, `SimdAesMix`, the six `SimdSha*` classes,
  `SimdSha3`, `SimdSm4e`, `SimdCrc`, `Matrix`, `MatrixMov` or `MatrixOP`. gem5
  warns of each of these fourteen when the CPU is built
  (`warn: No functional unit for OpClass SimdAes`, ...). No RISC-V instruction
  of this gem5 has one of them.
- `vpu_config` is imported from beside the script. The branch predictor is
  gem5's default.

### Two load/store ports

The LSQ takes two requests a cycle (`vpu_lsq_request_entries: 2`), and
the scratchpad is two banks interleaved by the 64-byte line, 32 GB/s each
(`vpu_spad_banks: 2`, `vpu_spad_bank_interleave_bytes: 64`,
`vpu_spad_bandwidth_gb_per_s: 64`). PyTorchSim's
machine has one request and one bank of 32 GB/s.

```
address   0x000  0x040  0x080  0x0c0  0x100  0x140 ...
bank        0      1      0      1      0      1          (one 64-byte line each)
```

The interleave is no finer than the line: the bus carries whole 64-byte lines
(`cache_line_size`), and a line split over two banks has no destination on the
bus.

`tests/tpu/loads.S` runs a window of 64 independent vector loads from lines
128 bytes apart (all in bank 0), then a window from lines 64 bytes apart (both
banks). Cycles of each window, with one request and one bank, and with this
machine's two:

```
                                     lines 128 B apart     lines 64 B apart
one request, one bank of 32 GB/s            95                    82
two requests, two banks (this machine)      85                    51
reads per bank (this machine)             64 / 0               32 / 32
```

In the second window two loads commit a cycle. Loads and stores share the two
requests and the two banks: a third load waits, and two accesses to one bank
take turns.

<details><summary>Reproduce</summary>

This machine's row: `machine.py -c loads --model build/libtpu.so
--machine-config build/tpu-trace.yml`;
`numCycles` of dumps 2 and 4 of `stats.txt` and each `mem_ctrls*.numReads::cpu.data`
(`config.ini` gives `0:17179869184:0:64 at 29.000000, 0:17179869184:1:64 at
29.000000` and `executeLSQRequestsQueueSize=2`). The other row is `build/tpu-trace.yml` with
`vpu_lsq_request_entries: 1`, `vpu_spad_banks: 1` and
`vpu_spad_bandwidth_gb_per_s: 32`, on the same binary. The binaries were built
with the toolchain of `setup/versions.env`; the cycle counts depend on the
built binary.
</details>

### Two more integer units

The pool has six `IntAlu` units (`MinorDefaultIntFU`, one cycle): four in the
two scalar groups, and two more last in the pool (`funcUnits45` and `46`), so
every unit before them keeps its index in the statistics. PyTorchSim's pool
has the four.

Why: an RVV load has no immediate offset, so a compiled loop steps a pointer
with an `addi` for each access. In gem5's Minor CPU an `addi` finishes in a
cycle but holds its unit until it commits, and commit is in order. Behind an
older vector load that has not committed, finished `addi`s hold all the
integer units; the next `addi` waits, and the in-order issue waits with it.
This is a compensation for the CPU not being a VLIW machine, not a fact of the
v6e.

```
vle32.v v1, (t3)    ┐
addi    t3, t3, 128 │  tests/tpu/addresses.S: such a pair 64 times, over eight pointers
vle32.v v2, (a1)    │
addi    a1, a1, 128 ┘
```

Cycles of the window, with 4, 5 and 6 integer units:

```
                       4 units   5 units   6 units (this machine)
addresses.S              93        88        85
loads.S, 128 B apart     92        89        85
loads.S, 64 B apart      58        55        51
```

<details><summary>Reproduce</summary>

The 6-unit column: `machine.py -c addresses` and `-c loads` on
`build/libtpu.so` with `--machine-config build/tpu-trace.yml` (`config.ini`
lists 6 `opClass=IntAlu`). The 4- and 5-unit
columns are `build/tpu-trace.yml` with `vpu_extra_int_units: 0`, or `1`, on the same binaries
(`numCycles` of the measured dumps). Built with the toolchain of
`setup/versions.env`.
</details>

`tests/tpu/run.sh` also runs `sfu.S` on this machine: the reader of a pop's
result issues 12 cycles after the pop, as on `examples/gem5_se.py`.

## Running the examples on this page

All of `tests/tpu` runs with `tests/tpu/run.sh [build-dir [spike [pk [gem5.opt [qemu-riscv64]]]]]`.
It leaves each gem5 log as `<build>/tpu-<name>.gem5.log` and the Spike outputs
under `<build>/tpu-functional/`.
The machines it runs on, `<build>/tpu-trace.yml`, `<build>/tpu-xlu.yml`,
`tpu-xlu_wide.yml`, `tpu-xlu_issue.yml` and `tpu-xlu_move.yml`, are
`examples/tpu/machine.yml` with the keys of the overlay of the same name in
`tests/tpu` in place of its own (`machine_over` of `scripts/sim.sh`); run
`tests/tpu/run.sh` once, or make one with
`machine_over examples/tpu/machine.yml tests/tpu/xlu.yml > build/tpu-xlu.yml`.

A program of `tests/tpu` on gem5, as the traces on this page were made
(`scripts/sim.sh` gives `rv_program`, `spike_run` and `gem5_run`):

```
source scripts/sim.sh build
rv_program tests/tpu/xlu.S xlu
gem5_run m5out build/libtpu.so build/tpu-xlu.yml xlu --max-ticks 100000000 | grep '^\[cp\]'
grep '\.cp\.' m5out/stats.txt                      # the statistics
```

The examples not in `tests/tpu` use three small programs, below. Build them as
the tests build theirs (`rv_program` for assembly; `tests/tpu/functional/run.sh`
for C), and run them as the tests run theirs. `spike_run` puts its options
before `pk`, so a program with arguments is run with `spike` written out:

```
clang --target=riscv64 -march=rv64gcv_xsfvcp -c tests/tpu/functional/kernels.S -o kernels.o
riscv64-unknown-elf-gcc -O1 -Wall -Werror -static -march=rv64gc -mabi=lp64d \
    -Wl,--section-start=pytorchsim_compute_kernel=0x2000000 -Itests/tpu/functional show.c kernels.o -o show
spike --extlib=build/libtpu.so --isa=rv64gcv_zfh_xcoprocessor \
    --machine-config=tests/tpu/functional/machine.yml --kernel-addr=2000000:2100000 pk show xlu

rv_program eup.S eup
riscv64-unknown-elf-objdump -d eup | awk '/<main>:/,/ret/' | grep sf.vc     # the sfu_push and sfu_pop words
gem5_run m5out build/libtpu.so build/tpu-trace.yml eup --max-ticks 100000000 | grep '^\[cp\]'
```

<details><summary>eup.S</summary>

```asm
# Two EUP pushes of a group of eight registers each, then their two pops.
    .option norvc
    .text
    .globl main
main:
    li      t0, 64
    vsetvli t0, t0, e32, m8, ta, ma
    .rept 16
    nop
    .endr
    .balign 64
    sf.vc.vv  0x3, 0x0, v8, v8
    sf.vc.vv  0x3, 0x0, v16, v16
    sf.vc.v.x 0x3, 0x0, v24, zero
    sf.vc.v.x 0x3, 0x0, v24, zero
    li      a0, 0
    ret
```
</details>

<details><summary>mvin.S</summary>

```asm
# One mvin: on a machine description without vpu_spad_size_kb_per_lane.
    .option norvc
    .text
    .globl main
main:
    li      a0, 0
    li      a1, 0
    .insn r 0x2b, 3, 2, x0, a0, a1
    li      a0, 0
    ret
```
</details>

<details><summary>show.c</summary>

```c
// Small value examples for examples/tpu/README.md, on tests/tpu/functional/kernels.S and machine.yml (4 lanes).
// Usage: show xlu | pack | <refusal>
#include "common.h"

kernel k_cross_pop_32, k_cross_fold_max, k_cross_fold_sum, k_cross_fold_min, k_cross_fold_argmax, k_cross_fold_argmin,
    k_pack, k_eup_pop_32, k_cross_set_pattern;
kernel_with k_cross_push_32;

static float *f(unsigned lane, unsigned long off) { return (float *)spad(lane, off); }
static uint32_t *u(unsigned lane, unsigned long off) { return (uint32_t *)spad(lane, off); }

#define X 4096ul
#define Y 8192ul
#define P 12288ul

static void print_rows(const char *what, unsigned long n) {
  printf("%s\n", what);
  for (unsigned lane = 0; lane < LANES; lane++) {
    printf("  lane %u:", lane);
    for (unsigned long i = 0; i < n; i++) printf(" %g", f(lane, Y)[i]);
    printf("\n");
  }
}
static void print_words(const char *what, unsigned long n) {
  printf("%s\n", what);
  for (unsigned lane = 0; lane < LANES; lane++) {
    printf("  lane %u:", lane);
    for (unsigned long i = 0; i < n; i++) printf(" %u", u(lane, Y)[i]);
    printf("\n");
  }
}

int main(int argc, char **argv) {
  const char *which = argc == 2 ? argv[1] : "";
  if (!strcmp(which, "xlu")) {
    for (unsigned lane = 0; lane < LANES; lane++)
      for (unsigned k = 0; k < 4; k++) u(lane, X)[k] = 10 * lane + k, u(lane, P)[k] = LANES - 1 - lane;
    for (unsigned lane = 0; lane < LANES; lane++) memcpy(u(lane, Y), u(lane, X), 16);
    print_words("tile: element k of lane L is 10 L + k", 4);
    k_cross_push_32(spad(0, X), 0, 4, 0, 0);
    k_cross_pop_32(0, spad(0, Y), 4);
    print_words("field 0 (none)", 4);
    k_cross_push_32(spad(0, X), 0, 4, 4, 0);
    k_cross_pop_32(0, spad(0, Y), 4);
    print_words("field 4 (exchange)", 4);
    k_cross_push_32(spad(0, X), 0, 4, 8, 0);
    k_cross_pop_32(0, spad(0, Y), 4);
    print_words("field 8 (shuffle before: every lane reads lane 0)", 4);
    k_cross_set_pattern(spad(0, P), 0, 4);
    k_cross_push_32(spad(0, X), 0, 4, 16, 0);
    k_cross_pop_32(0, spad(0, Y), 4);
    print_words("field 16 (shuffle before by pattern: lane L reads lane 3 - L)", 4);
    for (unsigned lane = 0; lane < LANES; lane++)
      for (unsigned k = 0; k < 4; k++) f(lane, X)[k] = (float)(10 * lane + k);
    k_cross_fold_max(spad(0, X), 0, 4);
    k_cross_pop_32(0, spad(0, Y), 4);
    print_rows("xlu_push_reduce field 0 (max), the same tile as singles", 4);
    k_cross_fold_sum(spad(0, X), 0, 4);
    k_cross_pop_32(0, spad(0, Y), 4);
    print_rows("xlu_push_reduce field 1 (sum)", 4);
    k_cross_fold_min(spad(0, X), 0, 4);
    k_cross_pop_32(0, spad(0, Y), 4);
    print_rows("xlu_push_reduce field 2 (min)", 4);
    k_cross_fold_argmax(spad(0, X), 0, 4);
    k_cross_pop_32(0, spad(0, Y), 4);
    print_words("xlu_push_reduce field 3 (argmax)", 4);
    k_cross_fold_argmin(spad(0, X), 0, 4);
    k_cross_pop_32(0, spad(0, Y), 4);
    print_words("xlu_push_reduce field 4 (argmin)", 4);
  } else if (!strcmp(which, "pack")) {
    static const uint32_t IN[4] = {0x3f808000, 0x3f818000, 0x7f800001, 0x3f808001};
    for (unsigned lane = 0; lane < LANES; lane++) memcpy(u(lane, X), IN, sizeof IN);
    k_pack(spad(0, X), spad(0, Y), 2);
    printf("pack of 0x%08x 0x%08x (vs2) and 0x%08x 0x%08x (vs1): words 0x%08x 0x%08x\n", IN[0], IN[1], IN[2], IN[3],
           u(0, Y)[0], u(0, Y)[1]);
  } else if (!strcmp(which, "xlu-65535")) {
    for (unsigned n = 0; n < 1100; n++) k_cross_push_32(spad(0, X), 0, 64, 0, 0);
  } else if (!strcmp(which, "xlu-kind")) {
    k_cross_push_32(spad(0, X), 0, 4, 0, 0);
    k_cross_fold_sum(spad(0, X), 0, 4);
  } else if (!strcmp(which, "sfu-pop")) {
    k_eup_pop_32(0, spad(0, Y), 64);
  } else {
    puts("usage: show xlu | pack | xlu-65535 | xlu-kind | sfu-pop");
    return 2;
  }
  puts("it ran");
  return 0;
}
```
</details>

<details><summary>Where the numbers on this page come from</summary>

Every trace line, cycle count, statistic and message above is from a run of
the `cp-engine` tree as built on 2026-10-24, in the environment image of
[setup/](../../setup) (`setup/versions.env`: gem5 `vcix-v0.3.5`, Spike
`751354f`, pk `9435c61`, the riscv-gnu-toolchain of 2026.08.27: clang 22, GCC
16.1.0), with the commands of this section. The gem5 runs of `tests/tpu`'s
programs use `examples/gem5_se.py` unless the text names the machine
(`examples/tpu/gem5/machine.py`).
</details>
