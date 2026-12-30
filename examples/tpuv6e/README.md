# tpuv6e

A TPU v6e as one model: `libtpuv6e.so`, model name `tpuv6e`.

It has seven units. Six of them are the tpu example's units, shared as they
are: the EUP's unit, the one-cycle instructions and two numbered cross-lane
units ([`examples/tpu/README.md`](../tpu/README.md) says how they work). The
seventh is the matrix unit `tpu::Mxu` (`examples/tpu/mxu.hpp`) in the v6e's
shape, which the tpu model does not have.

This README covers what is the v6e's own:

- [the matrix unit](#the-matrix-unit): `vmatprep`, `vmatpush`, `vmatmul`, `vpop`;
- [the EUP](#the-eup-sfu_push-and-sfu_pop): `sfu_push` and `sfu_pop`;
- [the gem5 machine](#the-gem5-machine) PyTorchSim measures it on.

How a model plugs into gem5 and Spike, and what a unit's `insns()`, its
blocks (`cp::Port`, `cp::Queue`, `cp::Pipeline`), `complete` and `fail` mean,
is in the [root README](../../README.md).

```mermaid
flowchart LR
  cpu["CPU<br/>gem5 Minor or Spike"] -->|"custom-1, custom-2"| m["libtpuv6e.so<br/>Tpuv6e (cp::Model)"]
  m --> sfu["TPUV6E_SFU<br/>sfu_push, sfu_pop"]
  m --> misc["TPUV6E_MISC<br/>vlane_idx, compute, pack, unpack<br/>mvin, mvout, the DMA's"]
  m --> xlu["TPUV6E_XLU, TPUV6E_XLU1<br/>xlu_push, xlu_set_pattern,<br/>xlu_push_reduce, xlu_pop"]
  m --> mxu["TPUV6E_MXU<br/>vmatprep, vmatpush,<br/>vmatmul, vpop"]
```

## A program for libtpuv6e.so is not a program for libtpu.so

`libtpu.so` has no matrix unit, so none of its units owns the matrix unit's
encodings (`vmatmul`, `vmatpush`, `vmatprep`, `vpop`;
`examples/tpu/mxu.hpp:207-210`). On it they are illegal instructions, as `vexp`
is (`tests/tpu/run.sh`, "a special function that is gone").

## Units

`tpuv6e.cc` is a `cp::Model` holding seven
units as members. Each is built with the name its statistics report
(`tpuv6e.cc:24-38`):

- `tpu::Sfu` (`examples/tpu/sfu.hpp`), reported as `TPUV6E_SFU`;
- `tpu::Misc` (`examples/tpu/misc.hpp`), reported as `TPUV6E_MISC`;
- two `tpu::Xlu` (`examples/tpu/xlu.hpp`), numbered 0 and 1 and reported as
  `TPUV6E_XLU` and `TPUV6E_XLU1`. A push names its
  unit in rd[3:0], a pop in rs2;
- `tpu::Mxu` (`examples/tpu/mxu.hpp`), reported as `TPUV6E_MXU`.

The headers are included as `tpu/<unit>.hpp`; the build adds `examples` to
the include path (`CMakeLists.txt:24`). The model sets no value of its own:
the matrix unit's shape, like every timing and size, is the machine
description's, and a key it leaves out is refused at `configure`. The v6e's
shape, as the tests' machines state it (`tests/tpuv6e/mxu.yml`):

```yaml
# 256 x 256 on 128 lanes, so an operand is two registers; two MXU slots a bundle, shared by its MXUs; a word of
# two 16-bit rows a cycle, and four int8 rows.
tpu_mxu_registers: 2
tpu_mxu_issue_slots: 2
tpu_mxu_macs_per_pe: {bf16: 1, int8: 2, fp8: 1}
```

The machine must state `tpu_xlu_units: 2`, the model's XLU count (the compiler
reads it to spread lane reduces over them); without it, or with another number,
the run stops before anything is issued.

gem5 reports each unit's counters (`cp::Model::counters`, `src/cp.cc`):
`TPUV6E_SFU.instructions`, `TPUV6E_MISC.instructions`, `bytes_in` and
`elements_in_flight` of each of `TPUV6E_XLU` and `TPUV6E_XLU1`, `TPUV6E_MXU.rows`, `rows_in_flight` and
`active_cycles`. A unit's widths, `insns()`, queues and pipelines are no
statistic. The order you see them in depends on who lists them:

- The descriptor's statistics are in the model's order: SFU, MISC, XLU, XLU1, MXU, then one
  commit count per encoding; each entry carries its capacity.
  `tests/tpuv6e/ports.cc` reads it with no simulator.
- gem5's `stats.txt` sorts the groups by name. Lines from the `mxu.S` run
  [below](#a-cycle-walk-teststpuv6emxus):
  ```
  system.cpu.executeFuncUnits.funcUnits8.cp.TPUV6E_MXU.rows            8                       # rows, at most 2 a cycle (Count)
  system.cpu.executeFuncUnits.funcUnits8.cp.TPUV6E_MXU.rows_in_flight          120                       # rows_in_flight (Count)
  system.cpu.executeFuncUnits.funcUnits8.cp.TPUV6E_MXU.active_cycles           18                       # active_cycles (Count)
  system.cpu.executeFuncUnits.funcUnits8.cp.committed.vmatmul            1                       # vmatmul (Count)
  system.cpu.executeFuncUnits.funcUnits8.cp.committed.vmatpush            1                       # vmatpush (Count)
  system.cpu.executeFuncUnits.funcUnits8.cp.committed.vmatprep            2                       # vmatprep (Count)
  system.cpu.executeFuncUnits.funcUnits8.cp.committed.vpop            4                       # vpop (Count)
  ```
  `TPUV6E_MXU.rows` counts rows into the arrays, at most two a cycle
  (capacity 2): 8 rows are 4 cycles of pure streaming. `active_cycles` counts
  the cycles some line holds a row, head and tail included: 4 + 15 - 1.

## The matrix unit

### The picture

An array is a grid of weights, `2 x vpu_num_lanes` columns wide and as many
depths deep. On 128 lanes it is 256 x 256. The tests use 4 lanes,
so 8 x 8.

A register has one column per lane, so one register holds only half of the
columns. An operand is two registers: `vmatprep` brings the upper half and
holds it; the `vmatpush` or `vmatmul` after it brings the lower half and
takes the held one.

```
            vmatprep W ─┐ (upper columns, held)
            vmatpush ───┴─> STAGED weights ──(a vmatmul that latches)──> ACTIVE weights
                                                                              │
 vmatprep I ─┐ (upper half of each input row, held)                           │ x
 vmatmul  ───┴─> input queue ──a word a cycle──> delay line ──────────────────┘
                 array<i>_input                  array<i>_line, tpu_mxu_delay_cycles stages
                                                        │
                                      each result row goes into BOTH output queues
                                            ┌───────────┴────────────┐
                                     array<i>_lower            array<i>_upper
                                            │                        │
                                     vpop, field 0            vpop, field 4
```

The machine can have several such arrays (`tpu_mxu_units`). Each
array has its own held halves, weights, queues and delay line (`Array`,
`mxu.hpp:145-194`).

### The four instructions

All four are `custom-2` words with funct3 `011`. The field at 19:15 is the
instruction's immediate. The array number goes in a field that names no
register: `rd` (11:7) for `sf.vc.iv`, `rs2` (24:20) for `sf.vc.v.i`. Two
words from `tests/tpuv6e/mxu_arrays.S`, as `llvm-objdump` prints them:

```
 2a11b0db   sf.vc.iv  0x2, 0x1, v1, 0x3       vmatprep, array 1

  31     26 25 24   20 19   15 14 12 11    7 6       0
 ┌─────────┬──┬───────┬───────┬─────┬───────┬─────────┐
 │ 001010  │1 │ 00001 │ 00011 │ 011 │ 00001 │ 1011011 │
 └─────────┴──┴───────┴───────┴─────┴───────┴─────────┘
  sf.vc.iv 2    vs2=v1  field 3       rd = array 1

 081031db   sf.vc.v.i 0x2, 0x1, v3, 0x0       vpop, array 1

 ┌─────────┬──┬───────┬───────┬─────┬───────┬─────────┐
 │ 000010  │0 │ 00001 │ 00000 │ 011 │ 00011 │ 1011011 │
 └─────────┴──┴───────┴───────┴─────┴───────┴─────────┘
  sf.vc.v.i 2   rs2 =   field 0       vd=v3
                array 1
```

With one array both fields are 0, so a program for one array runs unchanged
on a machine of more.

The field at 19:15 (`mxu.hpp:39-42`: `FORMAT = 0x3, SECOND = 0x4, LATCH =
0x4, DEPTH = 0x18`):

```
 bit:      4  3  2  1  0
          └─┬─┘  │  └─┬─┘
            │    │    └── [1:0] format: 1 four int8, 2 four 8-bit floats
            │    │                       (E5M2 under rd[4], else E4M3), 3 two bfloat16;
            │    │                       0 (singles) is no operand format and faults;
            │    │                       vpop: 0 writes singles, 1 int32 (of int8 inputs)
            │    └─────── [2]   vmatprep: 0 weights, 1 inputs
            │                   vmatmul:  1 latch the staged weights first
            │                   vpop:     0 lower columns, 1 upper columns
            └──────────── [4:3] vmatpush: 1 first half of the depth, 2 second half
                          vpop:  [3] each row plus the next array's (vpop.add)
```

What each instruction does:

- **`vmatprep`** (`sf.vc.iv 2`): holds the upper half of one operand, weights
  or inputs, until the next `vmatpush` (weights) or `vmatmul` (inputs) takes
  it (`mxu.hpp:277-280`).
- **`vmatpush`** (`sf.vc.iv 1`): with the held upper half, writes one weight
  per row in every column into the staged weights, in the half of the depth
  that [4:3] names. Nothing enters the array (`mxu.hpp:283-299`).
- **`vmatmul`** (`sf.vc.iv 0`): with the held upper half, sends the input
  rows into the array. Each column computes its active weights times the row.
  With [2] set it first copies the staged weights into the active ones
  (`mxu.hpp:302-314`).
- **`vpop`** (`sf.vc.v.i 2`): takes exactly `vl` result rows of one half of
  the columns, as singles. Row i goes to element i of `vd`; lane l gets
  column l of that half (`mxu.hpp:255-260`). With [3] set each row is its
  array's plus the next array's, int32 or singles, the v6e's `vpop.add` of
  mxu0 and mxu1; both arrays' pop slots are taken (`tests/tpuv6e/functional`, `arrays-add`).

The fields the tests use, decoded:

```
 sf.vc.iv  0x2, 0, v1, 3    vmatprep  bfloat16, weights
 sf.vc.iv  0x2, 0, v1, 7    vmatprep  bfloat16, inputs
 sf.vc.iv  0x1, 0, v1, 11   vmatpush  bfloat16, first half of the depth   (11 = 0b01011)
 sf.vc.iv  0x0, 0, v1, 7    vmatmul   bfloat16, latches
 sf.vc.iv  0x0, 0, v1, 3    vmatmul   bfloat16, does not latch
 sf.vc.v.i 0x2, 0, v2, 0    vpop      lower columns
 sf.vc.v.i 0x2, 0, v3, 4    vpop      upper columns
```

### Words and rows

Every element is a word of 32 bits (`vsetvli ... e32`). The format says how
many rows a word holds (`mxu.hpp:43`, `315-333`):

```
 format 3 (bfloat16):  │ row 2w+1 (bits 31:16) │ row 2w (15:0) │   2 rows a word
 format 1 (int8):      │ rows 4w+3 .. 4w, a byte each          │   4 rows a word
 format 2 (8-bit float): │ rows 4w+3 .. 4w, a byte each        │   4 rows a word
 format 0 (single):    refused: "format 0 (singles) is not an operand format"
```

So the `vl = 4` words of bfloat16 in `mxu.S` are 8 rows. A `vpop` returns
singles (its format 0, `e32`) or int32 (its format 1): its format is what it
writes, not an operand's.

### Weights: staged and active, a worked example

Two rules (`mxu.hpp:283-299`, `303-307`):

1. A `vmatpush` of n rows writes the **staged** weights, in one half of the
   depth. What that half held moves down n depths; what passes the half's
   last depth is gone; the new rows take the top, row r at depth r. The other
   half is untouched. The staged weights are zeros at the first push.
2. A `vmatmul` computes with the **active** weights. One that latches first
   copies the staged weights, whole, into the active ones.

Rule 1 is why a tile is pushed deepest first, as `mxu.c` does: the last push
lands on top, and the half ends up holding the tile in order.

The example below runs on Spike with 4 lanes (an 8 x 8 array). The weight
at depth k, column c is `W[k][c] = 10 * (k + 1) + c`, so row k of W reads
`10(k+1)`, `10(k+1)+1`, ... After each step a latching `vmatmul` multiplies
nine input rows, in words of two rows (a tenth row of zeros fills the last):
the eight rows of the identity, then a row of ones. Identity
row r times the weights is the weights at depth r. So the output prints the
active weights depth by depth, and the last line sums each column.

```
1. vmatpush of W rows 2-3 to the first half; vmatmul latches
  depth 0:   30   31   32   33   34   35   36   37      <- the first push lands on top
  depth 1:   40   41   42   43   44   45   46   47
  depth 2:    0    0    0    0    0    0    0    0      <- zeros: nothing pushed here yet
  depth 3:    0    0    0    0    0    0    0    0
  depth 4:    0    0    0    0    0    0    0    0
  depth 5:    0    0    0    0    0    0    0    0
  depth 6:    0    0    0    0    0    0    0    0
  depth 7:    0    0    0    0    0    0    0    0
  ones   :   70   72   74   76   78   80   82   84
2. vmatpush of W rows 0-1 to the first half; vmatmul latches
  depth 0:   10   11   12   13   14   15   16   17      <- the new rows on top
  depth 1:   20   21   22   23   24   25   26   27
  depth 2:   30   31   32   33   34   35   36   37      <- the old rows moved down by 2
  depth 3:   40   41   42   43   44   45   46   47
  depth 4:    0    0    0    0    0    0    0    0
  depth 5:    0    0    0    0    0    0    0    0
  depth 6:    0    0    0    0    0    0    0    0
  depth 7:    0    0    0    0    0    0    0    0
  ones   :  100  104  108  112  116  120  124  128
3. vmatpush of rows 6-7, then 4-5, to the second half; vmatmul latches
  depth 0:   10   11   12   13   14   15   16   17
  depth 1:   20   21   22   23   24   25   26   27
  depth 2:   30   31   32   33   34   35   36   37
  depth 3:   40   41   42   43   44   45   46   47
  depth 4:   50   51   52   53   54   55   56   57      <- the second half, in order
  depth 5:   60   61   62   63   64   65   66   67
  depth 6:   70   71   72   73   74   75   76   77
  depth 7:   80   81   82   83   84   85   86   87
  ones   :  360  368  376  384  392  400  408  416
4. vmatpush of two rows 100+c, 190+c to the first half; vmatmul does not latch
  depth 0:   10   11   12   13   14   15   16   17      <- unchanged: the push went to
  ...                                                       the staged weights only
  depth 7:   80   81   82   83   84   85   86   87
  ones   :  360  368  376  384  392  400  408  416
5. the same vmatmul, latching
  depth 0:  100  101  102  103  104  105  106  107
  depth 1:  190  191  192  193  194  195  196  197
  depth 2:   10   11   12   13   14   15   16   17      <- moved down by 2
  depth 3:   20   21   22   23   24   25   26   27      <- the 30s and 40s fell off the half
  depth 4:   50   51   52   53   54   55   56   57      <- the second half is untouched
  depth 5:   60   61   62   63   64   65   66   67
  depth 6:   70   71   72   73   74   75   76   77
  depth 7:   80   81   82   83   84   85   86   87
  ones   :  580  588  596  604  612  620  628  636
```

Step 4 is how the v6e overlaps tiles: the next tile is pushed between the
`vmatmul`s of the one in use, and the first `vmatmul` that latches switches
to it.

A tile 128 deep on the v6e (K = 128, half the depth) pushes only the first
half and brings zeros in the upper half of its inputs. The second half keeps
old weights, but they meet only zeros. `tests/tpuv6e/functional/mxu.c`
checks this case, the tile-between-`vmatmul`s case and both v6e orders
below against a C formula, in bfloat16, int8 and the 8-bit floats.

<details><summary>Reproduce (the program, built with the test's kernels)</summary>

`mxu_walk.c`, in a scratch directory. It uses the kernels of
`tests/tpuv6e/functional/kernels.S` (each takes lane 0's scratchpad address,
the element count and the field) and `tests/tpu/functional/common.h`.

```c
#include "common.h"

kernel_with k_mxu_matmul_32, k_mxu_push_32, k_mxu_prep_32, k_mxu_pop_32;

enum { BF16 = 3, INPUTS = 4, LATCH = 4, UPPER = 4, PUSH1 = 8, PUSH2 = 16 };
#define W 8u
#define IN 0ul
#define LO 4096ul
#define HI 8192ul

// rows of the matrix as bfloat16, a column per lane: the lower columns (0-3) or the upper ones (4-7).
static void place(float (*m)[W], unsigned rows, unsigned first) {
  for (unsigned lane = 0; lane < LANES; lane++)
    for (unsigned r = 0; r < rows; r++) {
      uint32_t bits;
      memcpy(&bits, &m[r][first + lane], sizeof bits);
      *(uint16_t *)spad(lane, IN + 2 * r) = (uint16_t)(bits >> 16);
    }
}
// An operand: vmatprep of its upper columns, then `lower` with its lower columns; two rows a word.
static void operand(kernel_with *lower, float (*m)[W], unsigned rows, unsigned prep_field, unsigned field) {
  place(m, rows, LANES);
  k_mxu_prep_32(spad(0, IN), 0, rows / 2, prep_field, 0);
  place(m, rows, 0);
  lower(spad(0, IN), 0, rows / 2, field, 0);
}
static float weights[W][W], in[W + 2][W];

static void show(const char *what, unsigned field) {
  operand(k_mxu_matmul_32, in, W + 2, BF16 | INPUTS, BF16 | field);
  k_mxu_pop_32(0, spad(0, LO), W + 1, 0, 0);
  k_mxu_pop_32(0, spad(0, HI), W + 1, UPPER, 0);
  printf("%s\n", what);
  for (unsigned r = 0; r <= W; r++) {
    printf(r < W ? "  depth %u:" : "  ones   :", r);
    for (unsigned c = 0; c < W; c++) printf(" %4g", (double)*(float *)spad(c % LANES, (c < LANES ? LO : HI) + 4 * r));
    printf("\n");
  }
}

int main(void) {
  for (unsigned k = 0; k < W; k++)
    for (unsigned c = 0; c < W; c++) weights[k][c] = 10.0f * (k + 1) + c;
  for (unsigned r = 0; r < W; r++) in[r][r] = 1;
  for (unsigned c = 0; c < W; c++) in[W][c] = 1;

  operand(k_mxu_push_32, weights + 2, 2, BF16, BF16 | PUSH1);   // depths 2 and 3 first
  show("1. vmatpush of W rows 2-3 to the first half; vmatmul latches", LATCH);
  operand(k_mxu_push_32, weights + 0, 2, BF16, BF16 | PUSH1);   // then depths 0 and 1
  show("2. vmatpush of W rows 0-1 to the first half; vmatmul latches", LATCH);
  operand(k_mxu_push_32, weights + 6, 2, BF16, BF16 | PUSH2);
  operand(k_mxu_push_32, weights + 4, 2, BF16, BF16 | PUSH2);
  show("3. vmatpush of rows 6-7, then 4-5, to the second half; vmatmul latches", LATCH);
  static float big[2][W];
  for (unsigned c = 0; c < W; c++) big[0][c] = 100 + c, big[1][c] = 190 + c;
  operand(k_mxu_push_32, big, 2, BF16, BF16 | PUSH1);
  show("4. vmatpush of two rows 100+c, 190+c to the first half; vmatmul does not latch", 0);
  show("5. the same vmatmul, latching", LATCH);
  return 0;
}
```

Built and run as `tests/tpuv6e/functional/run.sh` builds and runs `mxu.c`:

```
clang --target=riscv64 -march=rv64gcv_xsfvcp -c tests/tpuv6e/functional/kernels.S -o kernels.o
riscv64-unknown-elf-gcc -O1 -Wall -Werror -static -march=rv64gc -mabi=lp64d -Wl,--section-start=pytorchsim_compute_kernel=0x2000000 \
    -I tests/tpu/functional mxu_walk.c kernels.o -o mxu_walk
spike --extlib=build/libtpuv6e.so --isa=rv64gcv_zfh_xcoprocessor --machine-config=tests/tpu/functional/machine.yml \
    --kernel-addr=2000000:2100000 pk mxu_walk
```

Step 4 prints all eight depths; above, depths 1 to 6 are left out. They are
the same as in step 3.
</details>

### Held halves and the v6e's two orders

Each array holds one upper half of the weights and one of the inputs, apart.
A held half waits through any instructions in between, the other operand's
included, until its own `vmatpush` or `vmatmul` takes it. So the unit runs
the two orders the v6e's bundles issue (bundle number: op; quoted and run in
`tests/tpuv6e/functional/mxu.c`):

```mermaid
sequenceDiagram
  participant P as program
  participant W as held weights' half
  participant I as held inputs' half
  Note over P,I: order 1: the inputs' half waits under the weights' pushes
  P->>W: 43 vmatprep.subr (weights)
  P->>I: 44 vmatprep.mubr (inputs)
  W->>P: 45 vmatpush2 takes the weights' half
  Note over W: more vmatprep.subr / vmatpush2 pairs
  I->>P: 64 vmatmul.mubr.vlgmr takes the inputs' half, latches
  Note over P,I: order 2: the weights' half waits under a vmatmul
  P->>W: 63 vmatprep.subr (the next tile's weights)
  P->>P: 64 vmatmul.vlgmr computes with the tile before
  W->>P: 65 vmatpush1 takes the weights' half
```

`mxu.c` runs both orders and checks every result:

```
mxu: 912 of 912 elements as the formula says
mxu arrays: 176 of 176 elements as the formula says
```

The second line is the same kind of check on `tpu_mxu_units: 2`: each array
its own tile and held halves, array 1 popped before array 0
(`tests/tpuv6e/functional/run.sh`).

A second `vmatprep` of an operand whose held half is still untaken waits at
the head of `insns()` (`mxu.hpp:219`). In an in-order program nothing can
take that half any more, so the program stops there. On Spike:

```
cp: vmatprep waits, and nothing in its unit moves any more: on Spike, which runs each instruction to its end before the next, it never ends
```

(`tests/tpuv6e/functional/run.sh`: the cases `prep-weights` and
`prep-inputs` of `mxu.c`.)

### Timing

#### Issue slots

An instruction is accepted into `insns()` at its issue; the unit accepts up
to `tpu_mxu_issue_slots + tpu_mxu_units` a cycle (`mxu.hpp:74`). From the next cycle it is
carried out whole at the head, in program order, when its slots, its rows and
its room allow; several heads can go in one cycle (`mxu.hpp:90-95`,
`239-275`). The slots, per cycle (`mxu.hpp:77`, `146-149`, `265-270`):

```
 shared by all arrays:    [ MXU slot ] [ MXU slot ]       vmatprep, vmatpush, vmatmul  (issue, tpu_mxu_issue_slots wide)
 each array, each cycle:  [ weights ]  [ inputs ]  [ pop ]
                           vmatprep W   vmatprep I   vpop   (weight_issue, input_issue, pop_issue)
                           vmatpush     vmatmul
```

Pushes and pops of one array may be further apart than a cycle: `tpu_mxu_push_cycles`,
`tpu_mxu_xpose_push_cycles` and `tpu_mxu_pop_cycles`
([keys](#keys-read-from-the-machine-description)).

So one array can take a weights' instruction, an inputs' instruction and a
`vpop` in one cycle. These follow the v6e's bundles: two MXU slots shared by
its MXUs (`tpu_mxu_issue_slots: 2`), and a `vpop` of an MXU in the same bundle as a
`vmatmul` of that MXU (`vpop.mxu1` with `vmatmul.mxu1`, cited in
`tests/tpuv6e/mxu_slots.S`).

#### Rows through the array

A `vmatmul` puts all its rows in its array's input queue at once, the first
row of each word tagged with the word's rows (`mxu.hpp:302-312`). One **word**
a cycle leaves the queue into the delay line, when the unit's input port,
`TPUV6E_MXU.input`, has room for its rows: `2 x tpu_mxu_units` a cycle
(`tpu_mxu_registers` times `tpu_mxu_macs_per_pe` bf16; `Array::flow`). So rows of 16 bits enter two a
cycle. Each `vmatmul`'s rows enter at their own format's rate.

After `tpu_mxu_delay_cycles` stages a word leaves the line into **both**
output queues of its array (`Array::flow`, `mxu.hpp:165-173`). A `vpop`
takes from its own half's queue.

The line moves all together or not at all. It holds still only while its
finished head cannot leave: when either output queue has less room than the
head's rows (`mxu.hpp:166-169`; the pipeline's rule,
`cp::Pipeline` in `include/cp/pipeline.hpp`):

```cpp
if (line.length()) {
  const uint32_t rows = line.front().rows;
  if (lower.available() >= rows && (!upper || upper->available() >= rows)) {
    Word w = line.pop();
    ...
```

#### A cycle walk: `tests/tpuv6e/mxu.S`

4 lanes (an 8 x 8 array, 15 stages in the line), queues of 8
(`tests/tpuv6e/mxu.yml`). The program pushes one weight operand, sends one
input of 4 words of bfloat16 (8 rows), then pops 4 rows at a time, lower and
upper by turns. The `[cp]` trace on gem5:

```
[cp] issue vmatprep: the first, input queue 0, output queues 0 and 0
[cp] issue vmatpush: 0 cycles after the last issue, 1 in flight, input queue 0, output queues 0 and 0
[cp] commit vmatprep: 1 cycles after its issue
[cp] issue vmatprep: 1 cycles after the last issue, 1 in flight, input queue 0, output queues 0 and 0
[cp] issue vmatmul: 0 cycles after the last issue, 2 in flight, input queue 0, output queues 0 and 0
[cp] commit vmatpush: 2 cycles after its issue
[cp] commit vmatprep: 1 cycles after its issue
[cp] issue vpop: 1 cycles after the last issue, 1 in flight, input queue 0, output queues 0 and 0
[cp] issue vpop: 0 cycles after the last issue, 2 in flight, input queue 0, output queues 0 and 0
[cp] commit vmatmul: 2 cycles after its issue
[cp] issue vpop: 1 cycles after the last issue, 2 in flight, input queue 8, output queues 0 and 0
[cp] issue vpop: 0 cycles after the last issue, 3 in flight, input queue 8, output queues 0 and 0
[cp] commit vpop: 19 cycles after its issue
[cp] commit vpop: 20 cycles after its issue
[cp] commit vpop: 20 cycles after its issue
[cp] commit vpop: 21 cycles after its issue
```

An issue line gives the cycles since the issue before it, how many issued
instructions have not committed, and the rows in the array's input queue and
in its lower and upper output queues **as the instruction is accepted**, after
that cycle's tick: the rows an earlier instruction put in that cycle count,
its own never do (`machine.hpp:68-80`; `mxu.hpp:99-109`). A commit line gives
the cycles since its issue.

The same run, cycle by cycle (cycle 0 is the first issue):

```
 cycle        0      1      2      3      4   5   6   7  ...  19   20   21   22   23   24
 accepted     P U    P M    lo hi  lo hi
 carried out         P      U P    M
                     (W)      (I)  8 rows into the input queue
 line                              w0  w1  w2  w3 enter, a word of 2 rows a cycle
 out                                                      w0   w1   w2   w3   leave into both queues
 vpop done                                                     lo   hi   lo   hi

 P = vmatprep, U = vmatpush, M = vmatmul; lo / hi = vpop of the lower / upper columns
```

- Cycle 0: the weights' `vmatprep` and the `vmatpush` are accepted together
  (3 a cycle). Cycle 1: the `vmatprep` is carried out; the `vmatpush` needs
  the same weights' slot and waits (its commit, 2 cycles after its issue).
  The inputs' `vmatprep` and the `vmatmul` are accepted.
- Cycle 2: the `vmatpush` and the inputs' `vmatprep` go together, one slot
  each operand's; both MXU slots are spent, so the `vmatmul` waits. Cycle 3:
  the `vmatmul` puts its 8 rows in the input queue, where the two `vpop`s
  accepted in that cycle already see them (`input queue 8`).
- Cycles 4 to 7: a word of 2 rows a cycle enters the 15-stage line. Word 0
  leaves at 19 into both queues, visible at 20; word 1 at 21.
- The first `vpop` (lower, 4 rows = 2 words), at the head since 3, takes its
  rows at 21: 19 cycles after its issue. The upper `vpop` of the same cycle
  needs the array's pop slot and goes at 22. The second pair follow their
  words, at 23 and 24.

The gem5 statistics of the run: `TPUV6E_MXU` rows 8 (capacity 2),
rows_in_flight 120, active_cycles 18. That is 8 rows in, 2 rows a cycle with
one array, 8 rows x 15 cycles in the line, and the line busy from cycle 4 to 21.

<details><summary>Reproduce</summary>

```
clang --target=riscv64 -march=rv64gcv_xsfvcp -c tests/tpuv6e/mxu.S -o mxu.o
riscv64-unknown-elf-gcc -static mxu.o -o mxu
gem5.opt -d m5out examples/gem5_se.py --model build/libtpuv6e.so --config tests/tpuv6e/mxu.yml \
    --max-ticks 100000000 mxu > mxu.log 2>&1
grep '^\[cp\]' mxu.log
grep 'cp.TPUV6E_MXU' m5out/stats.txt
```
</details>

#### The delay line is a key

The same program with one key more. The first `vpop` is issued one cycle
after the `vmatmul`; its commit line reads:

```
 machine description                          first vpop, cycles after its issue
 tests/tpuv6e/mxu.yml (4 lanes)                19   (4 + 15)
 the same + tpu_mxu_delay_cycles: 4             8   (4 + 4)
 the same on 128 lanes, delay 511            515   (4 + 511)
```

The tests' machines state the array's width + depth - 1, that is
`4 x vpu_num_lanes - 1`: 15 on 4 lanes and 511 on 128. The 4
is the `vmatmul`'s wait for a slot, its rows reaching the queue, and the
second word's two cycles behind the first.

<details><summary>Reproduce</summary>

As above, with `--config` `machine_with tests/tpuv6e/mxu.yml
'tpu_mxu_delay_cycles: 4'` (`scripts/sim.sh`), and then that file with
`vpu_num_lanes: 128`, `tpu_mxu_queue_entries: 256`, `tpu_mxu_delay_cycles: 511`
and `tpu_xlu_bytes_per_cycle: 512`. The
first `vpop` commit lines:

```
[cp] commit vpop: 8 cycles after its issue
[cp] commit vpop: 515 cycles after its issue
```
</details>

#### A word a cycle: `tests/tpuv6e/mxu_rate.S`

Queues of 16. A `vmatmul` of 4 words of bfloat16 (8 rows), then a second one
of 4 words (8 rows) queued behind it, then weight pushes while the queue
drains. The input queue at each issue, from the trace:

```
 cycle  issue                     input queue at issue
  0     vmatprep W, vmatpush       0, 0
  1     vmatprep I, vmatmul (8 bf16 rows)     0, 0
  2     vmatprep I, vmatmul (8 bf16 rows)     0, 0
  3     vmatprep W, vmatpush       8, 8    <- the first vmatmul's rows, put in at 3
  4     vmatprep W, vmatpush       6, 6    <- 1 word (2 rows) has entered the line
  5     vpop                      12       <- 4 rows left + the second vmatmul's 8, put in at 5
  6     vpop, vpop                10, 10    <- bfloat16: 2 rows a cycle
  7     vpop                       8
  8     vpop                       6
  9     vpop                       4
```

The second `vmatmul` is carried out at 5, behind the second inputs' `vmatprep`
for the inputs' slot (its commit, 3 cycles after its issue). The six `vpop`s
are accepted early and wait at the head: the first four rows are two words, out
2 + 15 cycles after they entered, so the first `vpop` commits 16 cycles after
its issue, and the rows behind them two a cycle after (16, 16, 17, 17, 17, 17).

#### Program order at the head: `tests/tpuv6e/mxu_slots.S`

Two inputs. The first input's lower `vpop` comes before the second input's
`vmatmul` in the program. Both are accepted, in one cycle:

```
[cp] issue vmatmul: 1 cycles after the last issue, 2 in flight, input queue 8, output queues 0 and 0
[cp] issue vpop: 0 cycles after the last issue, 3 in flight, input queue 8, output queues 0 and 0
[cp] commit vpop: 19 cycles after its issue
[cp] commit vmatmul: 18 cycles after its issue
```

The heads go in program order, so the `vmatmul` (its slot free) waits behind
the `vpop` until that one has its 4 rows: 18 cycles. The `vpop` after it in
the program (the first input's upper half) goes in the `vmatmul`'s cycle,
through the pop slot. The same lines come on `examples/gem5_se.py` and on the
v6e machine.

#### Two arrays share two MXU slots: `tests/tpuv6e/mxu_arrays.S`

`tpu_mxu_units: 2`, queues of 8, on the v6e machine, whose CPU issues up to
12 instructions a cycle (`executeIssueLimit=12`), and the unit accepts 4. The
heads, by cycle, from the trace:

```
 cycle  accepted                                           carried out (array)           MXU slots
  0     vmatprep W (0), vmatpush (0), vmatprep W (1), vmatpush (1)
  1     vmatprep I (0), vmatprep I (1), vmatmul (0), vmatmul (1)   vmatprep W (0), vmatprep W (1)   2
  2     vpop lo (0)                                        vmatpush (0),   vmatpush (1)     2
  3     vpop lo (1), vpop hi (0)                           vmatprep I (0), vmatprep I (1)   2
  4     vpop hi (1)                                        vmatmul (0),    vmatmul (1)      2
 22-24                                                     the four vpops, 20 cycles after each one's issue
```

The commit lines say it: the `vmatpush`es commit 2 and 3 cycles after their
issue, the inputs' `vmatprep`s 2 and 3, the `vmatmul`s 3 and 4, every `vpop`
20. On `examples/gem5_se.py`, whose CPU issues 2 a cycle, the same program
goes two instructions a cycle and the `vpop`s commit 18 and 19 cycles after
their issue. With two arrays the input port takes 4 rows a cycle:
`TPUV6E_MXU.rows` 16 of capacity 4, rows_in_flight 240.

The `vpop`s of all arrays share a pop port that takes `tpu_mxu_queue_entries`
rows a cycle (`mxu.hpp:78`, `254`): with queues of 8, the two `vpop`s of 4
rows above go in one cycle.

### What it refuses

A case the unit cannot carry out is a `fail` at the head of `insns()`
(`can_start`, `mxu.hpp:206-238`; `mxu.hpp:242-244`): on Spike the run ends
there with a line on standard error that starts `tpu: ` and exit 1; gem5
accepts and issues the instruction, prints the same line and exits 1 when it
commits. Each line below is a case of `tests/tpuv6e/functional/mxu.c`,
asserted by `tests/tpuv6e/functional/run.sh`:

```
 a vpop of rows never computed          tpu: vpop: 1 rows asked of the upper half, 0 computed
 a vmatmul with no vmatprep before it   tpu: vmatmul: no vmatprep of its upper half came before it
 a vmatpush after an inputs' vmatprep   tpu: vmatpush: no vmatprep of its upper half came before it
 vmatprep of 2 words, vmatpush of 1     tpu: vmatpush: 2 rows, and the vmatprep before it held 4
 a latching vmatmul, nothing pushed     tpu: vmatmul: no weight was pushed before it
 pushed, never latched, no latch here   tpu: vmatmul: no weights were latched before it, and it does not latch
 vmatpush with [4:3] = 0                tpu: vmatpush: field 3 names no half of the depth: [4:3] is 1 or 2
 vmatpush with [4:3] = 3                tpu: vmatpush: [4:3] 3 is the v6e's vmatpush3, which is not modelled
 format 0 (singles)                     tpu: vmatmul: format 0 (singles) is not an operand format; the matrix unit takes int8, 8-bit floats and bfloat16
 elements of 16 bits                    tpu: vmatpush: its elements are words of 32 bits, not of 16
 vpop of array 1 on one array           tpu: vpop: array 1, and the machine has 1 (tpu_mxu_units)
 vmatmul of array 2 on two arrays       tpu: vmatmul: array 2, and the machine has 2 (tpu_mxu_units)
```

A `vpop` asks for exactly `vl` rows. While rows are still coming it waits. It
is a fault only when nothing more will be computed: its array's input queue
empty and its line idle (`mxu.hpp:250-253`). Here is `mxu.S` with a fifth
`vpop` (`sf.vc.v.i 0x2, 0x0, v6, 0`) after the four that take all 8 rows, on
both simulators:

```
$ spike --extlib=build/libtpuv6e.so --isa=rv64gcv_zfh_xcoprocessor --machine-config=extra.yml pk mxu_extra
tpu: vpop: 4 rows asked of the lower half, 0 computed
$ echo $?
1

$ gem5.opt -d m5out examples/gem5_se.py --model build/libtpuv6e.so --config tests/tpuv6e/mxu.yml \
    --max-ticks 100000000 mxu_extra
...
[cp] issue vpop: 1 cycles after the last issue, 4 in flight, input queue 6, output queues 0 and 0
[cp] commit vpop: 19 cycles after its issue
[cp] commit vpop: 20 cycles after its issue
[cp] commit vpop: 20 cycles after its issue
[cp] commit vpop: 21 cycles after its issue
[cp] commit vpop: 20 cycles after its issue
tpu: vpop: 4 rows asked of the lower half, 0 computed
$ echo $?
1
```

The gem5 trace has 9 issues: the fifth `vpop` is issued, waits at the head
behind the fourth, and ends the run as it commits. `extra.yml` is
`tests/tpu/functional/machine.yml` with `tpu_mxu_queue_entries: 8` in place of
its 256 (`machine_with`, `scripts/sim.sh`).

### The code, for `vmatmul`

`mxu.hpp:206-238` holds every check, in order; `239-275` carries the head
out; `302-314` is the `vmatmul`. Both simulators run the same code: only
`if (functional())` runs on Spike alone.

```cpp
bool carry_out(const Insn &insn) {
  std::string why;
  if (!carried(insn, why)) return why.empty() ? false : (fail(insn, why), true);   // a failed check: a fault; a held half: wait
  ...
  const bool weights = is(insn, PUSH) || (is(insn, PREP) && !(field & SECOND));
  cp::Port &slot = weights ? a.weight_issue : a.input_issue;                           // the array's slot for this operand
  const uint64_t rows = uint64_t{vl} * rows_in_word(field);
  if (!issue_.available() || (is(insn, MATMUL) && a.input.available() < rows) || !slot.utilize(1) || !issue_.utilize(1))
    return false;                                                                   // the array's slot, then an MXU slot
  if (is(insn, PREP)) prep(insn, a, weights ? WEIGHTS : INPUTS, rows);
  else if (is(insn, PUSH)) push(insn, a);
  else matmul(insn, a, rows);
  complete(insn);
  return true;
}
// vmatmul: one that latches first makes the staged weights the active; then its vl words of 2 or 4 rows enter the
// input queue, each row's outputs made as it enters (output()), an entry's rows tpu_mxu_registers times its format's tpu_mxu_macs_per_pe member.
void matmul(const Insn &insn, Array &a, uint64_t rows) {
  const uint32_t field = cp::rs1(insn), word = rows_a_cycle(field & FORMAT);
  const bool latch = field & LATCH;
  if (functional()) {
    if (latch) a.values.active = a.values.staged;
  }
  for (uint64_t row = 0; row < rows; row++) {
    Input in{row % word ? 0 : word, {}};
    if (functional()) { const cp::ExecContext &ctx = this->ctx(); in.out = output(ctx, insn, a, row); }
    if (!a.input.push(std::move(in))) std::abort();
  }
  a.state.held[INPUTS] = false, a.state.latched |= latch;
}
```

A word's rows enter the line together (`flow`, `mxu.hpp:175-180`): 2 for
bfloat16, 4 for the 8-bit formats. `output()` (`mxu.hpp:336-349`) computes a
row's results as it is pushed; only Spike, which has the values, calls it.

## The EUP: `sfu_push` and `sfu_pop`

The v6e computes transcendentals in its EUP: a push sends registers in, and
a pop takes the results back later. Work placed between them hides the
latency. In this model both instructions belong to the special-function unit,
whose one pipeline the EUP is (`examples/tpu/sfu.hpp`). It is the unit's only
computation: it has no instruction that writes a vector register but the pop.

- **`sfu_push`** (`sf.vc.vv 3`, `0x2E00005B`): puts the registers of `vs2`'s
  group into the EUP's input queue, as many as fit a cycle, each element as
  `f(x)`, `f` named by the immediate at bits 11:7: 0 `2^x`, 1 `erf`, 2 `tanh`,
  3 `sin`, 4 `cos`, 5 `log`, 6 `atan`, 7 `log2`, 8 `1 / x`. It is done once
  they are in; they enter the EUP one a cycle.
- **`sfu_pop`** (`sf.vc.v.x 3`, `0x0C00405B`): accepted at once; at the head
  it takes as many registers as `vd`'s group holds, in push order, each as it
  comes out.

```
 sfu_push v8 (m8: 8 registers)   r0 .. r7 into the input queue, cycle 1
                                 r0 .. r7 enter the EUP one a cycle, 2 .. 9
                                 each leaves tpu_sfu_latency_cycles later, out at 13 .. 20
 sfu_pop v16                     issued at 1, takes each register as it comes out: done at 20
```

Values, on Spike: push `0, 1, ..., 7`, pop, store.

```
$ spike --extlib=build/libtpuv6e.so --isa=rv64gcv_zfh_xcoprocessor --machine-config=tests/tpu/functional/machine.yml pk eup
1 2 4 8 16 32 64 128
```

Timing, on gem5: `tests/tpuv6e/sfu.S` pushes a group of 8 registers
(`vl = 64`, `e32`, `m8`, VLEN 256) and pops it right after.

```
[cp] issue sfu_push: the first, input queue 0, output queue 0
[cp] commit sfu_push: 1 cycles after its issue
[cp] issue sfu_pop: 1 cycles after the last issue, 0 in flight, input queue 8, output queue 0
[cp] commit sfu_pop: 19 cycles after its issue
```

The pop's issue line shows the 8 registers in the input queue; the pop commits
8 + 10 + 1 cycles after its issue, and 13 with `tpu_sfu_latency_cycles: 4`.
The EUP's two keys, `tpu_sfu_latency_cycles` and
`tpu_sfu_queue_registers`, are the tpu example's
([keys](../tpu/README.md#keys-read-from-the-machine-description)). On
`libtpu.so`, `tests/tpu/functional/run.sh` checks two groups popped in push
order.

<details><summary>Reproduce (the value example)</summary>

`eup.S`:

```
    .option norvc
    .text
    .globl eup
eup:
    li      t0, 8
    vsetvli t0, t0, e32, m1, ta, ma
    vid.v   v8
    vfcvt.f.xu.v v8, v8
    sf.vc.vv  0x3, 0x0, v8, v8
    sf.vc.v.x 0x3, 0x0, v16, zero
    vse32.v v16, (a0)
    ret
```

`eup.c`:

```c
#include <stdio.h>
void eup(float *out);
int main(void) {
  float out[8];
  eup(out);
  for (int i = 0; i < 8; i++) printf("%g%s", (double)out[i], i < 7 ? " " : "\n");
  return 0;
}
```

```
clang --target=riscv64 -march=rv64gcv_xsfvcp -c eup.S -o eup.o
riscv64-unknown-elf-gcc -O1 -static -march=rv64gc -mabi=lp64d eup.c eup.o -o eup
```

The timing: `sfu.S` on `tests/tpuv6e/mxu.yml` with
`tpu_mxu_queue_entries: 256`, and with `tpu_sfu_latency_cycles: 4` for the 13
(`tests/tpuv6e/run.sh`, `machine_with` of `scripts/sim.sh`).
</details>

## The gem5 machine

`gem5/` is the machine PyTorchSim measures `libtpuv6e.so` on. It is the
generic tpu machine ([`examples/tpu/README.md`](../tpu/README.md), "The gem5
machine") with two changes: a scratchpad with the v6e's ports, and four VALUs
that take any vector ALU op. The script states only the structure
(`gem5/machine.py:14`; `examples/tpuv3/gem5/machine.py` is a
link to it):

```python
tpu.simulate(tpu.machine(tpu.arguments(), tpu.vliw_pool, tpu.multiport_scratchpad))
```

Every value is the machine description's ([`examples/tpu/README.md`](../tpu/README.md),
"The machine's keys"). [`machine.yml`](machine.yml) is the v6e machine of 128
lanes: `vpu_valu_slots: 4`, `tpu_misc_valu_slots: 1`, `tpu_sfu_push_valu_slots: 1`,
`tpu_misc_issue_width: 4`, `vpu_spad_load_ports: 3`, `vpu_spad_store_ports: 2`,
`vpu_spad_access_ports: 4`, `vpu_spad_latency_cycles: 1`, `core_freq_mhz: 1751`
(TOGSim's v6e clock; a cycle of 571 ticks), and the rest the tpu machine's (2
LSQ requests, issue of 12 a cycle, every `opLat` 1).

```
gem5.opt -d m5out examples/tpuv6e/gem5/machine.py -c <binary> --model libtpuv6e.so \
    --machine-config examples/tpuv6e/machine.yml
```

The options are the generic script's. `--machine-config` is required: the
machine and `libtpuv6e.so` refuse a key it leaves out. The scratchpad needs a gem5 with
`MultiPortScratchpad`; `setup/versions.env` pins `vcix-v0.3.5`.

```mermaid
flowchart LR
  subgraph cpu["Minor CPU: 12 issues a cycle, 2 LSQ requests"]
    fu16["funcUnits16<br/>MinorCoprocessorFU<br/>libtpuv6e.so"]
    valu["funcUnits21, 22, 27, 28<br/>4 MinorVALU"]
    int["funcUnits29, 30<br/>5th and 6th IntAlu"]
  end
  cpu -->|"dcache port"| spad["MultiPortScratchpad, port 0<br/>3 loads, 2 stores, 4 accesses a cycle<br/>latency 1"]
  cpu -->|"icache"| bus["membus"]
  sys["system port"] --> bus
  bus -->|"port 1"| spad
```

The run's `config.ini` reads it back (`tests/tpuv6e/run.sh` asserts it):

```
ports 3 2 4, latency 1; requests 2; integer units 6, VALUs 4
```

Where 3, 2, 4 and 4 come from is in the comments of `machine.yml`: the v6e's
slots a bundle, in libtpu's static bundle profile of a v6e matmul. The
latency of 1 is a choice.

### The scratchpad

The data port goes straight to a `MultiPortScratchpad`. It takes up to 3
loads, 2 stores and 4 accesses in all a cycle, at any address; it has no
banks. The instruction cache and the system port reach it through the bus, on its
second port.

Measured on this machine and on the generic tpu machine (two banks,
interleaved by the 64-byte line):

```
 program                                      v6e machine             generic tpu machine
 scratchpad.S  loads and stores, 3 and 2      at most 3 loads,        -
               in turn                        2 stores, 4 accesses
                                              a cycle
 loads.S       64 loads, lines 128 B apart    40 cycles               85 cycles  (all in bank 0)
               64 loads, lines 64 B apart     40 cycles               51 cycles  (both banks)
```

v6e column: `tests/tpuv6e/run.sh`. Generic column: `tests/tpu/run.sh`. The
two `loads.S` windows take the same here, since the ports take any address.

These window counts depend on the exact binary. Build with the pinned
toolchain (`setup/versions.env`, `TOOLCHAIN_TAG`).

### Four VALUs

The generic pool has vector units of each kind (adders, multipliers,
dividers, reduction, misc). Here the vector ALUs are four `MinorVALU`s, each
of which takes every vector ALU op class, as any vector ALU op takes any VALU
slot of a VLIW TPU (`examples/tpu/gem5/vpu_config.py`, `MinorVALU` and
`vliw_pool`).

The two machines side by side, on 64 independent vector ops between two
statistics dumps.
"Busy" is `system.cpu.units.Vpu.admitted`, the cycles any vector unit was
occupied. A VALU here is `vpu_valu_arith_latency_cycles`, 2, deep and holds
every op that long, so 64 ops at 4 a cycle are 17 busy cycles, and an op with no
other near it is 2; and 8 vector operations, not 4, can issue behind a result that is not ready:

```
 64 ops                       generic tpu machine       v6e machine
 vfadd only                   busy 16 of 34 cycles      busy 17 of 35 cycles    4 a cycle on both
 vfadd and vfmul in turn      busy  8 of 27 cycles      busy 17 of 35 cycles    8 a cycle -> 4 a cycle
   (tests/tpuv6e/valu.S)
 vfredusum.vs only            busy 16 of 35 cycles      busy 33 of 51 cycles    two VALU ops each
```

`tests/tpuv6e/run.sh` asserts the `valu.S` row on the v6e machine. The rest
come from runs of `valu.S` and of two copies with every op replaced.

A reduction costs two VALU slots: gem5 splits it into two ops, and both op
classes are VALU classes. In the `vfredusum.vs` window gem5 commits 145
instructions as 209 ops:

```
system.cpu.commitStats0.committedInstType::IntAlu           81     38.76%     38.76% # Class of committed instruction. (Count)
system.cpu.commitStats0.committedInstType::SimdMisc           64     30.62%     69.38% # Class of committed instruction. (Count)
system.cpu.commitStats0.committedInstType::SimdFloatReduceAdd           64     30.62%    100.00% # Class of committed instruction. (Count)
```

<details><summary>Reproduce</summary>

`valu_add.S` and `valu_red.S` are `tests/tpuv6e/valu.S` with the sixteen ops
of its `sixteen` macro replaced by `vfadd.vv vN, v16, v17` and by
`vfredusum.vs vN, v16, v17` (N = 0 to 15). Each program runs on both
machines:

```
gem5.opt -d m5-v6e examples/tpuv6e/gem5/machine.py -c valu_red --model build/libtpuv6e.so --machine-config build/tpuv6e-128.yml
gem5.opt -d m5-tpu examples/tpu/gem5/machine.py    -c valu_red --model build/libtpuv6e.so --machine-config tpu-v6e.yml
```

`tpu-v6e.yml` is `build/tpuv6e-128.yml` with the keys only the generic
machine reads, from `examples/tpu/machine.yml`:
`{ cat build/tpuv6e-128.yml; grep -E '^vpu_(vector_(alus|add|mul|div|reduce|misc)|spad_(bank|bandwidth))' examples/tpu/machine.yml; } > tpu-v6e.yml`.
The numbers are from the first statistics dump: `gem5_window <m5out> 1
system.cpu.numCycles` and `gem5_window <m5out> 1 system.cpu.units.Vpu.admitted`
(`scripts/sim.sh`).
</details>

### The VALU slots of a conversion, a maximum and a push

`tpu::Misc` converts between f32 and bf16 and takes the NaN-carrying `minimum`
and `maximum`, `tpu::Sfu` takes a push, but on a v6e they also take slots of the
vector ALU: a conversion, a `minimum` or a `maximum` one for each register it
writes (a `pack` of two registers into one takes one), a push into the EUP one
for each register pushed, a pop none. Four vector additions and one of them take
1.25 cycles, the four alone 1.00 (tpu-perf-archive
runs/v6e/hw/vector_slots/2026-12-28_pallas, without an `unpack_b11` and a
`minimum`, which take what an `unpack_lo` and a `maximum` do here). The machine
states it as `tpu_misc_valu_slots: 1` and `tpu_sfu_push_valu_slots: 1`, and gem5
takes the slots before it issues the instruction
([gem5 adapter, Issue](../../adapters/gem5/README.md#3-issue)).

`tests/tpuv6e/slots.S` on this machine, "busy" as above, a cycle longer where a
vector operation is the last, whose VALU is 2 deep:

```
 16 packs of 4 registers                        busy 16 cycles   a slot a register
 16 packs of 24 words, 3 registers written      busy 12          a pack's slots may lie in two cycles
 4 turns of an sfu_push of 24 words in a
   group of 4 and a vfadd of 24 words           busy  8          4 slots, the group's, and 3
 16 turns of 4 vfadds and a pack, an unpack_lo,
   a minimum or maximum in turn or an sfu_push
   of one register                              busy 21          1.25 cycles a turn; valu.S's 64 ops alone 17
```

### Misc instructions a cycle: as many as there are VALU slots

On a v6e, a register of f32 rounded to bf16, widened again and added to takes
0.750 cycles, and two registers through one of bf16 1.249 (tpu-perf-archive
runs/v6e/hw/vector_slots/2026-12-28_pallas, `conv.h` and `conv.w`): three and
five slots at four a cycle, two and three of them conversions. The tpu machine's
two Misc instructions a cycle would make them 1.00 and 1.50. The run shows no
limit of the conversions' own and does not tell one of three a cycle from none,
so the machine states as many as there are slots.

`tests/tpuv6e/convert.S` is those steps, 48 and 32 of them, "busy" as above:

```
 tpu_misc_issue_width       2          3          4      v6e
 conv.h                  busy 49    busy 37    busy 37
   cycles a step           1.00       0.75       0.75   0.750
 conv.w                  busy 49    busy 41    busy 41
   cycles a step           1.50       1.25       1.25   1.249
```

### Two LSQ requests and two more integer units

Both come with the generic tpu machine: `vpu_lsq_request_entries: 2`
(`executeLSQRequestsQueueSize`), and `vpu_extra_int_units: 2`, the fifth and sixth
integer units last in the pool (`funcUnits29` and `30` here, so the units
before them keep their indices). They make up for the CPU not being a VLIW
machine; they are not counts of the v6e.
[`examples/tpu/README.md`](../tpu/README.md) says why and what they change.
The scalar units' rates and latencies
are not the v6e's either: RVV code spends scalar instructions on the addresses
that a v6e vector load or store holds in itself.

## Keys read from the machine description

Every key is required but `cp_trace` and the DMA's:
a machine description that leaves one out is refused at `configure` ("is
required", `examples/required.hpp`). The matrix unit's (`mxu.hpp`):

- **`vpu_num_lanes`**. The array is 2 x this wide and deep.
  1 to 65535, the most the cross-lane unit takes.
- **`tpu_mxu_queue_entries`**. The rows in each array's input
  queue and in each half's output queue, and the rows a cycle the `vpop`s of
  all arrays take together through the pop port. At least 2, since a word of
  two rows enters whole. With 1, gem5 stops:
  ```
  src/cpu/minor/coprocessor_model.cc:174: fatal: <build>/libtpuv6e.so: tpuv6e: machine description: tpu_mxu_queue_entries: '1' is not a queue size: a word of two rows needs 2
  ```
- **`tpu_mxu_delay_cycles`**. The stages in each array's delay line, a cycle
  each. At least 1. A systolic array's is its width + depth - 1, `4 x
  vpu_num_lanes - 1` (`2 x vpu_num_lanes - 1` when bound to the lanes).
- **`tpu_mxu_units`**. How many arrays, each with its own queues,
  delay line, weights and held halves. 1 to 32, what a field of 5 bits names.
  With 33, gem5 stops:
  ```
  src/cpu/minor/coprocessor_model.cc:174: fatal: <build>/libtpuv6e.so: tpuv6e: machine description: tpu_mxu_units: '33' is not a number of arrays an instruction's field of 5 bits can name: 1 to 32
  ```
- **`tpu_mxu_registers`**, **`tpu_mxu_issue_slots`**, **`tpu_mxu_macs_per_pe`**
  (`bf16`, `int8`, `fp8`), the v6e's 2, 2, {1, 2, 1}. The registers an operand
  spans (1 or 2; with 1 the array is lanes x lanes, as in
  [`examples/tpuv3`](../tpuv3/README.md), and a `vmatprep`, a `vmatpush` to the
  second half and an upper `vpop` are faults), the instructions of
  `vmatprep`, `vmatpush` and `vmatmul` a cycle (at least 1), the
  multiply-accumulates a processing element does a cycle on each operand format
  (rows a cycle: registers times it; int8 twice bfloat16, 8-bit floats at its
  rate; a format not in the mapping is refused); see
  [`examples/tpuv3`](../tpuv3/README.md#the-models-source).
- **`tpu_mxu_push_cycles`**, **`tpu_mxu_xpose_push_cycles`**, a member for each format of
  `tpu_mxu_macs_per_pe` (and `f32` where `tpu_mxu_single_inputs` is 1), the v6e's 4 and 8 (`f32`
  2 and 4): the cycles each vector register of a `vmatpush` (a transposed one) holds back the next of
  its array, whatever the next one's format: a push of a group of four registers of bfloat16, 16. A
  `vmatmul` that latches starts at the earliest a cycle before that next push could. A `vmatprep`
  does not wait. 0: no wait, whatever the group.
- **`tpu_mxu_pop_cycles`** (`f32`, `int32`: what the `vpop` writes), the v6e's 2 and 1: the
  cycles each register of a `vpop` holds back the next of its array; one that adds the next array's
  rows counts for both. 0: no wait. A group's own rows still arrive together.

  These wait at the head of `insns()`, which is one queue over the arrays: a run of pushes or
  pops of one array holds up the other array's behind it.

The other units read the `tpu_sfu_*`, `tpu_misc_*` and `tpu_xlu_*` keys and the
DMA's keys, as [the tpu example's key list](../tpu/README.md#keys-read-from-the-machine-description)
gives them. A key is named `tpu_<unit>_<what>` whichever TPU model reads it.
**`cp_trace`**, optional, 0 unless stated. With 1, a line at every issue and every commit.
A matrix-unit issue adds its array when there are several, then its input
queue and its two output queues (one, when bound to the lanes), as they are
when the instruction is accepted. An `sfu_push` or `sfu_pop` adds the EUP's
queues. Every trace in this README comes from it.

## Tests

`tests/tpuv6e/run.sh` (gem5, then Spike):

- the descriptor's statistics, with no simulator (`ports.cc`);
- the matrix unit's timing: `mxu.S`, `mxu_rate.S`, `mxu_slots.S` (also on
  the v6e machine), `mxu_arrays.S` (two arrays; also on the v6e machine).
  They run on `examples/gem5_se.py`
  unless noted;
- the EUP's push and pop, `sfu.S`, with latency 10 and 4;
- the v6e machine: its configuration; `scratchpad.S`; `tests/tpu`'s
  `loads.S`; `valu.S`;
- `functional/run.sh`: on Spike, `mxu.c` against a formula on one array and
  on two, and the fourteen refusals above. It runs on the machine of
  `tests/tpu/functional` (`machine.yml`, `common.h`).

`tpu_mxu_registers: 1` is tested on `libtpuv6e.so` in `tests/tpuv3/run.sh`
and `tests/tpuv3/functional/run.sh`.

<details><summary>Where the numbers in this README come from</summary>

Every trace line, cycle count, statistic and message is from a run of the
`cp-engine` tree as built on 2026-10-24, in the environment image of
[setup/](../../setup) (`setup/versions.env`: gem5 `vcix-v0.3.5`, Spike
`751354f`, pk `9435c61`, the riscv-gnu-toolchain of 2026.08.27: clang 22, GCC
16.1.0), with the commands given beside them. The runs: `mxu.S` on
`libtpu.so` and on `libtpuv6e.so`; `mxu.S` with its commits and statistics,
and its delay-line variants; `mxu_rate.S`; `mxu_slots.S` on `gem5_se.py` and
on the v6e machine; `mxu_arrays.S` on both; `sfu.S` at latency
10 and 4; `mxu_walk.c`; `mxu_extra`; `eup`; `mxu.c`'s formula checks and
refusals; `tpu_mxu_queue_entries: 1` and `tpu_mxu_units: 33` on `mxu.S`; the
v6e machine's `config.ini`, `scratchpad.S`, `loads.S`, `valu.S`
and the `valu.S` variants on both machines.
</details>
