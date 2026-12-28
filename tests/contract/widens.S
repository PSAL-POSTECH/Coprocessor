# Bare metal, in M mode: ends with m5_exit if eight sf.vc.v.vvw take eight cycles more than eight sf.vc.v.vv, where each
# register an instruction writes takes a slot of the core's one SIMD unit, else with m5_fail and the cycles more. The
# machine has no cache: eight of them and the two reads of the clock are one fetch line.
.macro eight insn, cycles
    .p2align 6
    csrr    t0, mcycle
    .irp vd, v8, v10, v12, v14, v16, v18, v20, v22
    \insn   0x0, \vd, v2, v1
    .endr
    csrr    \cycles, mcycle
    sub     \cycles, \cycles, t0
.endm

    .text
    .globl _start
_start:
    li      t0, 0x600
    csrs    mstatus, t0
    vsetvli t0, zero, e16, m1, ta, ma
    eight   sf.vc.v.vv, t1
    eight   sf.vc.v.vvw, t2

    li      a0, 0
    sub     a1, t2, t1
    li      t0, 8
    bne     a1, t0, 1f
    .long   0x4200007b
1:  .long   0x4400007b
