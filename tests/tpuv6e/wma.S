# Sixteen vfwmaccbf16.vv in a window on the v6e machine's four VALUs: each adds the products of two registers of bf16
# into four of f32. No op waits on another, so only the units bound the issue. No branch in the window, and 40
# dependent scalar adds after the reset and after the ops, as in valu.S.
    .option norvc
    .option arch, +zvfbfwma

    .text
    .globl main
main:
    li      t0, 32
    vsetvli t0, t0, e16, m2, ta, ma
    .insn r 0x7b, 0, 0x40, x0, x0, x0
    .rept 40
    addi    t1, t1, 1
    .endr
    .rept 4
    vfwmaccbf16.vv v4, v0, v2
    vfwmaccbf16.vv v8, v0, v2
    vfwmaccbf16.vv v12, v0, v2
    vfwmaccbf16.vv v16, v0, v2
    .endr
    .rept 40
    addi    t1, t1, 1
    .endr
    .insn r 0x7b, 0, 0x41, x0, x0, x0
    li      a0, 0
    ret
