# An sfu_push, its sfu_pop and a second sfu_push that reads the result, so that nothing older is in flight; then the
# one-cycle instructions.
    .option norvc
    .text
    .globl main
main:
    li      t0, 8
    vsetvli t0, t0, e32, m1, ta, ma
    li      a0, 0
    li      a1, 0
    .rept 16
    nop
    .endr
    .balign 64
    sf.vc.vv    0x3, 0x0, v3, v3
    sf.vc.v.x   0x3, 0x0, v4, zero
    sf.vc.vv    0x3, 0x0, v4, v4
    sf.vc.v.i   0x0, 0, v1, 0
    sf.vc.i     0x1, 0, 0, 4
    .insn r 0x2b, 3, 7, x0, a0, a1
    .insn r 0x2b, 3, 8, x0, a0, a1
    .insn r 0x2b, 3, 2, x0, a0, a1
    .insn r 0x2b, 3, 1, x0, a0, a1
    .insn r 0x2b, 3, 14, x0, a0, a1
    .insn r 0x2b, 3, 3, x0, a0, a1
    li      a0, 0
    ret
