# Five statistics windows cut by m5ops, on the special-function unit: three pushes and their pops; none, a push right
# after its dump; a push and a pop, cut by a dumpreset whose a0 and a1 ask 2000 ns of delay and a 1000 ns period; two
# pushes and pops; none.
    .option norvc
    .text
    .globl main
main:
    li      t0, 4
    vsetvli t0, t0, e32, m1, ta, ma
    .insn r 0x7b, 0, 0x40, x0, x0, x0
    .rept 3
    sf.vc.vv  0x3, 0x0, v1, v1
    .endr
    .rept 3
    sf.vc.v.x 0x3, 0x0, v2, zero
    .endr
    .insn r 0x7b, 0, 0x41, x0, x0, x0
    .insn r 0x7b, 0, 0x40, x0, x0, x0
    .insn r 0x7b, 0, 0x41, x0, x0, x0
    sf.vc.vv  0x3, 0x0, v1, v1
    sf.vc.v.x 0x3, 0x0, v2, zero
    li      a0, 2000
    li      a1, 1000
    .insn r 0x7b, 0, 0x42, x0, x0, x0
    .rept 2
    sf.vc.vv  0x3, 0x0, v1, v1
    .endr
    .rept 2
    sf.vc.v.x 0x3, 0x0, v2, zero
    .endr
    li      t1, 40
1:  addi    t1, t1, -1
    bnez    t1, 1b
    .insn r 0x7b, 0, 0x42, x0, x0, x0
    li      a0, 0
    ret
