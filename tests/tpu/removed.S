# What the unit used to compute as a special function: vexp, sf.vc.v.iv 0x3, v8, v1, 0. No model owns it now, so it is an illegal instruction.
    .option norvc
    .text
    .globl main
main:
    li      t0, 8
    vsetvli t0, t0, e32, m1, ta, ma
    sf.vc.v.iv 0x3, v8, v1, 0
    li      a0, 0
    ret
