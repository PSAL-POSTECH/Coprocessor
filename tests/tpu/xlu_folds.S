# Two fold pushes of two, each closing its tile (field 17 = sum, [4]), back to back, then their two pops.
    .option norvc
    .text
    .globl main
main:
    li      t0, 2
    vsetvli t0, t0, e32, m1, ta, ma
    .rept 16
    nop
    .endr
    .balign 64
    sf.vc.ivv   0x2, v2, v4, 17-32
    sf.vc.ivv   0x2, v3, v6, 17-32
    sf.vc.v.i   0x1, 0, v5, 4
    sf.vc.v.i   0x1, 0, v7, 4
    li      a0, 0
    ret
