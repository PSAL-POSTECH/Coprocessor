# Two fold pushes of eight on the v6e's 128 lanes, each closing its tile: on xlu0 (field 17 = sum, [4]) and xlu1
# (field 25 = sum, [3], [4]), then a pop of each unit (rs2 0, then 1); and the same two folds both on xlu0.
    .option norvc
    .text
    .globl main
main:
    li      t0, 8
    vsetvli t0, t0, e32, m1, ta, ma
    .rept 16
    nop
    .endr
    .balign 64
    sf.vc.ivv   0x2, v2, v4, 17-32
    sf.vc.ivv   0x2, v3, v6, 25-32
    sf.vc.v.i   0x1, 0, v5, 4
    sf.vc.v.i   0x1, 1, v7, 4
    .rept 64
    nop
    .endr
    .balign 64
    sf.vc.ivv   0x2, v2, v4, 17-32
    sf.vc.ivv   0x2, v3, v6, 17-32
    sf.vc.v.i   0x1, 0, v5, 4
    sf.vc.v.i   0x1, 0, v7, 4
    li      a0, 0
    ret
