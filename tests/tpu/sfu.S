# Five sfu_push of 2^x back to back and their five sfu_pop, then 1/x, log2 and erf, each a push of what the pop before
# it returned and its pop: the 16 instructions are one 64-byte line of the program.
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
    sf.vc.vv  0x3, 0x0, v1, v1
    sf.vc.vv  0x3, 0x0, v2, v2
    sf.vc.vv  0x3, 0x0, v3, v3
    sf.vc.vv  0x3, 0x0, v4, v4
    sf.vc.vv  0x3, 0x0, v5, v5
    sf.vc.v.x 0x3, 0x0, v8, zero
    sf.vc.v.x 0x3, 0x0, v9, zero
    sf.vc.v.x 0x3, 0x0, v10, zero
    sf.vc.v.x 0x3, 0x0, v11, zero
    sf.vc.v.x 0x3, 0x0, v12, zero
    sf.vc.vv  0x3, 0x8, v12, v12
    sf.vc.v.x 0x3, 0x0, v13, zero
    sf.vc.vv  0x3, 0x7, v13, v13
    sf.vc.v.x 0x3, 0x0, v14, zero
    sf.vc.vv  0x3, 0x1, v14, v14
    sf.vc.v.x 0x3, 0x0, v15, zero
    li      a0, 0
    ret
