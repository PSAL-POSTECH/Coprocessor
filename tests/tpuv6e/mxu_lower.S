# The matrix unit of libtpuv6e.so, queues of 8: weights pushed and latched, then three products of eight rows each
# whose outputs go to the lower half's queue alone (a vmatmul's [3]), and only the lower halves popped, four rows at a
# time. Without [3] the upper queue fills with the first eight rows and the second product never leaves the line.
    .option norvc
    .text
    .globl main
main:
    li      t0, 4
    vsetvli t0, t0, e32, m1, ta, ma
    .rept 16
    nop
    .endr
    .balign 64
    sf.vc.iv  0x2, 0x0, v1, 3
    sf.vc.iv  0x1, 0x0, v1, 11
    sf.vc.iv  0x2, 0x0, v1, 7
    sf.vc.iv  0x0, 0x0, v1, 15
    sf.vc.iv  0x2, 0x0, v1, 7
    sf.vc.iv  0x0, 0x0, v1, 11
    sf.vc.iv  0x2, 0x0, v1, 7
    sf.vc.iv  0x0, 0x0, v1, 11
    .rept 6
    sf.vc.v.i 0x2, 0x0, v2, 0
    .endr
    li      a0, 0
    ret
