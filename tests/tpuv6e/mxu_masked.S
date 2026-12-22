# The matrix unit of libtpuv6e.so: mxu.S with the weights' vmatprep as @PREP@ (the masked one, sf.vc.xv with a5 as its rs1, or
# the ordinary one) and a format of @F@. run.sh builds both and compares their traces: a masked vmatprep takes the slots
# and the cycles of an ordinary one, whatever its bound.
    .option norvc
    .text
    .globl main
main:
    li      t0, 4
    vsetvli t0, t0, e32, m1, ta, ma
    li      a5, @BOUND@
    .rept 16
    nop
    .endr
    .balign 64
    @PREP@
    sf.vc.iv  0x1, 0x0, v1, @PUSH@
    sf.vc.iv  0x2, 0x0, v1, @INPUTS@
    sf.vc.iv  0x0, 0x0, v1, @INPUTS@
    sf.vc.v.i 0x2, 0x0, v2, @LOW@
    sf.vc.v.i 0x2, 0x0, v3, @HIGH@
    sf.vc.v.i 0x2, 0x0, v4, @LOW@
    sf.vc.v.i 0x2, 0x0, v5, @HIGH@
    li      a0, 0
    ret
