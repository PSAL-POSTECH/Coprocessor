# What the Misc unit's conversions, minimum and maximum and the special-function unit's pushes take of the v6e machine's
# four VALUs. A window a question, its answer in run.sh. No op of a window waits on another, so only the units bound the
# issue; 40 dependent scalar adds after the reset and after the ops, as in valu.S.
    .option norvc

.macro open
    .insn r 0x7b, 0, 0x40, x0, x0, x0
    .rept 40
    addi    t1, t1, 1
    .endr
.endm

.macro close
    .rept 40
    addi    t1, t1, 1
    .endr
    .insn r 0x7b, 0, 0x41, x0, x0, x0
.endm

.macro pack vd
    sf.vc.v.vv 0x2, \vd, v0, v4
.endm

.macro unpack_lo vd
    sf.vc.v.iv 0x2, \vd, v0, 0x8
.endm

.macro unpack_hi vd
    sf.vc.v.iv 0x2, \vd, v0, 0x9
.endm

.macro unpack_b11 vd
    sf.vc.v.iv 0x2, \vd, v0, 0xa
.endm

.macro minimum vd
    sf.vc.v.vv 0x0, \vd, v0, v4
.endm

.macro maximum vd
    sf.vc.v.vv 0x1, \vd, v0, v4
.endm

.macro push
    sf.vc.vv 0x3, 0x0, v0, v0
.endm

.macro pop vd
    sf.vc.v.x 0x3, 0x0, \vd, zero
.endm

.macro four_adds
    vfadd.vv v8, v0, v1
    vfadd.vv v9, v0, v1
    vfadd.vv v10, v0, v1
    vfadd.vv v11, v0, v1
.endm

# behind_a_jump <packs>: packs behind a jump the core has not seen before, which is final only once the divide is, and
# <packs> at its target
.macro behind_a_jump packs
    la      t3, 1f
    open
    div     t4, t4, t2
    jr      t3
    .rept 16
    pack    v12
    .endr
1:
    .rept \packs
    pack    v12
    .endr
    close
.endm

    .text
    .globl main
main:
    li      t2, 7
    vsetvli t0, zero, e32, m4, ta, ma
    open
    .rept 16
    pack    v12
    .endr
    close

    open
    .rept 4
    pack    v12
    unpack_lo v16
    unpack_hi v20
    unpack_b11 v24
    push
    .endr
    .rept 4
    pop     v28
    .endr
    close

    vsetivli zero, 24, e32, m4, ta, ma
    open
    .rept 16
    pack    v12
    .endr
    close

    open
    .rept 4
    push
    vfadd.vv v8, v0, v4
    .endr
    .rept 4
    pop     v12
    .endr
    close

    behind_a_jump 0
    behind_a_jump 11

    vsetivli zero, 8, e32, m1, ta, ma
    open
    .rept 16
    four_adds
    pack    v12
    .endr
    close

    open
    .rept 16
    four_adds
    unpack_lo v12
    .endr
    close

    open
    .rept 16
    four_adds
    push
    .endr
    .rept 16
    pop     v12
    .endr
    close

    open
    .rept 8
    four_adds
    minimum v12
    four_adds
    maximum v13
    .endr
    close

    li      a0, 0
    ret
