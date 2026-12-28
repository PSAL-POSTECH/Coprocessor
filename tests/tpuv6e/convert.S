# Two steps of tpu-perf-archive's harness/vector_slots on the v6e machine: conv.h, a register of f32 rounded to bf16,
# widened again and added to, and conv.w, the same of two registers (a bf16 register holds both). 48 steps of the first
# in 12 chains, 32 of the second in 8. A step's three stages lie some steps apart, further than a result takes, so only
# the units bound the issue; 40 dependent scalar adds after the reset and after the ops, as in valu.S.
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

.macro pack vd, vs2, vs1
    sf.vc.v.vv 0x2, \vd, \vs2, \vs1
.endm

.macro unpack_lo vd, vs2
    sf.vc.v.iv 0x2, \vd, \vs2, 0x8
.endm

.macro unpack_hi vd, vs2
    sf.vc.v.iv 0x2, \vd, \vs2, 0x9
.endm

# one <round> <widen> <add>: the first stage of the chain of f32 register <round>, the second and the third of two others
.macro one round, widen, add
    pack      \round, \round, \round
    unpack_lo \widen, \widen
    vfadd.vv  \add, \add, v1
.endm

# two <t> <a> <b>  <t> <a> <b>  <a> <b>: the same of chains of two f32 registers <a> and <b> with bf16 in <t>
.macro two rt, ra, rb, wt, wa, wb, aa, ab
    pack      \rt, \ra, \rb
    unpack_lo \wa, \wt
    vfadd.vv  \aa, \aa, v1
    unpack_hi \wb, \wt
    vfadd.vv  \ab, \ab, v1
.endm

    .text
    .globl main
main:
    vsetivli zero, 8, e32, m1, ta, ma
    open
    .rept 4
    one     v8, v16, v12
    one     v9, v17, v13
    one     v10, v18, v14
    one     v11, v19, v15
    one     v12, v8, v16
    one     v13, v9, v17
    one     v14, v10, v18
    one     v15, v11, v19
    one     v16, v12, v8
    one     v17, v13, v9
    one     v18, v14, v10
    one     v19, v15, v11
    .endr
    close

    open
    .rept 4
    two     v24, v8, v9,  v30, v20, v21,  v16, v17
    two     v25, v10, v11,  v31, v22, v23,  v18, v19
    two     v26, v12, v13,  v24, v8, v9,  v20, v21
    two     v27, v14, v15,  v25, v10, v11,  v22, v23
    two     v28, v16, v17,  v26, v12, v13,  v8, v9
    two     v29, v18, v19,  v27, v14, v15,  v10, v11
    two     v30, v20, v21,  v28, v16, v17,  v12, v13
    two     v31, v22, v23,  v29, v18, v19,  v14, v15
    .endr
    close

    li      a0, 0
    ret
