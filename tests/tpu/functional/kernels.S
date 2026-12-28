# The vector code of this directory's programs, at run.sh's KERNEL_BASE, where Spike runs a vector instruction in every
# lane. Every function: a0 = source in lane 0's scratchpad, a1 = destination, a2 = elements asked; returns those done.
    .option norvc
    .section pytorchsim_compute_kernel, "ax"

# vd = f(vs2): a push of a group of eight registers into the EUP, f the field, and its pop.
.macro eup_run name, field
    .globl \name
\name:
    vsetvli t0, a2, e32, m8, ta, ma
    vle32.v v8, (a0)
    sf.vc.vv 0x3, \field, v8, v8
    sf.vc.v.x 0x3, 0x0, v16, zero
    vse32.v v16, (a1)
    mv      a0, t0
    ret
.endm
.irp field, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9
    eup_run k_eup_run_\field\()_32, \field
.endr

# A push of bf16 elements, and of 64-bit ones, which the unit does not compute.
.macro eup_push_wide name, sew, lmul=m8
    .globl \name
\name:
    vsetvli t0, a2, e\sew, \lmul, ta, ma
    vle\sew\().v v8, (a0)
    sf.vc.vv 0x3, 0x0, v8, v8
    mv      a0, t0
    ret
.endm
    eup_push_wide k_eup_push_16, 16, m4
    eup_push_wide k_eup_push_64, 64

# The EUP: a push of f(x) of the source, f the field (0 2^x, 1 erf, 2 tanh, 3 sin, 4 cos, 5 log, 6 atan, 7 log2, 8 rcp, 9 rsqrt), and a pop
# of the oldest pushed group into the destination.
.macro eup_push name, field
    .globl \name
\name:
    vsetvli t0, a2, e32, m8, ta, ma
    vle32.v v8, (a0)
    sf.vc.vv 0x3, \field, v8, v8
    mv      a0, t0
    ret
.endm
.irp field, 1, 2, 3, 4, 5, 6, 7, 8, 10
    eup_push k_eup_push_\field\()_32, \field
.endr
    .globl k_vlmax_32
k_vlmax_32:
    vsetvli t0, a2, e32, m8, ta, ma
    mv      a0, t0
    ret
    .globl k_eup_push_32
k_eup_push_32:
    vsetvli t0, a2, e32, m8, ta, ma
    vle32.v v8, (a0)
    sf.vc.vv 0x3, 0x0, v8, v8
    mv      a0, t0
    ret
    .globl k_eup_pop_32
k_eup_pop_32:
    vsetvli t0, a2, e32, m8, ta, ma
    sf.vc.v.x 0x3, 0x0, v16, zero
    vse32.v v16, (a1)
    mv      a0, t0
    ret
    .globl k_eup_pop_16
k_eup_pop_16:
    vsetvli t0, a2, e16, m4, ta, ma
    sf.vc.v.x 0x3, 0x0, v16, zero
    vse16.v v16, (a1)
    mv      a0, t0
    ret

# The cross-lane unit. A group holds 64 elements at every width, so a pattern of 64 words fits its own group.
# a3 = the operation, 0 to 23: the field of the push.
.macro cross_operations form, operand
1:
  .irp operation, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
    \form 0x3, \operand, v8, \operation
    j       2f
  .endr
  .irp operation, 16, 17, 18, 19, 20, 21, 22, 23
    \form 0x3, \operand, v8, \operation-32
    j       2f
  .endr
2:
.endm
.macro cross_push name, sew, lmul
    .globl \name
\name:
    vsetvli t0, a2, e\sew, \lmul, ta, ma
    vle\sew\().v v8, (a0)
    la      t1, 1f
    slli    t3, a3, 3
    add     t1, t1, t3
    jr      t1
    cross_operations sf.vc.iv, 0
    mv      a0, t0
    ret
.endm
.macro cross_pop name, sew, lmul
    .globl \name
\name:
    vsetvli t0, a2, e\sew, \lmul, ta, ma
    vle\sew\().v v16, (a1)
    sf.vc.v.i 0x1, 0, v16, 4
    vse\sew\().v v16, (a1)
    mv      a0, t0
    ret
.endm
    cross_pop k_cross_pop_8, 8, m2
    cross_pop k_cross_pop_16, 16, m4
    cross_pop k_cross_pop_32, 32, m8
    cross_push k_cross_push_8, 8, m2
    cross_push k_cross_push_16, 16, m4
    cross_push k_cross_push_32, 32, m8
# The pattern of the shuffle before the crossing (xlu_set_pattern, sf.vc.ivv 3): a lane number a word, from rs2, which
# every tile after takes until the next.
    .globl k_cross_set_pattern
k_cross_set_pattern:
    vsetvli t0, a2, e32, m8, ta, ma
    vle32.v v8, (a0)
    sf.vc.ivv 0x3, v8, v8, 0
    mv      a0, t0
    ret
# The pattern of the shuffle after the crossing: a push whose field says 24, of words whatever the tile's width.
    .globl k_cross_load
k_cross_load:
    vsetvli t0, a2, e32, m8, ta, ma
    vle32.v v8, (a0)
    sf.vc.iv 0x3, 0, v8, -8
    mv      a0, t0
    ret

# vlane_idx at an element width: a1 receives a3 doublewords of the group it wrote into, which was 0.
.macro lane_index name, sew
    .globl \name
\name:
    vsetvli t0, a3, e64, m8, ta, ma
    vmv.v.i v16, 0
    vsetvli t1, a2, e\sew, m1, ta, ma
    sf.vc.v.i 0x0, 0, v16, 0
    vsetvli t0, a3, e64, m8, ta, ma
    vse64.v v16, (a1)
    mv      a0, t1
    ret
.endm
.irp sew, 8, 16, 32, 64
    lane_index k_lane_index_\sew, \sew
.endr

# The bf16 pack: a0 holds 2 * vl singles, the first vl to vs2 and the next vl to vs1; a1 receives vl words.
    .globl k_pack
k_pack:
    vsetvli t0, a2, e32, m1, ta, ma
    slli    t1, t0, 2
    add     t1, a0, t1
    vle32.v v8, (a0)
    vle32.v v9, (t1)
    sf.vc.v.vv 0x2, v16, v8, v9
    vse32.v v16, (a1)
    mv      a0, t0
    ret

# The f32 minimum and maximum (sf.vc.v.vv 0x0, 0x1): a0 holds vl singles to vs2, a1 vl singles to vs1; a2 receives
# the minimums then the maximums, vl each.
.macro extremes name, lmul, vd, vs2, vs1, vd2
    .globl \name
\name:
    vsetvli t0, a3, e32, \lmul, ta, ma
    vle32.v \vs2, (a0)
    vle32.v \vs1, (a1)
    sf.vc.v.vv 0x0, \vd, \vs2, \vs1
    sf.vc.v.vv 0x1, \vd2, \vs2, \vs1
    slli    t1, t0, 2
    add     t1, a2, t1
    vse32.v \vd, (a2)
    vse32.v \vd2, (t1)
    mv      a0, t0
    ret
.endm
    extremes k_extremes_m1, m1, v16, v8, v9, v17
    extremes k_extremes_m8, m8, v16, v0, v8, v24

# The bf16 unpack: a0 holds vl words (2 * vl bf16); a1 receives 2 * vl singles, unpack_lo's then unpack_hi's.
    .globl k_unpack
k_unpack:
    vsetvli t0, a2, e32, m1, ta, ma
    vle32.v v8, (a0)
    sf.vc.v.iv 0x2, v16, v8, 8
    sf.vc.v.iv 0x2, v17, v8, 9
    slli    t1, t0, 2
    add     t1, a1, t1
    vse32.v v16, (a1)
    vse32.v v17, (t1)
    mv      a0, t0
    ret

# The products of a0's vl bf16 (k_bf16_macc_scalar: of a0's one) and a1's added to a2's vl singles, in place.
    .option push
    .option arch, +zvfbfwma
    .globl k_bf16_macc
k_bf16_macc:
    vsetvli t0, a3, e16, m1, ta, ma
    vle16.v v8, (a0)
    vle16.v v9, (a1)
    vle32.v v10, (a2)
    vfwmaccbf16.vv v10, v8, v9
    vse32.v v10, (a2)
    mv      a0, t0
    ret

    .globl k_bf16_macc_scalar
k_bf16_macc_scalar:
    vsetvli t0, a3, e16, m1, ta, ma
    fmv.h.x ft0, a0
    vle16.v v9, (a1)
    vle32.v v10, (a2)
    vfwmaccbf16.vf v10, ft0, v9
    vse32.v v10, (a2)
    mv      a0, t0
    ret
    .option pop

# The E4M3B11 unpack: a0 holds vl bytes, loaded at 8 bits under the 32-bit vtype (one register at LMUL 4); a1 receives
# the vl singles unpack_b11 (sf.vc.v.iv 0x2, field 10) widens them to.
    .globl k_unpack_b11
k_unpack_b11:
    vsetvli t0, a2, e32, m4, ta, ma
    vle8.v  v8, (a0)
    sf.vc.v.iv 0x2, v16, v8, 10
    vse32.v v16, (a1)
    mv      a0, t0
    ret

# A tile folded across the lanes (xlu_push_reduce, sf.vc.ivv 2): the field at 19:15 is the kind, 0 max, 1 sum,
# 2 min, 3 argmax, 4 argmin; f32 (e32) for every kind, bf16 (e16) for max and min.
.macro cross_fold name, kind, sew=32, lmul=m8
    .globl \name
\name:
    vsetvli t0, a2, e\sew, \lmul, ta, ma
    vle\sew\().v v8, (a0)
    sf.vc.ivv 0x2, v24, v8, \kind
    mv      a0, t0
    ret
.endm
    cross_fold k_cross_fold_max, 0
    cross_fold k_cross_fold_sum, 1
    cross_fold k_cross_fold_min, 2
    cross_fold k_cross_fold_argmax, 3
    cross_fold k_cross_fold_argmin, 4
    cross_fold k_cross_fold_max_16, 0, 16, m4
    cross_fold k_cross_fold_min_16, 2, 16, m4
    cross_fold k_cross_fold_sum_16, 1, 16, m4
    cross_fold k_cross_fold_argmax_16, 3, 16, m4
# [4] of the field: the push closes its tile.
    cross_fold k_cross_fold_max_last, 16-32
    cross_fold k_cross_fold_sum_last, 17-32

    .section .rodata
    .p2align 3
    .quad __start_pytorchsim_compute_kernel
    .quad __stop_pytorchsim_compute_kernel
