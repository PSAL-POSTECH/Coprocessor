/* Compiles only when QEMU's coprocessor.h (-DQEMU_HEADER) agrees with include/coprocessor.h on the ABI version, the
   layout of vcix_encoding, vcix_insn, vcix_config and vcix_host, and the offset of each vcix_model field it keeps. */
#include <stddef.h>
#include "coprocessor.h"

enum { ours_abi = COPROCESSOR_ABI_VERSION };
#undef COPROCESSOR_ABI_VERSION
#undef COPROCESSOR_H
#define vcix_encoding qemu_vcix_encoding
#define vcix_insn qemu_vcix_insn
#define vcix_config qemu_vcix_config
#define vcix_host qemu_vcix_host
#define vcix_model qemu_vcix_model
#define vcix_owner qemu_vcix_owner
#define coprocessor_model qemu_coprocessor_model
#include QEMU_HEADER
#undef vcix_encoding
#undef vcix_insn
#undef vcix_config
#undef vcix_host
#undef vcix_model

_Static_assert(ours_abi == COPROCESSOR_ABI_VERSION, "ABI version");
#define SAME_SIZE(T) _Static_assert(sizeof(T) == sizeof(qemu_##T), #T)
#define SAME_AT(T, f) _Static_assert(offsetof(T, f) == offsetof(qemu_##T, f), #T "." #f)
SAME_SIZE(vcix_encoding); SAME_AT(vcix_encoding, match); SAME_AT(vcix_encoding, mask); SAME_AT(vcix_encoding, name);
SAME_SIZE(vcix_insn); SAME_AT(vcix_insn, bits); SAME_AT(vcix_insn, vl); SAME_AT(vcix_insn, sew_bits); SAME_AT(vcix_insn, lmul_log2);
SAME_SIZE(vcix_config); SAME_AT(vcix_config, ctx); SAME_AT(vcix_config, get);
SAME_SIZE(vcix_host); SAME_AT(vcix_host, ctx); SAME_AT(vcix_host, lanes); SAME_AT(vcix_host, vlen_bits);
SAME_AT(vcix_host, vreg); SAME_AT(vcix_host, xreg_read); SAME_AT(vcix_host, xreg_write); SAME_AT(vcix_host, freg_bits);
SAME_AT(vcix_host, csr_read); SAME_AT(vcix_host, mem_read); SAME_AT(vcix_host, mem_write);
SAME_AT(vcix_model, abi_version); SAME_AT(vcix_model, name); SAME_AT(vcix_model, encodings);
SAME_AT(vcix_model, num_encodings); SAME_AT(vcix_model, create); SAME_AT(vcix_model, destroy); SAME_AT(vcix_model, execute);
_Static_assert(sizeof(qemu_vcix_model) == offsetof(vcix_model, execute) + sizeof(void *), "QEMU's vcix_model ends at execute");
