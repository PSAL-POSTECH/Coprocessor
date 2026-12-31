// The instruction types: Cycle, Id, Encoding, Insn (an issued instruction) and the field
// readers rd, rs1, rs2, funct3, group_size.
#pragma once

#include <cstdint>

#include "coprocessor.h"

namespace cp {

using Cycle    = cp_cycle_t;
using Encoding = cp_encoding;
using Id       = cp_id_t;

// Returned by issue when the latency is not known yet: ready() says when the result is ready.
constexpr Cycle    Unknown   = CP_LATENCY_UNKNOWN;
constexpr uint64_t UNLIMITED = UINT64_MAX;

// An issued instruction: the simulator's fields and the id ready() and commit name it by (0 in
// valid()).
struct Insn : cp_insn {
  Id id = 0;
};

// A field that names a vector register has bits 7:5 of its number in the word in front.
inline uint32_t rd(const cp_insn &insn) { return ((insn.bits >> 7) & 0x1f) | ((insn.wide >> 7) & 7) << 5; }
inline uint32_t rs1(const cp_insn &insn) { return ((insn.bits >> 15) & 0x1f) | ((insn.wide >> 10) & 7) << 5; }
inline uint32_t rs2(const cp_insn &insn) { return ((insn.bits >> 20) & 0x1f) | ((insn.wide >> 13) & 7) << 5; }
inline uint32_t funct3(const cp_insn &insn) { return (insn.bits >> 12) & 0x7; }

// Registers in one vector operand's group.
uint32_t group_size(const cp_insn &insn);

}  // namespace cp
