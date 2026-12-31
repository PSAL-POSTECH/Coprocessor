// Example model, a descriptor filled by hand: owns custom-2 and custom-1, prints what each call is
// given (the config at create, execute, issue, commit), computes nothing. A squash takes back the
// issued instructions from its first id on.
#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>

#include "coprocessor.h"

namespace {

inline uint32_t rd(const cp_insn &insn) { return ((insn.bits >> 7) & 0x1f) | ((insn.wide >> 7) & 7) << 5; }
inline uint32_t rs1(const cp_insn &insn) { return ((insn.bits >> 15) & 0x1f) | ((insn.wide >> 10) & 7) << 5; }
inline uint32_t rs2(const cp_insn &insn) { return ((insn.bits >> 20) & 0x1f) | ((insn.wide >> 13) & 7) << 5; }
inline uint32_t funct3(const cp_insn &insn) { return (insn.bits >> 12) & 0x7; }
inline uint32_t group_size(const cp_insn &insn) {
  return insn.lmul_log2 > 0 ? 1u << insn.lmul_log2 : 1u;
}

constexpr uint32_t   MATCH_CUSTOM_2 = 0x5B;
constexpr uint32_t   MATCH_CUSTOM_1 = 0x2B;
constexpr uint32_t   MASK_OPCODE    = 0x7F;
constexpr cp_cycle_t RECOVERY       = 3;

bool is_custom_1(const cp_insn &insn) {
  return (insn.bits & MASK_OPCODE) == MATCH_CUSTOM_1;
}

// Which fields of a custom-2 instruction are registers, by the VCIX operand rules.
struct VcixOperands {
  explicit VcixOperands(const cp_insn &insn)
      : shape(insn.bits >> 28),
        vd_written(((insn.bits >> 25) & 1) == 0),
        rs1_kind(funct3(insn)) {}

  uint32_t shape;
  bool     vd_written;
  uint32_t rs1_kind;

  bool reads_vs2() const { return shape != 0x0; }
  bool reads_vd() const { return shape == 0xa || shape == 0xf; }
  bool reads_vs1() const { return rs1_kind == 0; }
  bool any_vector() const { return vd_written || reads_vd() || reads_vs2() || reads_vs1(); }
};

void print_fields(const char *who, const cp_insn &insn) {
  if (is_custom_1(insn)) {
    printf("[%s] insn=%08" PRIx32 " funct7=%02x rs2=%-2u rs1=%-2u funct3=%u rd=%-2u",
           who, insn.bits, insn.bits >> 25, rs2(insn), rs1(insn), funct3(insn), rd(insn));
  } else {
    printf("[%s] insn=%08" PRIx32 " funct6=%02x vm=%u f24_20=%-2u f19_15=%-2u funct3=%u f11_7=%-2u",
           who, insn.bits, insn.bits >> 26, (insn.bits >> 25) & 1, rs2(insn), rs1(insn),
           funct3(insn), rd(insn));
  }
  printf(" | vl=%u sew=%u lmul=2^%d", insn.vl, insn.sew_bits, insn.lmul_log2);
}

// At most the first two elements of the register in lane 0.
void print_vreg(const cp_exec_context &context, const cp_insn &insn, uint32_t reg) {
  const uint32_t bytes = insn.sew_bits / 8;
  const uint32_t count = std::min<uint32_t>(insn.vl, 2);
  if (count == 0 || bytes == 0 || bytes > sizeof(uint64_t)) {
    return;
  }

  const uint8_t *data = static_cast<const uint8_t *>(context.vreg(context.ctx, 0, reg, 0));
  printf(count == 1 ? " v%u[0]=" : " v%u[0..1]=", reg);
  for (uint32_t i = 0; i < count; i++) {
    uint64_t element = 0;
    memcpy(&element, data + i * bytes, bytes);
    printf("%s0x%0*" PRIx64, i ? "," : "", static_cast<int>(2 * bytes), element);
  }
}

// One instance: the latency, whether an instruction is in flight, and for each issued one the
// busy_until_ it found.
struct State {
  uint64_t                      latency    = 5;
  bool                          in_flight  = false;
  cp_cycle_t                    busy_until = 0;
  std::map<cp_id_t, cp_cycle_t> issued;
};

State &state(void *self) { return *static_cast<State *>(self); }

void *create(const cp_params *params, char *error, size_t error_size) {
  auto *s = new State;
  const char *latency = params->get(params->ctx, "print_args_latency_cycles");
  if (latency) {
    char *end = nullptr;
    s->latency = std::strtoull(latency, &end, 0);
    if (!*latency || *end) {
      std::snprintf(error, error_size,
                    "print_args_latency_cycles: '%s' is not an unsigned integer", latency);
      delete s;
      return nullptr;
    }
  }

  const char *lanes = params->get(params->ctx, "vpu_num_lanes");
  printf("[config ] print_args_latency_cycles=%" PRIu64 " vpu_num_lanes=%s\n",
         s->latency, lanes ? lanes : "(unset)");
  fflush(stdout);
  return s;
}

void destroy(void *self) { delete &state(self); }

void execute(void *, const cp_exec_context *context, const cp_insn *p) {
  const cp_insn &insn = *p;
  const auto xreg = [&](uint32_t reg) {
    return context->read_xreg(context->ctx, reg);
  };

  print_fields("execute", insn);
  printf(" lanes=%u", context->num_lanes(context->ctx));
  if (is_custom_1(insn)) {
    printf(" x[%u]=0x%" PRIx64 " x[%u]=0x%" PRIx64 "\n",
           rs1(insn), xreg(rs1(insn)), rs2(insn), xreg(rs2(insn)));
    fflush(stdout);
    return;
  }

  const VcixOperands operands(insn);
  if (operands.rs1_kind == 4) {
    printf(" x[%u]=0x%" PRIx64, rs1(insn), xreg(rs1(insn)));
  }
  if (operands.rs1_kind == 5) {
    printf(" f[%u]=0x%016" PRIx64, rs1(insn), context->read_freg(context->ctx, rs1(insn)));
  }
  if (operands.reads_vd()) {
    print_vreg(*context, insn, rd(insn));
  }
  if (operands.reads_vs2()) {
    print_vreg(*context, insn, rs2(insn));
  }
  if (operands.reads_vs1()) {
    print_vreg(*context, insn, rs1(insn));
  }
  printf("\n");
  fflush(stdout);
}

int can_accept(void *self, const cp_insn *, cp_cycle_t now) {
  return !state(self).in_flight && now >= state(self).busy_until;
}

cp_cycle_t issue(void *self, const cp_insn *p, cp_id_t id, cp_cycle_t now) {
  State &s = state(self);
  const cp_insn &insn = *p;
  const bool vector = !is_custom_1(insn) && VcixOperands(insn).any_vector();
  const cp_cycle_t cycles = s.latency * (vector ? group_size(insn) : 1);

  print_fields("issue  ", insn);
  printf(" | cycle=%" PRIu64 " ready=%" PRIu64 "\n", now, now + cycles);
  fflush(stdout);

  s.issued[id] = s.busy_until;
  s.in_flight = true;
  return cycles;
}

void squash(void *self, cp_id_t first, cp_cycle_t) {
  State &s = state(self);
  const auto from = s.issued.lower_bound(first);
  if (from == s.issued.end()) {
    return;
  }
  s.busy_until = from->second;
  s.issued.erase(from, s.issued.end());
  s.in_flight = !s.issued.empty();
}

void commit(void *self, const cp_insn *p, cp_id_t id, cp_cycle_t now) {
  State &s = state(self);
  if (!s.issued.erase(id)) {
    return;
  }
  s.in_flight = !s.issued.empty();
  s.busy_until = now + RECOVERY;

  print_fields("commit ", *p);
  printf(" | cycle=%" PRIu64 "\n", now);
  fflush(stdout);
}

void reset(void *self) {
  State &s = state(self);
  s.in_flight = false;
  s.busy_until = 0;
  s.issued.clear();
}

const cp_encoding encodings[] = {
    {MATCH_CUSTOM_2, MASK_OPCODE, "vcix"},
    {MATCH_CUSTOM_1, MASK_OPCODE, "custom1"},
};

// The descriptor: tick is null; ready is null because issue returns the latency; num_stats, stat
// and read_stats are null.
const cp_descriptor descriptor = {
    CP_ABI_VERSION,
    "print_args",
    encodings,
    2,
    create,
    destroy,
    execute,
    can_accept,
    issue,
    squash,
    commit,
    nullptr,
    nullptr,
    reset,
    nullptr,
    nullptr,
    nullptr,
};

}  // namespace

extern "C" __attribute__((visibility("default"))) const cp_descriptor *cp_get_descriptor(void) {
  return &descriptor;
}
