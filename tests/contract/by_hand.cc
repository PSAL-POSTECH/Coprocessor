// Test model: a descriptor written by hand, tick and reset NULL. A pop's result is ready fifteen cycles after its issue: `ready` says when, or built with READY=0 issue says so and `ready` is NULL too.
#include <cinttypes>
#include <cstdio>
#include <map>

#include "coprocessor.h"

namespace {

constexpr cp_cycle_t CYCLES = 15;

struct State {
  std::map<cp_id_t, cp_cycle_t> pops;
  cp_cycle_t last_pop = 0;
};

bool is_pop(const cp_insn *insn) { return ((insn->bits >> 25) & 1) == 0; }
bool is_use(const cp_insn *insn) { return (insn->bits >> 28) == 2; }

cp_cycle_t issue(void *self, const cp_insn *insn, cp_id_t id, cp_cycle_t now) {
  State &state = *static_cast<State *>(self);
  if (is_pop(insn)) {
    state.pops[id] = now;
    state.last_pop = now;
    return READY ? CP_LATENCY_UNKNOWN : CYCLES;
  }
  if (is_use(insn)) {
    printf("[model] issue use, %" PRIu64 " cycles after the pop\n", now - state.last_pop);
    fflush(stdout);
  }
  return 1;
}

int ready(void *self, cp_id_t id, cp_cycle_t now) {
  const State &state = *static_cast<State *>(self);
  const auto pop = state.pops.find(id);
  return pop != state.pops.end() && now >= pop->second + CYCLES;
}

const cp_encoding encodings[] = {{0x5B, 0x7F, "custom-2"}};

const cp_descriptor descriptor = {
    CP_ABI_VERSION,
    "by_hand",
    encodings,
    1,
    [](const cp_params *, char *, size_t) -> void * { return new State; },
    [](void *self) { delete static_cast<State *>(self); },
    [](void *, const cp_exec_context *, const cp_insn *) {},
    [](void *, const cp_insn *, cp_cycle_t) -> int { return 1; },
    issue,
    [](void *self, cp_id_t first, cp_cycle_t) {
      State &state = *static_cast<State *>(self);
      state.pops.erase(state.pops.lower_bound(first), state.pops.end());
    },
    [](void *self, const cp_insn *, cp_id_t id, cp_cycle_t) { static_cast<State *>(self)->pops.erase(id); },
    nullptr,
    READY ? ready : nullptr,
    nullptr,
};

}  // namespace

extern "C" __attribute__((visibility("default"))) const cp_descriptor *cp_get_descriptor(void) { return &descriptor; }
