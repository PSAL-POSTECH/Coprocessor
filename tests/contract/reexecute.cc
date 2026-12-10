// A unit that counts an instruction, then reads memory, with no simulator: the first read throws as a trap does.
// With reexecute 1 the trap leaves the counter as before and the second execute counts once; with 0 nothing is
// restored and the trapped instruction's count stays.
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "cp.hpp"

namespace {

class Loads : public cp::Unit {
 public:
  explicit Loads(cp::Model &model) : cp::Unit(model, "LOADS") { register_insn({0x0000005B, 0x0000007F, "load"}); }
  void cycle() override {
    if (!insns().length()) return;
    executed_.add(1);
    uint32_t word = 0;
    if (functional()) ctx().read_mem(0x1000, &word, sizeof(word));
    complete(insns().pop());
  }

 private:
  cp::Counter executed_{*this, "executed"};
};

class Reexecute final : public cp::Model {
 public:
  Reexecute() : cp::Model("reexecute") {}

 private:
  Loads loads_{*this};
};

struct Trap {};
int reads = 0;
int failed = 0;

void read_mem(void *, uint64_t, void *dst, size_t bytes) {
  if (reads++ == 0) throw Trap{};
  for (size_t i = 0; i < bytes; i++) static_cast<uint8_t *>(dst)[i] = 0;
}

void expect(bool ok, const char *what) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", what);
  if (!ok) failed = 1;
}

// The counter after one trapped execute and one that completes.
uint64_t executed_after_trap(int reexecute) {
  const cp_descriptor *d = cp::export_descriptor<Reexecute>();
  const cp_params none = {nullptr, [](void *, const char *) -> const char * { return nullptr; }};
  char error[256] = "";
  void *self = d->create(&none, error, sizeof(error));
  if (!self) throw std::runtime_error(error);
  const cp_exec_context context = {nullptr, reexecute, nullptr, nullptr, nullptr, nullptr,
                                   nullptr, nullptr, nullptr, read_mem, nullptr};
  const cp_insn load = {0x0000005B, 1, 32, 0};
  reads = 0;
  try {
    d->execute(self, &context, &load);
  } catch (const Trap &) {
  }
  d->execute(self, &context, &load);
  uint64_t value = 0;
  for (size_t i = 0; i < d->num_stats(self); i++)
    if (std::string(d->stat(self, i)->name) == "executed") {
      std::vector<uint64_t> values(d->num_stats(self));
      d->read_stats(self, values.data());
      value = values[i];
    }
  d->destroy(self);
  return value;
}

}  // namespace

int main() {
  expect(executed_after_trap(1) == 1, "reexecute 1: the trapped execute is undone, the instruction counts once");
  expect(executed_after_trap(0) > 1, "reexecute 0: no copy is restored, the trapped execute's count stays");
  return failed;
}
