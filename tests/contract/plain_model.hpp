// A model written without units, with the members Instance<M> needs, so the contract tests can drive issue
// latency, ready and commit by hand.
#pragma once

#include "cp.hpp"

namespace cp_test {

using namespace cp;

class PlainModel {
 public:
  virtual ~PlainModel() = default;
  virtual const char *name() const = 0;
  virtual std::vector<Encoding> encodings() const = 0;
  virtual void configure(const Params &) {}
  virtual void execute(const ExecContext &ctx, const cp_insn &insn) = 0;
  virtual bool can_accept(const cp_insn &insn, Cycle now) const = 0;
  virtual Cycle issue(const cp_insn &insn, Id id, Cycle now) = 0;
  virtual void commit(const cp_insn &, Id, Cycle) {}
  virtual void tick(Cycle) {}
  virtual bool ready(Id, Cycle) const { return true; }
  virtual void reset() {}
  virtual std::vector<const Counter *> counters() const { return {}; }
  void check_layout(size_t) const {}

  // Set by Instance while a squash runs tick and commit again.
  bool replaying_ = false;

 protected:
  bool replaying() const { return replaying_; }
};

}  // namespace cp_test
