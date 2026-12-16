// Model: routes each instruction by encoding to its unit, ticks every cycle() then every block, and
// runs the functional host's execute on the same cycles.
#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <string>
#include <vector>

#include "cp/insn.hpp"

namespace cp {

class Counter;
class ExecContext;
class Params;
class Unit;

// The model: routes each instruction by encoding to its unit's insns(), ticks every cycle() then
// every block, answers ready() from complete(), and runs the functional host's execute on the same
// cycles. Squash: Instance's copies; a trap: execute's copy. check_layout refuses a block, unit or
// counter outside the model object.
class Model {
 public:
  explicit Model(const char *name);
  Model(const Model &) = default;
  Model &operator=(const Model &) = default;
  const char *name() const { return name_; }

  // Every unit's encodings, in unit order.
  std::vector<Encoding> encodings() const;

  // Every unit's configure, then cp_trace (0 or 1: a line at every issue and commit), then
  // reset().
  void configure(const Params &params);

  // Functional host: tick until can_accept, push into insns(), tick until complete(); a tick that
  // moves nothing in the instruction's unit ends the run.
  void execute(const ExecContext &ctx, const cp_insn &insn);

  // The simulator's cycle is the model's clock: every call sets now(), and the blocks read it. In
  // a cycle: tick, then ready, then commit, then can_accept and issue. A squashed instruction was
  // never issued.
  bool can_accept(const cp_insn &insn, Cycle now) const;
  Cycle issue(const cp_insn &insn, Id id, Cycle now);
  void commit(const cp_insn &insn, Id id, Cycle now);

  // Every unit's cycle(), then every block's cycle(): pipelines advance, queues count.
  void tick(Cycle now);
  bool ready(Id id, Cycle now) const;
  void reset();

  // Its counters, the same list each time. Asked anew: keep no pointer.
  std::vector<const Counter *> counters() const;

  // The unit that owns the instruction, nullptr if none.
  const Unit *decode(const cp_insn &insn) const;

 protected:
  // True while commit and tick are run again after a squash: skip what must happen once.
  bool replaying() const { return replaying_; }

 private:
  friend class Unit;
  friend class Block;

  template <class M>
  friend class Instance;

  struct Fault {
    Id          id;
    std::string why;
    int         code;
  };

  template <class T>
  T &at(ptrdiff_t offset) const;

  // Every unit, block and counter lies in [this, this + bytes): a copy of the model then reaches
  // its own.
  void check_layout(size_t bytes) const;

  Unit &unit_of(const cp_insn &insn);

  template <class F>
  void each(F &&f) const;

  // can_accept said insns() has room in this cycle: a full one means the simulator issued without
  // asking.
  static void enter(Unit &u, const Insn &insn);

  // Ticks the clock until done(); a tick after which done() is false and u moved nothing repeats
  // forever.
  template <class Done>
  void until(const Unit &u, Done &&done);

  // The commit without its trace line: what execute runs, as no issue was traced.
  void retire(const cp_insn &, Id id, Cycle now);

  // A faulted instruction, as it commits: its why, then the run ends with its exit code.
  void failed(Id id);

  const char *name_of(const cp_insn &insn) const;
  void trace_issue(const cp_insn &insn, Cycle now);
  void trace_commit(const cp_insn &insn, Cycle now);

  const char            *name_;
  std::vector<ptrdiff_t> units_;
  std::vector<Id>        done_;
  std::vector<Fault>     faults_;
  const ExecContext     *ctx_         = nullptr;
  Insn                   executing_{};
  mutable Cycle          now_         = 0;
  Id                     spike_id_    = 0;
  bool                   replaying_   = false;
  bool                   trace_       = false;
  bool                   issued_any_  = false;
  Cycle                  last_issue_  = 0;
  std::deque<Cycle>      in_flight_;
};

}  // namespace cp
