// Unit: a part of the model: encodings, blocks, plain copyable members, and cycle().
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "cp/counter.hpp"
#include "cp/exec_context.hpp"
#include "cp/insn.hpp"
#include "cp/queue.hpp"

namespace cp {

class Model;
class Params;

// A part of the model: encodings, blocks, plain copyable members (all state copied by value: no
// pointer to state, no reading another unit), and cycle(), which moves only when it has work. An
// instruction it owns is accepted when valid() and insns() has room, and pushed there; complete()
// ends it, fail() ends it as a wrong program.
class Unit {
 public:
  Unit(Model &model, const char *name);
  virtual ~Unit() = default;
  const char *name() const { return name_; }

  // The cycle the simulator is in; what every block reads.
  Cycle now() const;

  // Reads its keys; sizes insns() (default: depth 2, one a cycle) and its blocks. Before any other
  // call.
  virtual void configure(const Params &);

  // Back to what configure left, for the plain members; the framework empties the blocks.
  virtual void reset();

  // Flow control only, as an RTL ready: false while the unit cannot take the instruction this
  // cycle. A wrong instruction is accepted and ends in fail().
  virtual bool valid(const Insn &) const { return true; }

  virtual void cycle() = 0;

  // Under cp_trace: the unit's queues after an issue, one line fragment. Default prints nothing.
  virtual void trace_queues(const Insn &) const;

 protected:
  // In the constructor: instructions with (bits & mask) == match go to this unit.
  void register_insn(const Encoding &encoding);

  Queue<Insn> &insns() { return insns_; }
  const Queue<Insn> &insns() const { return insns_; }

  // ready(insn.id) is true from this cycle on (gem5); the functional host's execute of it returns
  // after this cycle.
  void complete(const Insn &insn);

  // The instruction can never end (a wrong field, an order the program got wrong): completes it
  // as failed. gem5 prints why and exits with exit_code when it commits (a squashed one never
  // does); Spike as its execute() returns.
  void fail(const Insn &insn, const std::string &why, int exit_code = 1);

  // True only inside Model::execute: the functional host is there to read.
  bool functional() const;

  // The functional host; the run stops when asked on gem5.
  const ExecContext &ctx() const;

  // Tells the model's stall check the unit is alive: for work that is no Queue or Pipeline motion.
  void moved();

 private:
  friend class Block;
  friend class Counter;
  friend class Model;

  template <class T>
  T &at(ptrdiff_t offset) const;

  Model &model() const;
  const Encoding *encoding(const cp_insn &insn) const;

  std::vector<Encoding>  encodings_;
  std::vector<ptrdiff_t> blocks_;
  std::vector<ptrdiff_t> counters_;
  const char            *name_;
  ptrdiff_t              to_model_;
  uint64_t               motion_ = 0;
  Queue<Insn>            insns_{*this, "insns"};
};

}  // namespace cp
