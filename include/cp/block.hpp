// Block: a unit's part, a member of it, kept as an offset to its unit; the base of Width, Queue and
// Pipeline.
#pragma once

#include <cstddef>

#include "cp/insn.hpp"

namespace cp {

class Model;
class Unit;

// A unit's part, a member of it, kept as an offset to its unit; label_ "<unit>.<name>" names it in
// messages. Behavior only, no statistic: the framework calls cycle() after every unit's cycle(),
// clear() at reset.
class Block {
 public:
  virtual ~Block() = default;

 protected:
  Block(Unit &u, const char *name);
  Unit &owner() const;
  Cycle now() const;
  void moved() const;

  [[noreturn]] void broken(const char *what) const;

  const char *label_;

 private:
  friend class Model;

  virtual void cycle();
  virtual void clear() = 0;

  ptrdiff_t to_owner_;
};

}  // namespace cp
