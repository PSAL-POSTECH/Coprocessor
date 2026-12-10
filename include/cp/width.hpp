// Width: per-cycle bandwidth, utilize(n) takes n of available().
#pragma once

#include <cstdint>

#include "cp/block.hpp"
#include "cp/insn.hpp"

namespace cp {

// Per-cycle bandwidth: utilize(n) takes n of available(), which is width() again in every new
// cycle.
class Width : public Block {
 public:
  Width(Unit &u, const char *name, uint64_t width);

  // In configure only.
  void set_width(uint64_t width);

  uint64_t width() const { return width_; }
  uint64_t available() const;

  // More than available() takes nothing and returns false: the work waits for a later cycle.
  [[nodiscard]] bool utilize(uint64_t n);

 private:
  // A reset gives this cycle's room back.
  void clear() override;

  uint64_t width_ = 1;
  uint64_t used_  = 0;
  Cycle    cycle_ = Unknown;
};

}  // namespace cp
