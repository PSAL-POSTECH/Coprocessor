// ExecContext: the functional host's registers and memory (Spike, QEMU).
#pragma once

#include <cstddef>
#include <cstdint>

#include "coprocessor.h"

namespace cp {

// The functional host's registers and memory (Spike, QEMU).
class ExecContext {
 public:
  explicit ExecContext(const cp_exec_context *h);
  uint32_t num_lanes() const;
  uint32_t vlen_bits() const;

  // Register `reg` of lane `lane`; that lane's registers from there on follow it, vlen_bits / 8 bytes
  // apart, so a register group is one array of T. Lanes are not contiguous with each other.
  template <class T>
  const T *vreg(uint32_t lane, uint32_t reg) const;

  template <class T>
  T *vreg_mut(uint32_t lane, uint32_t reg) const;

  uint64_t read_xreg(uint32_t reg) const;
  void write_xreg(uint32_t reg, uint64_t v) const;
  uint64_t read_freg(uint32_t reg) const;
  uint64_t read_csr(uint32_t number) const;

  void read_mem(uint64_t addr, void *dst, size_t n) const;
  void write_mem(uint64_t addr, const void *src, size_t n) const;

 private:
  const cp_exec_context *h_;
};

template <class T>
const T *ExecContext::vreg(uint32_t lane, uint32_t reg) const {
  return static_cast<const T *>(h_->vreg(h_->ctx, lane, reg, 0));
}

template <class T>
T *ExecContext::vreg_mut(uint32_t lane, uint32_t reg) const {
  return static_cast<T *>(h_->vreg(h_->ctx, lane, reg, 1));
}

}  // namespace cp
