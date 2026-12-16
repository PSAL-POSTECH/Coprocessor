// Example: a TPU v6e as one model, libtpuv6e.so: the tpu example's special-function, misc and
// cross-lane units, and its matrix unit (tpu/mxu.hpp), its shape the machine description's. The
// v6e's: 256 x 256 on 128 lanes, so an operand is two registers (tpu_mxu_registers: 2); two MXU
// slots a bundle, shared by its MXUs (tpu_mxu_issue_slots: 2); a word of two 16-bit rows a cycle
// (tpu_mxu_word_a_cycle: 1), and four int8 rows (tpu_mxu_int8_macs_per_pe: 2). On one v6e an int8
// GEMM takes 0.50 to 0.53 of the bfloat16 one's time for K >= 512, with the same weight latches and
// half the pushes and vmatmuls (tpu-perf-archive runs/v6e/mxu_int8/probes, PR #16).
#include "cp.hpp"

#include "tpu/machine.hpp"
#include "tpu/misc.hpp"
#include "tpu/mxu.hpp"
#include "tpu/sfu.hpp"
#include "tpu/xlu.hpp"

namespace {

class Tpuv6e final : public cp::Model {
 public:
  Tpuv6e() : cp::Model("tpuv6e") {}

 private:
  tpu::Sfu        sfu_{*this, "TPUV6E_SFU"};
  tpu::Misc       misc_{*this, "TPUV6E_MISC"};
  // XLUs: a push names its unit in rd[3:0], a pop in rs2 (tpu/xlu.hpp). tpu_xlu_units says how
  // many the machine has, at most the four held here.
  tpu::Xlu        xlu_{*this, "TPUV6E_XLU", 0};
  tpu::Xlu        xlu1_{*this, "TPUV6E_XLU1", 1};
  tpu::Xlu        xlu2_{*this, "TPUV6E_XLU2", 2};
  tpu::Xlu        xlu3_{*this, "TPUV6E_XLU3", 3};
  tpu::Mxu        mxu_{*this, "TPUV6E_MXU"};
};

}

CP_REGISTER_MODEL(Tpuv6e)
