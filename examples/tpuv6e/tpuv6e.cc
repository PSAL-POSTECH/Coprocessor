// Example: a TPU v6e as one model, libtpuv6e.so: the tpu example's special-function, misc and
// cross-lane units, and its matrix unit (tpu/mxu.hpp) in the v6e's shape, in place of the systolic
// array and the multi-precision array. On one v6e an int8 GEMM takes 0.50 to 0.53 of the bfloat16
// one's time for K >= 512, with the same weight latches and half the pushes and vmatmuls
// (tpu-perf-archive runs/v6e/mxu_int8/probes, PR #16).
#include "cp.hpp"

#include "tpu/machine.hpp"
#include "tpu/misc.hpp"
#include "tpu/mxu.hpp"
#include "tpu/sfu.hpp"
#include "tpu/xlu.hpp"

namespace {

// The v6e's MXU: 256 x 256 on 128 lanes, so an operand is two registers; two MXU slots a bundle,
// shared by its MXUs; a word of two 16-bit rows a cycle, and four int8 rows.
struct Shape {
  static constexpr uint32_t REGISTERS    = 2;
  static constexpr uint64_t SLOTS        = 2;
  static constexpr bool     WORD_A_CYCLE = true;
  static constexpr uint32_t INT8_MACS    = 2;
};

class Tpuv6e final : public cp::Model {
 public:
  Tpuv6e() : cp::Model("tpuv6e") {}

 private:
  tpu::Sfu        sfu_{*this, "TPUV6E_SFU"};
  tpu::Misc       misc_{*this, "TPUV6E_MISC"};
  // XLUs: a push names its unit in rd[3:0], a pop in rs2 (tpu/xlu.hpp). tpu_xlu_count says how
  // many the machine has, at most the four held here.
  tpu::Xlu        xlu_{*this, "TPUV6E_XLU", 0};
  tpu::Xlu        xlu1_{*this, "TPUV6E_XLU1", 1};
  tpu::Xlu        xlu2_{*this, "TPUV6E_XLU2", 2};
  tpu::Xlu        xlu3_{*this, "TPUV6E_XLU3", 3};
  tpu::Mxu<Shape> mxu_{*this, "TPUV6E_MXU"};
};

}

CP_REGISTER_MODEL(Tpuv6e)
