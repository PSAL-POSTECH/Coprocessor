// A TPU v3 TensorCore as one model, libtpuv3.so: the tpu example's units and its matrix unit
// (tpu/mxu.hpp), its shape the machine description's. The v3's: 128 x 128 on 128 lanes, so an
// operand is one register (tpu_mxu_registers: 1), a bfloat16 row a cycle
// (tpu_mxu_macs_per_pe bf16: 1), which gives 123 TFLOPS a chip at 940 MHz. The TensorCore's second MXU is TOGSim's array split, so
// tpu_mxu_units is 1. tpu_mxu_issue_slots: 1 is a placeholder: the TPUv2 bundle has one push slot,
// for its one MXU and the transpose unit (Norrie et al., IEEE Micro 2021, p.4; Jouppi et al., CACM
// 2020, p.70); the v3's, for two MXUs, no source states. tpu_mxu_macs_per_pe int8: 1 is an int8 row
// a cycle, as a bfloat16 one: no source gives the v3 an int8 rate above its bfloat16 rate. It has
// no fp8 in tpu_mxu_macs_per_pe: the v3 has no 8-bit float, so its operand is refused.
#include "cp.hpp"

#include "tpu/machine.hpp"
#include "tpu/misc.hpp"
#include "tpu/mxu.hpp"
#include "tpu/sfu.hpp"
#include "tpu/xlu.hpp"

namespace {

class Tpuv3 final : public cp::Model {
 public:
  Tpuv3() : cp::Model("tpuv3") {}

 private:
  tpu::Sfu        sfu_{*this, "TPUV3_SFU"};
  tpu::Misc       misc_{*this, "TPUV3_MISC"};
  tpu::Xlu        xlu_{*this, "TPUV3_XLU"};
  tpu::Mxu        mxu_{*this, "TPUV3_MXU"};
};

}

CP_REGISTER_MODEL(Tpuv3)
