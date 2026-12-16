// libexp_unit.so: a unit that computes only vexp (sf.vc.v.iv 0x3, vd, vs2, 0) on a pipeline.
#include <cmath>

#include "cp.hpp"

#include "../required.hpp"

namespace {

class ExpUnit : public cp::Unit {
 public:
  static constexpr cp::Encoding VEXP{0x2C00305B, 0xFE00707F, "vexp"};

  ExpUnit(cp::Model &model, const char *name) : Unit(model, name) {
    register_insn(VEXP);
  }

  // The pipeline has latency L and takes a new row every cycle.
  void configure(const cp::Params &params) override {
    const uint64_t latency =
        examples::required(params, "exp_unit_latency_cycles", "the pipeline's depth");
    if (latency == 0) {
      throw cp::ParamError("exp_unit_latency_cycles", "0", "is not a pipeline depth: at least 1");
    }
    pipe_.configure(latency, 1);
  }

  // Drains the exit first, then fills the entry.
  void cycle() override {
    if (pipe_.length()) {
      const cp::Insn in = pipe_.pop();
      if (functional()) {
        exp_of(ctx(), in);
      }
      complete(in);
    }

    if (insns().length() && pipe_.push(insns().front())) {
      instructions_.add(1);
      insns().pop();
    }
  }

 private:
  static void exp_of(const cp::ExecContext &ctx, const cp::Insn &in) {
    for (uint32_t lane = 0; lane < ctx.num_lanes(); lane++) {
      const float *vs2 = ctx.vreg<float>(lane, cp::rs2(in));
      float       *vd  = ctx.vreg_mut<float>(lane, cp::rd(in));
      for (uint32_t i = 0; i < in.vl; i++) {
        vd[i] = std::exp(vs2[i]);
      }
    }
  }

  cp::Counter            instructions_{*this, "instructions", 1};
  cp::Pipeline<cp::Insn> pipe_{*this, "pipe"};
};

class ExpModel final : public cp::Model {
 public:
  ExpModel() : cp::Model("exp_unit") {}

 private:
  ExpUnit exp_unit_{*this, "ExpUnit"};
};

}  // namespace

CP_REGISTER_MODEL(ExpModel)
