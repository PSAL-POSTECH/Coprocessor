// A TPU's special-function unit around one EUP: an input queue, a pipeline of tpu_sfu_latency_cycles
// taking one register a cycle, an output queue. sfu_push computes f(vs2) at issue, a register at a
// time, into the input queue, f named by its field (PUSHED); sfu_pop takes the results back in push
// order once they are out. tpu_sfu_issue_width of them start a cycle, one push at most. sfu_push is sf.vc.vv 3 (reads vs2, writes nothing; its 11:7 immediate
// names the function), sfu_pop sf.vc.v.x 3 (writes vd).
#ifndef TPU_SFU_HPP
#define TPU_SFU_HPP

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <vector>

#if defined(__x86_64__)
#include <immintrin.h>

// glibc 2.35's libmvec, 8 floats a call; AArch64 has none before glibc 2.38, so arm64 stays scalar.
extern "C" {
__m256 _ZGVdN8v_exp2f(__m256);
__m256 _ZGVdN8v_sinf(__m256);
__m256 _ZGVdN8v_cosf(__m256);
__m256 _ZGVdN8v_logf(__m256);
__m256 _ZGVdN8v_log2f(__m256);
__m256 _ZGVdN8v_atanf(__m256);
__m256 _ZGVdN8v_erff(__m256);
__m256 _ZGVdN8v_tanhf(__m256);
}
#define SFU_FLOATS(f) on_floats<::f, _ZGVdN8v_##f>
#else
#define SFU_FLOATS(f) on_floats<::f>
#endif

#include "../required.hpp"
#include "machine.hpp"

#include "values.hpp"

namespace tpu {

class Sfu : public cp::Unit {
  using Cycle = cp::Cycle;
  using Insn = cp::Insn;

  // One register's results: `count` floats a lane, lane by lane at element [lane * stride + k],
  // in one allocation.
  struct Register {
    uint32_t count = 0;
    uint32_t stride = 0;
    uint32_t bits = 32;         // of an element: 16 is bf16, computed in f32 and rounded at the end
    std::vector<float> values;
  };

 public:
  static constexpr uint32_t FUNCTION = 0xFE00707F;
  static constexpr cp::Encoding SFU_PUSH{0x2E00005B, FUNCTION, "sfu_push"};
  static constexpr cp::Encoding SFU_POP{0x0C00405B, FUNCTION, "sfu_pop"};

  // `name` is the component as its statistics report it; the model that holds the component says
  // it.
  Sfu(cp::Model &model, const char *name) : cp::Unit(model, name) {
    for (const cp::Encoding *e : ALL) {
      register_insn(*e);
    }
  }

  void configure(const cp::Params &config) override {
    const uint64_t latency = examples::required(config, LATENCY_KEY, "the EUP's pipeline depth");
    if (latency == 0) {
      throw cp::ParamError(LATENCY_KEY, "0", "is not a pipeline depth: at least 1");
    }
    const uint64_t entries =
        examples::required(config, QUEUE_KEY, "the registers the input and the output queue hold");
    if (entries < 1 || entries > UINT32_MAX) {
      throw cp::ParamError(QUEUE_KEY, config.get(QUEUE_KEY), "is not a queue size");
    }
    const uint64_t width = examples::required(config, WIDTH_KEY, "the instructions the unit starts a cycle");
    if (width < 1 || width > UINT32_MAX) {
      throw cp::ParamError(WIDTH_KEY, config.get(WIDTH_KEY), "is not an issue width: at least 1");
    }
    issue_.set_width(width);
    instructions_.set_capacity(width);
    insns().configure(2 * width, width);
    pipeline_.configure(latency, 1);
    input_.configure(entries);
    output_.configure(entries);
  }

  void reset() override { moved_ = 0; }

  // The EUP's finished register moves into the output queue, if it has room; the input queue's
  // front enters; then the instructions at the head, in their order.
  void cycle() override {
    if (pipeline_.length() && output_.push(std::move(pipeline_.front()))) {
      pipeline_.pop();
    }
    if (input_.length() && pipeline_.available()) {
      if (pipeline_.push(std::move(input_.front()))) {
        input_.pop();
      }
    }
    while (insns().length() && issue_.available() &&
           (form(insns().front()) != SFU_PUSH.match || push_.available()) && issue_head(insns().front())) {
      if (!issue_.utilize(1) || (form(insns().front()) == SFU_PUSH.match && !push_.utilize(1))) {
        std::abort();
      }
      insns().pop();
      instructions_.add(1);
      moved_ = 0;
    }
  }

  // What the cp_trace line adds to an issue: the EUP's queues.
  void trace_queues(const cp::Insn &) const override {
    std::printf(", input queue %u, output queue %u", static_cast<uint32_t>(input_.size()),
                static_cast<uint32_t>(output_.size()));
  }

 private:
  // One cycle of the head: a push queues, a pop takes, what fits, and both complete with their last
  // register. An unsupported element width, a function the push does not compute, or a pop with
  // nothing left to take, is a fault. True: the head leaves insns().
  bool issue_head(const Insn &in) {
    const uint32_t registers = cp::group_size(in);
    const bool push = form(in) == SFU_PUSH.match;
    if (!supported(in)) {
      fail(in, message("%s: an element of %u bits is not supported",
                       push ? SFU_PUSH.name : SFU_POP.name, in.sew_bits));
      return true;
    }
    if (push && cp::rd(in) >= std::size(PUSHED)) {
      fail(in, message("sfu_push: function %u is none of the %zu it computes", cp::rd(in),
                       std::size(PUSHED)));
      return true;
    }

    if (push) {
      for (; moved_ < registers && input_.available(); moved_++) {
        Register row;
        if (functional()) {
          const cp::ExecContext &ctx = this->ctx();
          row = compute(ctx, in, moved_);
        }
        if (!input_.push(std::move(row))) {
          break;
        }
      }
      if (moved_ == registers) {
        complete(in);
      }
      return moved_ == registers;
    }

    for (; moved_ < registers && output_.length(); moved_++) {
      const Register row = output_.pop();
      if (functional()) {
        if (row.bits != in.sew_bits) {
          fail(in, message("sfu_pop: elements of %u bits of a result of %u-bit ones", in.sew_bits, row.bits));
          return true;
        }
        const cp::ExecContext &ctx = this->ctx();
        store(ctx, in, moved_, row);
      }
    }
    if (moved_ == registers) {
      complete(in);
    } else if (!input_.size() && pipeline_.idle() && !output_.size()) {
      fail(in, message("sfu_pop: lane %u has no pushed result left", 0u));
      return true;
    }
    return moved_ == registers;
  }

  // Register j of vs2's group through f = PUSHED[the field at 11:7], up to vl (0 is 2^x, the v6e's
  // vpow2, so a push of x * log2(e) is exp).
  static Register compute(const cp::ExecContext &ctx, const Insn &in, uint32_t j) {
    const uint32_t per = ctx.vlen_bits() / in.sew_bits;
    const uint32_t from = j * per;
    const uint32_t to = std::min(in.vl, from + per);
    const uint32_t vs = cp::rs2(in);
    Register out;
    out.count = to > from ? to - from : 0;
    out.stride = per;
    out.bits = in.sew_bits;
    out.values.resize(size_t{ctx.num_lanes()} * per);
    std::vector<float> wide(in.sew_bits == 16 ? per : 0);
    for (uint32_t lane = 0; lane < ctx.num_lanes(); lane++) {
      const float *src = wide.data();
      if (in.sew_bits == 16) {
        std::transform(ctx.vreg<uint16_t>(lane, vs) + from, ctx.vreg<uint16_t>(lane, vs) + from + out.count,
                       wide.begin(), bf16_to_float);
      } else {
        src = ctx.vreg<float>(lane, vs) + from;
      }
      PUSHED[cp::rd(in)](src, out.values.data() + size_t{lane} * per, out.count);
    }
    return out;
  }

  // Register j of vd's group from a buffer, up to vl.
  static void store(const cp::ExecContext &ctx, const Insn &in, uint32_t j, const Register &got) {
    const uint32_t from = j * (ctx.vlen_bits() / in.sew_bits);
    if (!got.count) {
      return;
    }
    const uint32_t n = std::min(got.count, in.vl > from ? in.vl - from : 0);
    for (uint32_t lane = 0; lane < ctx.num_lanes(); lane++) {
      const float *src = got.values.data() + size_t{lane} * got.stride;
      if (in.sew_bits == 16) {
        std::transform(src, src + n, ctx.vreg_mut<uint16_t>(lane, cp::rd(in)) + from, float_to_bf16);
      } else {
        std::copy_n(src, n, ctx.vreg_mut<float>(lane, cp::rd(in)) + from);
      }
    }
  }

  // 1 / x, a plain division.
  static void reciprocal(const float *src, float *dst, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
      dst[i] = 1.0f / src[i];
    }
  }

  // 1 / sqrt(x), as the v6e's compiler folds vrsqrt.f32 but for subnormals, which are not flushed: a zero's is an
  // infinity of its sign, a negative's a NaN.
  static void rsqrt(const float *src, float *dst, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
      dst[i] = 1.0f / std::sqrt(src[i]);
    }
  }

  // F over n floats, a call a lane.
#if defined(__x86_64__)
  template <float (*F)(float), __m256 (*V)(__m256)>
  static void on_floats(const float *src, float *dst, uint32_t n) {
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
      _mm256_storeu_ps(dst + i, V(_mm256_loadu_ps(src + i)));
    }
    for (; i < n; i++) {
      dst[i] = F(src[i]);
    }
  }
#else
  template <float (*F)(float)>
  static void on_floats(const float *src, float *dst, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
      dst[i] = F(src[i]);
    }
  }
#endif

  // sfu_push and sfu_pop take f32, and bf16 where an element has 16 bits: a register either way.
  static bool supported(const cp_insn &in) { return in.sew_bits == 32 || in.sew_bits == 16; }

  static uint32_t form(const cp_insn &in) { return in.bits & FUNCTION; }

  static inline const cp::Encoding *const ALL[] = {&SFU_PUSH, &SFU_POP};
  static inline void (*const PUSHED[])(const float *, float *, uint32_t) = {
      SFU_FLOATS(exp2f), SFU_FLOATS(erff), SFU_FLOATS(tanhf), SFU_FLOATS(sinf), SFU_FLOATS(cosf),
      SFU_FLOATS(logf), SFU_FLOATS(atanf), SFU_FLOATS(log2f), reciprocal, rsqrt};
  static constexpr const char *LATENCY_KEY = "tpu_sfu_latency_cycles";
  static constexpr const char *QUEUE_KEY = "tpu_sfu_queue_registers";
  static constexpr const char *WIDTH_KEY = "tpu_sfu_issue_width";

  cp::Counter instructions_{*this, "instructions", 1};
  cp::Port issue_{*this, "issue", 1};
  cp::Port push_{*this, "push", 1};
  cp::Queue<Register> input_{*this, "eup_input"};
  cp::Pipeline<Register> pipeline_{*this, "eup"};
  cp::Queue<Register> output_{*this, "eup_output"};
  uint32_t moved_ = 0;
};

}  // namespace tpu

#endif
