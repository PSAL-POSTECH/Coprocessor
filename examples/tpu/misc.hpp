// A TPU's vector arithmetic and moves with no unit of their own: tpu_misc_issue_width of them a
// cycle, each done tpu_misc_latency_cycles after its issue (the VALU slots a pack, an unpack, a
// minimum or a maximum takes besides are the CPU's, gem5/machine.py): the lane number, the bf16 pack and unpack,
// the E4M3B11 unpack, the f32 minimum and maximum that carry a NaN, and the DMA (dma.hpp), an
// untimed side path whose time TOGSim counts. The encodings: custom-2 is lane number and compute,
// custom-1 is DMA. pack is custom-2 sf.vc.v.vv funct6 10 (vd's vl words from vs2's vl elements then
// vs1's, each rounded to bf16, two to a word); pack_interleaved sf.vc.v.vv funct6 11 (vd's word w
// from vs1's element w, low, and vs2's, high, as the v6e's vpack.i: with a vs1 of zeros, vs2's f32
// rounded to bf16 in place); unpack_lo / unpack_hi sf.vc.v.iv funct6 10 with the
// field at 19:15 8 / 9 (vd's vl f32 from the first or the last vl of vs2's 2 * vl bf16); unpack_b11
// the same with the field 10 (vd's vl f32 from vs2's first vl bytes, each an E4M3B11FNUZ, as the
// v6e's vunpack.c.0.f8e4m3b11 widens 8-bit floats: XLA reads an E4M3FN through it, then corrects
// the scale, -0 and NaN). minimum / maximum are
// sf.vc.v.vv funct6 8 / 9: vd's vl f32 the least / greatest of vs2's and vs1's, a NaN if either is,
// -0 below +0, as the v6e's vmin.f32 / vmax.f32 (XLA's minimum and maximum) where RISC-V's vfmin /
// vfmax drop a NaN.
#ifndef TPU_MISC_HPP
#define TPU_MISC_HPP

#include <algorithm>
#include <cmath>
#include <cstring>
#include <deque>
#include <string>
#include <utility>
#include <vector>

#include "../required.hpp"
#include "machine.hpp"

#include "dma.hpp"
#include "values.hpp"

namespace tpu {

class Misc : public cp::Unit {
  using Cycle = cp::Cycle;
  using Insn  = cp::Insn;

 public:
  static constexpr uint32_t FUNCTION = 0xFE00707F;
  static constexpr uint32_t FIELD    = 0xFE0FF07F;
  static constexpr cp::Encoding VLANE_IDX{0x0000305B, FUNCTION, "vlane_idx"};
  static constexpr cp::Encoding COMPUTE{0x0600305B, FUNCTION, "compute"};
  static constexpr cp::Encoding MVIN2{0x0200302B, FUNCTION, "mvin2"};
  static constexpr cp::Encoding MVIN{0x0400302B, FUNCTION, "mvin"};
  static constexpr cp::Encoding MVOUT{0x0600302B, FUNCTION, "mvout"};
  static constexpr cp::Encoding DMA_CONFIG_DESC{0x0E00302B, FUNCTION, "dma_config_desc"};
  static constexpr cp::Encoding DMA_INDEX_KEY{0x1000302B, FUNCTION, "dma_index_key"};
  static constexpr cp::Encoding MVIN3{0x1C00302B, FUNCTION, "mvin3"};
  static constexpr cp::Encoding PACK{0x2800005B, FUNCTION, "pack"};
  static constexpr cp::Encoding PACK_INTERLEAVED{0x2C00005B, FUNCTION, "pack_interleaved"};
  static constexpr cp::Encoding UNPACK_LO{0x2804305B, FIELD, "unpack_lo"};
  static constexpr cp::Encoding UNPACK_HI{0x2804B05B, FIELD, "unpack_hi"};
  static constexpr cp::Encoding UNPACK_B11{0x2805305B, FIELD, "unpack_b11"};
  static constexpr cp::Encoding MINIMUM{0x2000005B, FUNCTION, "minimum"};
  static constexpr cp::Encoding MAXIMUM{0x2400005B, FUNCTION, "maximum"};

  // `name` is the component as its statistics report it; the model that holds the component says
  // it.
  Misc(cp::Model &model, const char *name) : cp::Unit(model, name) {
    for (const cp::Encoding *e :
         {&VLANE_IDX, &COMPUTE, &MVIN2, &MVIN, &MVOUT, &DMA_CONFIG_DESC, &DMA_INDEX_KEY, &MVIN3,
          &PACK, &PACK_INTERLEAVED, &UNPACK_LO, &UNPACK_HI, &UNPACK_B11, &MINIMUM, &MAXIMUM}) {
      register_insn(*e);
    }
  }

  // width a cycle; a slot is free the cycle after its pop, so 2 x width slots sustain it, whatever
  // the latency. A fresh Dma each time.
  void configure(const cp::Params &config) override {
    const uint64_t width = examples::required(config, WIDTH_KEY, "the instructions issued a cycle");
    if (width == 0) {
      throw cp::ParamError(WIDTH_KEY, "0", "is not an issue width: at least 1");
    }
    latency_ = examples::required(config, LATENCY_KEY, "the cycles from an issue to its result");
    if (latency_ == 0) {
      throw cp::ParamError(LATENCY_KEY, "0", "is not a latency: at least 1");
    }
    issue_.set_width(width);
    instructions_.set_capacity(width);
    insns().configure(2 * width, width);
    dma_ = Dma{};
    dma_.configure(config);
  }

  void reset() override {
    dma_.reset();
    waiting_.clear();
  }

  // Up to the issue width of the instructions issued before this cycle: each writes its values and
  // is done. A transfer on a machine with no scratchpad is a fault (mvin2 and mvin3 are mvin's);
  // one that leaves the scratchpad (Spike only, where the values run) is Dma::INVALID_SPAD_ACCESS.
  void cycle() override {
    for (; !waiting_.empty() && waiting_.front().first <= now(); waiting_.pop_front()) {
      complete(waiting_.front().second);
    }
    while (insns().length() && issue_.utilize(1)) {
      const Insn in = insns().pop();
      instructions_.add(1);
      if (transfer(in) && !dma_.has_spad()) {
        fail(in, message("%s: the machine description has no %s",
                         is(in, MVOUT) ? MVOUT.name : MVIN.name, Dma::SPAD_LANE_KEY));
        continue;
      }
      std::string why;
      if (functional()) {
        const cp::ExecContext &ctx = this->ctx();
        why                        = execute(ctx, in);
      }
      if (!why.empty()) {
        fail(in, why, Dma::INVALID_SPAD_ACCESS);
      } else if (latency_ == 1 || functional()) {
        complete(in);
      } else {
        waiting_.emplace_back(now() + latency_ - 1, in);
      }
    }
  }

 private:
  static bool is(const cp_insn &insn, const cp::Encoding &e) {
    return (insn.bits & e.mask) == e.match;
  }

  static bool transfer(const cp_insn &insn) {
    return is(insn, MVIN) || is(insn, MVIN2) || is(insn, MVIN3) || is(insn, MVOUT);
  }

  // Its values, and why a transfer left the scratchpad ("" if it did not): compute writes nothing,
  // and dma_index_key's x[rs1], which once named the indirect transfers' index dumps, is read by
  // nothing now.
  std::string execute(const cp::ExecContext &ctx, const Insn &insn) {
    if (is(insn, VLANE_IDX)) {
      vlane_idx(ctx, insn);
    } else if (is(insn, PACK)) {
      pack(ctx, insn);
    } else if (is(insn, PACK_INTERLEAVED)) {
      pack_interleaved(ctx, insn);
    } else if (is(insn, UNPACK_LO)) {
      unpack(ctx, insn, 0);
    } else if (is(insn, UNPACK_HI)) {
      unpack(ctx, insn, insn.vl);
    } else if (is(insn, UNPACK_B11)) {
      unpack_b11(ctx, insn);
    } else if (is(insn, MINIMUM)) {
      min_max(ctx, insn, false);
    } else if (is(insn, MAXIMUM)) {
      min_max(ctx, insn, true);
    } else if (is(insn, DMA_CONFIG_DESC)) {
      dma_.dma_config_desc(ctx, insn);
    } else if (is(insn, MVOUT)) {
      return dma_.mvout(ctx, insn);
    } else if (transfer(insn)) {
      return dma_.mvin(ctx, insn);
    }
    return "";
  }

  // pack: f32 registers packed into bf16, two to a 32-bit word, as the v6e's VPU packs. vd's vl
  // words are vs2's vl elements then vs1's, element 2w in the low half of word w.
  static void pack(const cp::ExecContext &ctx, const Insn &insn) {
    std::vector<uint32_t> words(insn.vl);
    for (uint32_t lane = 0; lane < ctx.num_lanes(); lane++) {
      const float *hi = ctx.vreg<float>(lane, cp::rs2(insn));
      const float *lo = ctx.vreg<float>(lane, cp::rs1(insn));
      for (uint32_t w = 0; w < insn.vl; w++) {
        const uint32_t e = 2 * w;
        const float a    = e < insn.vl ? hi[e] : lo[e - insn.vl];
        const float b    = e + 1 < insn.vl ? hi[e + 1] : lo[e + 1 - insn.vl];
        words[w]         = float_to_bf16(a) | (float_to_bf16(b) << 16);
      }
      std::copy(words.begin(), words.end(), ctx.vreg_mut<uint32_t>(lane, cp::rd(insn)));
    }
  }

  // pack_interleaved: word w is vs1's element w rounded to bf16, low, and vs2's, high.
  static void pack_interleaved(const cp::ExecContext &ctx, const Insn &insn) {
    std::vector<uint32_t> words(insn.vl);
    for (uint32_t lane = 0; lane < ctx.num_lanes(); lane++) {
      const float *high = ctx.vreg<float>(lane, cp::rs2(insn));
      const float *low  = ctx.vreg<float>(lane, cp::rs1(insn));
      for (uint32_t w = 0; w < insn.vl; w++) {
        words[w] = float_to_bf16(low[w]) | (float_to_bf16(high[w]) << 16);
      }
      std::copy(words.begin(), words.end(), ctx.vreg_mut<uint32_t>(lane, cp::rd(insn)));
    }
  }

  // A bf16 widened to f32, exactly: its bits are the f32's upper half, a NaN's payload kept (unlike
  // values.hpp's bf16_to_float, whose NaN is the default one).
  static float bf16_bits_to_float(uint32_t h) {
    const uint32_t u = (h & 0xFFFFu) << 16;
    float          f;
    std::memcpy(&f, &u, sizeof f);
    return f;
  }

  // unpack_lo / unpack_hi: the pack the other way. vs2's vl words hold 2 * vl bf16, 2w low and 2w +
  // 1 high in word w; vd's vl f32 are elements first .. first + vl - 1: 0 for unpack_lo, vl for
  // unpack_hi.
  static void unpack(const cp::ExecContext &ctx, const Insn &insn, uint32_t first) {
    std::vector<uint32_t> words(insn.vl);
    for (uint32_t lane = 0; lane < ctx.num_lanes(); lane++) {
      const uint32_t *in = ctx.vreg<uint32_t>(lane, cp::rs2(insn));
      std::copy(in, in + insn.vl, words.begin());
      float *out = ctx.vreg_mut<float>(lane, cp::rd(insn));
      for (uint32_t i = 0; i < insn.vl; i++) {
        const uint32_t e = first + i;
        out[i]           = bf16_bits_to_float(words[e / 2] >> (16 * (e & 1)));
      }
    }
  }

  // An E4M3B11FNUZ widened to f32, exactly: sign, 4 exponent bits of bias 11, 3 mantissa bits; no
  // infinity, and 0x80 (the -0 of the other 8-bit floats) the only NaN, here the quiet 0x7FC00000.
  // 0x7F is 30.
  static float f32_of_b11(uint8_t b) {
    if (b == 0x80u) {
      const uint32_t nan = 0x7FC00000u;
      float          f;
      std::memcpy(&f, &nan, sizeof f);
      return f;
    }
    const int   e = (b >> 3) & 0xF, m = b & 0x7;
    const float magnitude =
        e ? std::ldexp(static_cast<float>(8 + m), e - 14) : std::ldexp(static_cast<float>(m), -13);
    return (b & 0x80u) ? -magnitude : magnitude;
  }
  // unpack_b11: vd's vl f32 are vs2's first vl bytes, byte i element i, each read as an
  // E4M3B11FNUZ. vs2 is read whole before vd is written, so the two may overlap.
  static void unpack_b11(const cp::ExecContext &ctx, const Insn &insn) {
    std::vector<uint8_t> bytes(insn.vl);
    for (uint32_t lane = 0; lane < ctx.num_lanes(); lane++) {
      const uint8_t *in = ctx.vreg<uint8_t>(lane, cp::rs2(insn));
      std::copy(in, in + insn.vl, bytes.begin());
      float *out = ctx.vreg_mut<float>(lane, cp::rd(insn));
      for (uint32_t i = 0; i < insn.vl; i++) {
        out[i] = f32_of_b11(bytes[i]);
      }
    }
  }

  // minimum / maximum: element i of vd is the least (greatest with `greatest`) of vs2's and vs1's
  // element i, the quiet NaN 0x7FC00000 if either is a NaN, and -0 the lesser of the two zeros.
  static void min_max(const cp::ExecContext &ctx, const Insn &insn, bool greatest) {
    for (uint32_t lane = 0; lane < ctx.num_lanes(); lane++) {
      const uint32_t *a = ctx.vreg<uint32_t>(lane, cp::rs2(insn));
      const uint32_t *b = ctx.vreg<uint32_t>(lane, cp::rs1(insn));
      uint32_t       *d = ctx.vreg_mut<uint32_t>(lane, cp::rd(insn));
      for (uint32_t i = 0; i < insn.vl; i++) {
        d[i] = min_max_of(a[i], b[i], greatest);
      }
    }
  }

  static bool is_nan(uint32_t u) {
    return (u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu);
  }

  static uint32_t min_max_of(uint32_t a, uint32_t b, bool greatest) {
    if (is_nan(a) || is_nan(b)) {
      return 0x7FC00000u;
    }
    if ((a | b) == 0x80000000u) {
      return greatest ? (a & b) : (a | b);
    }
    float x, y;
    std::memcpy(&x, &a, sizeof x);
    std::memcpy(&y, &b, sizeof y);
    return (greatest ? x < y : y < x) ? b : a;
  }

  // vlane_idx: every element of vd is the number of its lane, as 64 bits whatever the element
  // width.
  static void vlane_idx(const cp::ExecContext &ctx, const Insn &insn) {
    for (uint32_t lane = 0; lane < ctx.num_lanes(); lane++) {
      int64_t *d = ctx.vreg_mut<int64_t>(lane, cp::rd(insn));
      for (uint32_t i = 0; i < insn.vl; i++) {
        d[i] = lane;
      }
    }
  }

  static constexpr const char *WIDTH_KEY   = "tpu_misc_issue_width";
  static constexpr const char *LATENCY_KEY = "tpu_misc_latency_cycles";

  cp::Port   issue_{*this, "issue", 2};
  cp::Counter instructions_{*this, "instructions", 2};
  Dma         dma_;
  Cycle       latency_ = 1;
  std::deque<std::pair<Cycle, Insn>> waiting_;  // issued, and the cycle each is done
};

}  // namespace tpu

#endif
