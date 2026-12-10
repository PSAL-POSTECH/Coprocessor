// The DMA, tpu::Misc's untimed side path (TOGSim counts its time): a tensor of up to four
// dimensions between memory and the scratchpad, one slice of the split axis per lane, as the Spike
// these units came from did it (9f555b4). dma_config_desc names the descriptor; mvin and mvout
// read it, and return why one left the scratchpad ("" if not). INVALID_SPAD_ACCESS is the exit code
// of the fault of a transfer that leaves a lane's scratchpad; SKIP, an address another transfer
// owns.
#ifndef TPU_DMA_HPP
#define TPU_DMA_HPP

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <new>
#include <string>
#include <vector>

#include "cp.hpp"

#include "values.hpp"

namespace tpu {

class Dma {
  using Insn = cp_insn;

 public:
  void configure(const cp::Params &config) {
    if (config.get(SPAD_LANE_KEY)) {
      spad_lane_bytes_ = config.uint(SPAD_LANE_KEY, 0) * 1024;
    }
    spad_base_ = config.hex(SPAD_BASE_KEY, 0xD0000000);
  }

  // Back to no descriptor and no transfer under way, as configure left it.
  void reset() {
    dma_descriptor_ = 0;
    progress_->live = false;
    progress_->transfer = Transfer();
  }

  static constexpr const char *SPAD_LANE_KEY = "vpu_spad_size_kb_per_lane";

  bool scratchpad() const { return spad_lane_bytes_ != 0; }

  static constexpr int      INVALID_SPAD_ACCESS = 200;
  static constexpr uint64_t SKIP                = ~uint64_t{0};

  // That fault's why: `name` is MVIN or MVOUT, `address` the lane's scratchpad address it reached.
  static std::string overflow(const char *name, uint64_t address) {
    char text[96];
    std::snprintf(text,
                  sizeof text,
                  "%s ERROR: Scratchpad address overflow: 0x%llx",
                  name,
                  static_cast<unsigned long long>(address));
    return text;
  }

  void dma_config_desc(const cp::ExecContext &ctx, const Insn &insn) {
    dma_descriptor_ = ctx.read_xreg(cp::rs1(insn));
  }

  struct Transfer {
    uint64_t memory;
    uint64_t scratchpad;
    uint64_t dim_size[4];
    uint64_t dim_low[4];
    uint64_t dim_high[4];
    uint64_t mm_stride[4];
    uint64_t spad_stride[4];
    uint64_t element_size;
    uint64_t vlane_stride;
    int      split_axis;
    bool     indirect;
    bool     masked;
    bool     accumulate;
    bool     accumulate_float;
    unsigned skip_axes;
    uint64_t indirect_address;
    uint64_t indirect_stride;
    uint64_t indirect_element_size;
    uint64_t indirect_lanes;
    uint64_t fill;
    uint64_t memory_base;
    uint64_t memory_bytes;
    int      indirect_dim;

    uint64_t lanes;
    uint64_t outer_loops;
    uint64_t used_lanes;
    uint64_t block_dim[4];
    uint64_t block_stride[4];
    uint64_t buffer_stride[4];
    uint64_t lane_stride;
    uint64_t outer_stride;
    uint64_t spad_outer_stride;

    std::vector<uint64_t> address;
  };

  // How far a transfer got before a Spike trap (a page its memory side first touches) stopped it.
  // The model's copies share it, so the rollback keeps it, and the retry goes on from the element
  // it stopped at with the same addresses: each element moves once, an accumulating mvout adds
  // once.
  struct Progress {
    bool     live     = false;
    uint64_t key[4]   = {};
    uint64_t done     = 0;
    Transfer transfer;
  };

  // The transfer of `insn` and the element it starts at: the one a trap stopped, if this is its
  // retry.
  const Transfer &begin(const cp::ExecContext &ctx, const Insn &insn, const char *name, bool skips,
                        uint64_t &start) {
    Progress &p = *progress_;
    const uint64_t key[4] = {insn.bits, ctx.read_xreg(cp::rs1(insn)),
                             ctx.read_xreg(cp::rs2(insn)), dma_descriptor_};
    if (p.live && std::equal(key, key + 4, p.key)) {
      start = p.done;
      return p.transfer;
    }

    p.live = false;
    p.transfer = dma_transfer(ctx, insn, name, skips);
    std::copy(key, key + 4, p.key);
    p.done = start = 0;
    p.live = true;
    return p.transfer;
  }

  // The transfer ended (all of it, or a fault that is not a trap): the next execute starts afresh.
  void finish() {
    progress_->live = false;
    progress_->transfer = Transfer();
  }

  Transfer dma_transfer(const cp::ExecContext &ctx, const Insn &insn, const char *name,
                        bool skips) const {
    Transfer t;
    t.memory = ctx.read_xreg(cp::rs1(insn));
    t.scratchpad = ctx.read_xreg(cp::rs2(insn));
    const uint64_t d = dma_descriptor_;
    for (int i = 0; i < 4; i++) {
      t.dim_size[i] =
          static_cast<uint64_t>(static_cast<int64_t>(load<int32_t>(ctx, d + 0 + 4 * i)));
      t.dim_low[i] =
          static_cast<uint64_t>(static_cast<int64_t>(load<int32_t>(ctx, d + 16 + 4 * i)));
      t.dim_high[i] =
          static_cast<uint64_t>(static_cast<int64_t>(load<int32_t>(ctx, d + 32 + 4 * i)));
      t.mm_stride[i] = load<uint64_t>(ctx, d + 48 + 8 * i);
      t.spad_stride[i] = load<uint64_t>(ctx, d + 80 + 8 * i);
    }
    t.element_size = load<uint16_t>(ctx, d + 112);
    t.vlane_stride = load<uint16_t>(ctx, d + 114);
    t.split_axis = load<uint8_t>(ctx, d + 116);
    const uint16_t flags = load<uint16_t>(ctx, d + 118);
    t.indirect = flags & 0x1;
    t.masked = flags & 0x2;
    t.accumulate = flags & 0x4;
    t.accumulate_float = flags & 0x8;
    t.skip_axes = skips ? (flags >> 4) & 0xF : 0;
    t.indirect_address = load<uint64_t>(ctx, d + 120);
    t.indirect_stride = load<uint16_t>(ctx, d + 128);
    t.indirect_element_size = load<uint16_t>(ctx, d + 130);
    t.indirect_dim = load<uint8_t>(ctx, d + 132);
    t.indirect_lanes = load<uint16_t>(ctx, d + 134);
    t.fill = load<uint64_t>(ctx, d + 136);
    t.memory_base = load<uint64_t>(ctx, d + 144);
    t.memory_bytes = load<uint64_t>(ctx, d + 152);

    if (t.split_axis > 3) {
      fail("%s: the descriptor splits axis %d of 4", name, t.split_axis);
    }
    if (t.element_size == 0 || t.vlane_stride == 0) {
      fail("%s: the descriptor has an element size or a lane stride of 0", name);
    }
    for (int i = 0; i < 4; i++) {
      if (t.dim_size[i] == 0) {
        fail("%s: the descriptor has a dimension of 0", name);
      }
    }

    t.lanes = ctx.num_lanes();
    const uint64_t *dim = t.dim_size;
    t.outer_loops = (dim[t.split_axis] + t.vlane_stride * t.lanes - 1) / (t.vlane_stride * t.lanes);
    t.used_lanes =
        t.outer_loops > 1 ? t.lanes : (dim[t.split_axis] + t.vlane_stride - 1) / t.vlane_stride;
    for (int i = 0; i < 4; i++) {
      t.block_dim[i] = dim[i];
      t.block_stride[i] = t.spad_stride[i];
    }
    t.block_dim[t.split_axis] = t.vlane_stride;
    for (int i = 0; i < 4; i++) {
      if (t.block_stride[i] > t.spad_stride[t.split_axis]) {
        t.block_stride[i] =
            t.block_stride[i] / dim[t.split_axis] * t.vlane_stride * t.outer_loops;
      }
    }

    const uint64_t elements = dim[0] * dim[1] * dim[2] * dim[3];
    const uint64_t round =
        t.used_lanes * t.block_dim[0] * t.block_dim[1] * t.block_dim[2] * t.block_dim[3];
    const uint64_t buffer_size = (elements + round - 1) / round * round;
    t.buffer_stride[0] = dim[1] * dim[2] * dim[3];
    t.buffer_stride[1] = dim[2] * dim[3];
    t.buffer_stride[2] = dim[3];
    t.buffer_stride[3] = 1;
    t.lane_stride = t.buffer_stride[t.split_axis] * t.vlane_stride;
    t.outer_stride = t.lane_stride * t.used_lanes;
    t.spad_outer_stride = t.block_stride[t.split_axis] * t.vlane_stride;

    try {
      t.address.assign(buffer_size, 0);
    } catch (const std::bad_alloc &) {
      fail("%s: no memory for a transfer of %llu elements", name,
           static_cast<unsigned long long>(buffer_size));
    }
    for (uint64_t n = 0; n < dim[0]; n++) {
      for (uint64_t c = 0; c < dim[1]; c++) {
        for (uint64_t h = 0; h < dim[2]; h++) {
          for (uint64_t w = 0; w < dim[3]; w++) {
            const uint64_t offset = (n * t.mm_stride[0] + c * t.mm_stride[1] + h * t.mm_stride[2] +
                                     w * t.mm_stride[3]) *
                                    t.element_size;
            const uint64_t coordinate[4] = {n, c, h, w};
            bool in_box = true;
            uint64_t outside = 0;
            for (int i = 0; i < 4; i++) {
              const bool inside = coordinate[i] >= t.dim_low[i] && coordinate[i] < t.dim_high[i];
              in_box = in_box && inside;
              if ((t.skip_axes >> i & 1) && !inside) {
                outside = SKIP;
              }
            }
            t.address[n * t.buffer_stride[0] + c * t.buffer_stride[1] + h * t.buffer_stride[2] +
                      w] = !t.masked || in_box ? t.memory + offset : outside;
          }
        }
      }
    }
    return t;
  }

  // The address the index of an indirect transfer adds to.
  uint64_t dma_indirect(const cp::ExecContext &ctx, const Transfer &t, const char *name,
                        uint64_t outer, uint64_t lane, const uint64_t at[4],
                        uint64_t spad_index) const {
    uint64_t address;
    if (t.indirect_dim) {
      const int axis = t.indirect_dim - 1;
      uint64_t coordinate = axis == 0 ? at[0] : axis == 1 ? at[1] : axis == 2 ? at[2] : at[3];
      if (axis == t.split_axis) {
        coordinate += (outer * t.used_lanes + lane) * t.vlane_stride;
      }
      const uint64_t lanes = t.indirect_lanes ? t.indirect_lanes : 1;
      address = t.indirect_address + coordinate / lanes * t.indirect_element_size +
                coordinate % lanes * spad_lane_bytes_;
    } else {
      address = t.indirect_address + spad_index * t.indirect_element_size + lane * spad_lane_bytes_;
    }

    uint64_t index = 0;
    switch (t.indirect_element_size) {
      case 1:
        index = static_cast<uint64_t>(static_cast<int64_t>(load<int8_t>(ctx, address)));
        break;
      case 2:
        index = static_cast<uint64_t>(static_cast<int64_t>(load<int16_t>(ctx, address)));
        break;
      case 4:
        index = static_cast<uint64_t>(static_cast<int64_t>(load<int32_t>(ctx, address)));
        break;
      case 8:
        index = load<uint64_t>(ctx, address);
        break;
      default:
        fail("%s: an index of %llu bytes is not supported", name,
             static_cast<unsigned long long>(t.indirect_element_size));
    }
    return index * t.indirect_stride * t.element_size;
  }

  template <class T>
  static void mvin_element(const cp::ExecContext &ctx, uint64_t from, uint64_t to, bool used,
                           uint64_t fill) {
    store<T>(ctx, to, used ? load<T>(ctx, from) : static_cast<T>(fill));
  }

  std::string mvin(const cp::ExecContext &ctx, const Insn &insn) {
    uint64_t start;
    const Transfer &t = begin(ctx, insn, "mvin", true, start);
    const uint64_t block = t.block_dim[0] * t.block_dim[1] * t.block_dim[2] * t.block_dim[3];
    const uint64_t total = t.outer_loops * t.lanes * block;
    for (uint64_t i = start; i < total; i++) {
      progress_->done = i;
      uint64_t rest = i;
      const uint64_t w = rest % t.block_dim[3];
      rest /= t.block_dim[3];
      const uint64_t h = rest % t.block_dim[2];
      rest /= t.block_dim[2];
      const uint64_t c = rest % t.block_dim[1];
      rest /= t.block_dim[1];
      const uint64_t n = rest % t.block_dim[0];
      rest /= t.block_dim[0];
      const uint64_t lane  = rest % t.lanes;
      const uint64_t outer = rest / t.lanes;
      const uint64_t at[4] = {n, c, h, w};
      const uint64_t position = t.outer_stride * outer + t.lane_stride * lane +
                                t.buffer_stride[0] * n + t.buffer_stride[1] * c +
                                t.buffer_stride[2] * h + t.buffer_stride[3] * w;
      const uint64_t spad_index = t.spad_outer_stride * outer + t.block_stride[0] * n +
                                  t.block_stride[1] * c + t.block_stride[2] * h +
                                  t.block_stride[3] * w;

      bool used = lane < t.used_lanes;
      const uint64_t to = t.scratchpad + spad_index * t.element_size + lane * spad_lane_bytes_;
      uint64_t from = used ? dma_address(t, "mvin", position) : 0;
      if (from == SKIP) {
        continue;
      }
      used = used && from != 0;
      if (t.scratchpad + spad_index * t.element_size >= spad_base_ + spad_lane_bytes_) {
        finish();
        return overflow("MVIN", to);
      }
      if (t.indirect && used) {
        from += dma_indirect(ctx, t, "mvin", outer, lane, at, spad_index);
      }
      if (t.memory_bytes &&
          (from < t.memory_base || from + t.element_size > t.memory_base + t.memory_bytes)) {
        used = false;
      }

      switch (t.element_size) {
        case 1: mvin_element<uint8_t>(ctx, from, to, used, t.fill); break;
        case 2: mvin_element<uint16_t>(ctx, from, to, used, t.fill); break;
        case 4: mvin_element<uint32_t>(ctx, from, to, used, t.fill); break;
        case 8: mvin_element<uint64_t>(ctx, from, to, used, t.fill); break;
        default: break;
      }
    }
    finish();
    return "";
  }

  std::string mvout(const cp::ExecContext &ctx, const Insn &insn) {
    uint64_t start;
    const Transfer &t = begin(ctx, insn, "mvout", false, start);
    const uint64_t block = t.block_dim[0] * t.block_dim[1] * t.block_dim[2] * t.block_dim[3];
    const uint64_t total = t.outer_loops * t.used_lanes * block;
    for (uint64_t i = start; i < total; i++) {
      progress_->done = i;
      uint64_t rest = i;
      const uint64_t w = rest % t.block_dim[3];
      rest /= t.block_dim[3];
      const uint64_t h = rest % t.block_dim[2];
      rest /= t.block_dim[2];
      const uint64_t c = rest % t.block_dim[1];
      rest /= t.block_dim[1];
      const uint64_t n = rest % t.block_dim[0];
      rest /= t.block_dim[0];
      const uint64_t lane  = rest % t.used_lanes;
      const uint64_t outer = rest / t.used_lanes;
      const uint64_t at[4] = {n, c, h, w};
      const uint64_t position = t.outer_stride * outer + t.lane_stride * lane +
                                t.buffer_stride[0] * n + t.buffer_stride[1] * c +
                                t.buffer_stride[2] * h + t.buffer_stride[3] * w;
      const uint64_t spad_index = t.spad_outer_stride * outer + t.block_stride[0] * n +
                                  t.block_stride[1] * c + t.block_stride[2] * h +
                                  t.block_stride[3] * w;

      const uint64_t from = t.scratchpad + spad_index * t.element_size + lane * spad_lane_bytes_;
      uint64_t to = dma_address(t, "mvout", position);
      if (to == 0) {
        continue;
      }
      if (t.scratchpad + spad_index * t.element_size >= spad_base_ + spad_lane_bytes_) {
        finish();
        return overflow("MVOUT", from);
      }
      if (t.indirect) {
        to += dma_indirect(ctx, t, "mvout", outer, lane, at, spad_index);
      }
      if (t.memory_bytes &&
          (to < t.memory_base || to + t.element_size > t.memory_base + t.memory_bytes)) {
        continue;
      }

      if (t.element_size == 1) {
        uint8_t value = load<uint8_t>(ctx, from);
        if (t.accumulate) {
          value = static_cast<uint8_t>(load<uint8_t>(ctx, to) + value);
        }
        store<uint8_t>(ctx, to, value);
      } else if (t.element_size == 2) {
        uint16_t value = load<uint16_t>(ctx, from);
        if (t.accumulate) {
          const uint16_t current = load<uint16_t>(ctx, to);
          value = t.accumulate_float ? half_add(current, value)
                                     : static_cast<uint16_t>(current + value);
        }
        store<uint16_t>(ctx, to, value);
      } else if (t.element_size == 4) {
        if (t.accumulate && t.accumulate_float) {
          store<float>(ctx, to, accumulated<float>(ctx, to, from));
        } else {
          store<uint32_t>(ctx, to,
                          (t.accumulate ? load<uint32_t>(ctx, to) : 0) + load<uint32_t>(ctx, from));
        }
      } else if (t.element_size == 8) {
        if (t.accumulate && t.accumulate_float) {
          store<double>(ctx, to, accumulated<double>(ctx, to, from));
        } else {
          store<uint64_t>(ctx, to,
                          (t.accumulate ? load<uint64_t>(ctx, to) : 0) + load<uint64_t>(ctx, from));
        }
      }
    }
    finish();
    return "";
  }

  // What memory holds at `to` plus what the scratchpad holds at `from`, read in that order; a NaN
  // is from's first.
  template <class F>
  static F accumulated(const cp::ExecContext &ctx, uint64_t to, uint64_t from) {
    const F current = load<F>(ctx, to);
    const F added   = load<F>(ctx, from);
    return sse_nan(added, current, current + added);
  }

  static uint64_t dma_address(const Transfer &t, const char *name, uint64_t position) {
    if (position >= t.address.size()) {
      fail("%s: the descriptor reaches position %llu of a tensor of %zu", name,
           static_cast<unsigned long long>(position), t.address.size());
    }
    return t.address[position];
  }

 private:
  static constexpr const char *SPAD_BASE_KEY = "vpu_spad_base_vaddr";

  uint64_t spad_lane_bytes_ = 0;
  uint64_t spad_base_       = 0xD0000000;

  uint64_t                  dma_descriptor_ = 0;
  std::shared_ptr<Progress> progress_       = std::make_shared<Progress>();
};

}  // namespace tpu

#endif
