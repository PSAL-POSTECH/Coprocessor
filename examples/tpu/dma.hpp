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
#include <cstring>
#include <memory>
#include <string>
#include <utility>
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
    descriptor_ = 0;
    progress_->live = false;
    progress_->transfer = Transfer();
  }

  static constexpr const char *SPAD_LANE_KEY = "vpu_spad_size_kb_per_lane";

  bool has_spad() const { return spad_lane_bytes_ != 0; }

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
    descriptor_ = ctx.read_xreg(cp::rs1(insn));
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

    uint64_t elements;
    uint64_t buffer_size;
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
                             ctx.read_xreg(cp::rs2(insn)), descriptor_};
    if (p.live && std::equal(key, key + 4, p.key)) {
      start = p.done;
      return p.transfer;
    }

    p.live = false;
    p.transfer = read_descriptor(ctx, insn, name, skips);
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

  template <class T>
  static T field(const uint8_t *bytes, uint64_t at) {
    T value;
    std::memcpy(&value, bytes + at, sizeof value);
    return value;
  }

  // The transfer a descriptor names, the descriptor's 160 bytes read from memory in one piece.
  Transfer read_descriptor(const cp::ExecContext &ctx, const Insn &insn, const char *name,
                        bool skips) const {
    Transfer t;
    t.memory = ctx.read_xreg(cp::rs1(insn));
    t.scratchpad = ctx.read_xreg(cp::rs2(insn));
    uint8_t bytes[160];
    ctx.read_mem(descriptor_, bytes, sizeof bytes);
    for (int i = 0; i < 4; i++) {
      t.dim_size[i] =
          static_cast<uint64_t>(static_cast<int64_t>(field<int32_t>(bytes, 0 + 4 * i)));
      t.dim_low[i] =
          static_cast<uint64_t>(static_cast<int64_t>(field<int32_t>(bytes, 16 + 4 * i)));
      t.dim_high[i] =
          static_cast<uint64_t>(static_cast<int64_t>(field<int32_t>(bytes, 32 + 4 * i)));
      t.mm_stride[i] = field<uint64_t>(bytes, 48 + 8 * i);
      t.spad_stride[i] = field<uint64_t>(bytes, 80 + 8 * i);
    }
    t.element_size = field<uint16_t>(bytes, 112);
    t.vlane_stride = field<uint16_t>(bytes, 114);
    t.split_axis = field<uint8_t>(bytes, 116);
    const uint16_t flags = field<uint16_t>(bytes, 118);
    t.indirect = flags & 0x1;
    t.masked = flags & 0x2;
    t.accumulate = flags & 0x4;
    t.accumulate_float = flags & 0x8;
    t.skip_axes = skips ? (flags >> 4) & 0xF : 0;
    t.indirect_address = field<uint64_t>(bytes, 120);
    t.indirect_stride = field<uint16_t>(bytes, 128);
    t.indirect_element_size = field<uint16_t>(bytes, 130);
    t.indirect_dim = field<uint8_t>(bytes, 132);
    t.indirect_lanes = field<uint16_t>(bytes, 134);
    t.fill = field<uint64_t>(bytes, 136);
    t.memory_base = field<uint64_t>(bytes, 144);
    t.memory_bytes = field<uint64_t>(bytes, 152);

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

    t.elements = elements;
    t.buffer_size = buffer_size;
    return t;
  }

  // The address the index of an indirect transfer adds to.
  uint64_t indexed_offset(const cp::ExecContext &ctx, const Transfer &t, const char *name,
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

  // Whether a transfer moves a run of elements along its last axis as one block: contiguous in
  // memory and in the scratchpad, with nothing to look at per element.
  static bool contiguous(const Transfer &t) {
    return !t.indirect && !t.masked && !t.memory_bytes && t.mm_stride[3] == 1 &&
           t.block_stride[3] == 1 &&
           (t.element_size == 1 || t.element_size == 2 || t.element_size == 4 ||
            t.element_size == 8);
  }

  static constexpr uint64_t CHUNK = 4096;

  static void copy_bytes(const cp::ExecContext &ctx, uint64_t from, uint64_t to, uint64_t bytes) {
    uint8_t buffer[CHUNK];
    for (uint64_t done = 0, n; done < bytes; done += n) {
      n = std::min(CHUNK, bytes - done);
      ctx.read_mem(from + done, buffer, n);
      ctx.write_mem(to + done, buffer, n);
    }
  }

  static void fill_elements(const cp::ExecContext &ctx, const Transfer &t, uint64_t to,
                       uint64_t count) {
    uint8_t buffer[CHUNK];
    for (uint64_t at = 0; at < CHUNK; at += t.element_size) {
      std::memcpy(buffer + at, &t.fill, t.element_size);
    }
    for (uint64_t done = 0, n; done < count * t.element_size; done += n) {
      n = std::min(CHUNK, count * t.element_size - done);
      ctx.write_mem(to + done, buffer, n);
    }
  }

  // An mvin of `count` elements from `position` on, along the last axis: false if it must go
  // element by element (it leaves the row, reaches past the tensor or the scratchpad, or starts at
  // address 0).
  bool mvin_contiguous(const cp::ExecContext &ctx, const Transfer &t, uint64_t lane, uint64_t position,
                uint64_t spad_index, uint64_t count) const {
    if (t.scratchpad + (spad_index + count - 1) * t.element_size >= spad_base_ + spad_lane_bytes_) {
      return false;
    }
    uint64_t from = 0;
    if (lane < t.used_lanes) {
      if (position >= t.buffer_size || position + count > t.buffer_size) {
        return false;
      }
      if (position < t.elements) {
        if (position % t.dim_size[3] + count > t.dim_size[3]) {
          return false;
        }
        from = dma_address(t, "mvin", position);
      }
    }
    const uint64_t to = t.scratchpad + spad_index * t.element_size + lane * spad_lane_bytes_;
    if (lane < t.used_lanes && position < t.elements && from == 0) {
      return false;
    }
    if (from) {
      copy_bytes(ctx, from, to, count * t.element_size);
    } else {
      fill_elements(ctx, t, to, count);
    }
    return true;
  }

  // The same for an mvout: false if element by element, else the run is moved, or skipped when it
  // is past the tensor.
  bool mvout_contiguous(const cp::ExecContext &ctx, const Transfer &t, uint64_t lane, uint64_t position,
                 uint64_t spad_index, uint64_t count) const {
    if (position >= t.buffer_size || position + count > t.buffer_size) {
      return false;
    }
    if (position >= t.elements) {
      return true;
    }
    if (position % t.dim_size[3] + count > t.dim_size[3]) {
      return false;
    }
    const uint64_t to = dma_address(t, "mvout", position);
    const uint64_t from = t.scratchpad + spad_index * t.element_size + lane * spad_lane_bytes_;
    if (to == 0 ||
        t.scratchpad + (spad_index + count - 1) * t.element_size >= spad_base_ + spad_lane_bytes_) {
      return false;
    }
    copy_bytes(ctx, from, to, count * t.element_size);
    return true;
  }

  // Whether a transfer is tiles, one per outer loop: a tile's lanes adjacent in memory (a lane's
  // row is its elements along the last axis, each lane a scratchpad of its own), nothing to look
  // at per element, and no two elements to one address.
  static bool transposable(const Transfer &t, bool out) {
    const uint64_t n = t.block_dim[3];
    return !t.indirect && !t.masked && !t.memory_bytes && t.skip_axes == 0 &&
           !(out && t.accumulate) && t.block_dim[0] == 1 && t.block_dim[1] == 1 &&
           t.block_dim[2] == 1 && t.block_stride[3] == 1 && t.vlane_stride == 1 &&
           t.mm_stride[t.split_axis] == 1 &&
           (n == 1 || t.mm_stride[3] >= t.used_lanes) &&
           (t.element_size == 1 || t.element_size == 2 || t.element_size == 4 ||
            t.element_size == 8);
  }

  // The transfer's words as [w][lane] and [lane][w], each lane's row moved to or from `rows`.
  template <class T>
  static void transpose(uint8_t *to, const uint8_t *from, uint64_t n, uint64_t lanes,
                        bool to_lanes) {
    for (uint64_t lane = 0; lane < lanes; lane++) {
      for (uint64_t w = 0; w < n; w++) {
        T value;
        const uint64_t at = w * lanes + lane;
        const uint64_t row = lane * n + w;
        std::memcpy(&value, from + (to_lanes ? at : row) * sizeof(T), sizeof(T));
        std::memcpy(to + (to_lanes ? row : at) * sizeof(T), &value, sizeof(T));
      }
    }
  }

  static void transpose(const Transfer &t, uint8_t *to, const uint8_t *from, bool to_lanes) {
    const uint64_t n = t.block_dim[3];
    switch (t.element_size) {
      case 1: transpose<uint8_t>(to, from, n, t.used_lanes, to_lanes); break;
      case 2: transpose<uint16_t>(to, from, n, t.used_lanes, to_lanes); break;
      case 4: transpose<uint32_t>(to, from, n, t.used_lanes, to_lanes); break;
      default: transpose<uint64_t>(to, from, n, t.used_lanes, to_lanes); break;
    }
  }

  static std::vector<uint8_t> &scratch(int which) {
    static thread_local std::vector<uint8_t> buffers[2];
    return buffers[which];
  }

  // An mvin of the tile of outer loop `outer`: memory read as [w][lane], each lane's row written to
  // its scratchpad, the lanes past the tensor filled. False if it must go element by element
  // (past the tensor or the scratchpad, or from address 0).
  bool mvin_transpose(const cp::ExecContext &ctx, const Transfer &t, uint64_t outer) const {
    const uint64_t n = t.block_dim[3];
    const uint64_t es = t.element_size;
    const uint64_t used = t.used_lanes;
    const uint64_t first = t.outer_stride * outer;
    const uint64_t spad = t.scratchpad + t.spad_outer_stride * outer * es;
    if (first + (used - 1) * t.lane_stride + (n - 1) * t.buffer_stride[3] >= t.elements ||
        spad + (n - 1) * es >= spad_base_ + spad_lane_bytes_) {
      return false;
    }
    const uint64_t base = dma_address(t, "mvin", first);
    if (base == 0) {
      return false;
    }
    std::vector<uint8_t> &columns = scratch(0);
    std::vector<uint8_t> &rows = scratch(1);
    columns.resize(n * used * es);
    rows.resize(n * used * es);
    if (n == 1 || t.mm_stride[3] == used) {
      ctx.read_mem(base, columns.data(), n * used * es);
    } else {
      for (uint64_t w = 0; w < n; w++) {
        ctx.read_mem(base + w * t.mm_stride[3] * es, &columns[w * used * es], used * es);
      }
    }
    transpose(t, rows.data(), columns.data(), true);
    for (uint64_t lane = 0; lane < used; lane++) {
      ctx.write_mem(spad + lane * spad_lane_bytes_, &rows[lane * n * es], n * es);
    }
    for (uint64_t lane = used; lane < t.lanes; lane++) {
      fill_elements(ctx, t, spad + lane * spad_lane_bytes_, n);
    }
    return true;
  }

  // The same for an mvout: each used lane's row read from its scratchpad, memory written as
  // [w][lane].
  bool mvout_transpose(const cp::ExecContext &ctx, const Transfer &t, uint64_t outer) const {
    const uint64_t n = t.block_dim[3];
    const uint64_t es = t.element_size;
    const uint64_t used = t.used_lanes;
    const uint64_t first = t.outer_stride * outer;
    const uint64_t spad = t.scratchpad + t.spad_outer_stride * outer * es;
    if (first + (used - 1) * t.lane_stride + (n - 1) * t.buffer_stride[3] >= t.elements ||
        spad + (n - 1) * es >= spad_base_ + spad_lane_bytes_) {
      return false;
    }
    const uint64_t base = dma_address(t, "mvout", first);
    if (base == 0) {
      return false;
    }
    std::vector<uint8_t> &columns = scratch(0);
    std::vector<uint8_t> &rows = scratch(1);
    columns.resize(n * used * es);
    rows.resize(n * used * es);
    for (uint64_t lane = 0; lane < used; lane++) {
      ctx.read_mem(spad + lane * spad_lane_bytes_, &rows[lane * n * es], n * es);
    }
    transpose(t, columns.data(), rows.data(), false);
    if (n == 1 || t.mm_stride[3] == used) {
      ctx.write_mem(base, columns.data(), n * used * es);
    } else {
      for (uint64_t w = 0; w < n; w++) {
        ctx.write_mem(base + w * t.mm_stride[3] * es, &columns[w * used * es], used * es);
      }
    }
    return true;
  }

  // The loop variables (w, h, c, n, lane, outer, the fastest first) an element index stands at.
  static void resume_point(const Transfer &t, uint64_t lanes, uint64_t element, uint64_t at[6]) {
    const uint64_t bound[5] = {t.block_dim[3], t.block_dim[2], t.block_dim[1], t.block_dim[0],
                               lanes};
    for (int k = 0; k < 5; k++) {
      at[k] = element % bound[k];
      element /= bound[k];
    }
    at[5] = element;
  }

  // The tensor coordinates of `position`: its digits in the axes' sizes.
  static void locate(const Transfer &t, uint64_t position, uint64_t axis[4]) {
    axis[0] = position / t.buffer_stride[0];
    axis[1] = position / t.buffer_stride[1] % t.dim_size[1];
    axis[2] = position / t.buffer_stride[2] % t.dim_size[2];
    axis[3] = position % t.dim_size[3];
  }

  // Whether a lane's block, from the coordinates `axis` of its first element, stays inside the
  // axes, so that its elements' coordinates are `axis` plus their loop variables.
  static bool inside(const Transfer &t, const uint64_t axis[4]) {
    return axis[1] + t.block_dim[1] <= t.dim_size[1] && axis[2] + t.block_dim[2] <= t.dim_size[2] &&
           axis[3] + t.block_dim[3] <= t.dim_size[3];
  }

  template <class T>
  static void mvin_element(const cp::ExecContext &ctx, uint64_t from, uint64_t to, bool used,
                           uint64_t fill) {
    store<T>(ctx, to, used ? load<T>(ctx, from) : static_cast<T>(fill));
  }

  // The loops of an mvin, outer to w: the tile of an outer loop and the row of an h are tried as
  // one block before their elements; `progress_->done` is the element a trap stops at.
  std::string mvin(const cp::ExecContext &ctx, const Insn &insn) {
    uint64_t start;
    const Transfer &t = begin(ctx, insn, "mvin", true, start);
    const uint64_t *block = t.block_dim;
    const bool by_runs = contiguous(t);
    const bool by_tiles = transposable(t, false);
    uint64_t resume[6];
    resume_point(t, t.lanes, start, resume);
    uint64_t element = start;
    for (uint64_t outer = std::exchange(resume[5], 0); outer < t.outer_loops; outer++) {
      progress_->done = element;
      if (by_tiles && !(resume[4] | resume[3] | resume[2] | resume[1] | resume[0]) &&
          mvin_transpose(ctx, t, outer)) {
        element += t.lanes * block[3];
        continue;
      }
      for (uint64_t lane = std::exchange(resume[4], 0); lane < t.lanes; lane++) {
        const uint64_t lane_position = outer * t.outer_stride + lane * t.lane_stride;
        uint64_t first[4];
        locate(t, lane_position, first);
        const bool exact = inside(t, first);
        for (uint64_t n = std::exchange(resume[3], 0); n < block[0]; n++) {
          for (uint64_t c = std::exchange(resume[2], 0); c < block[1]; c++) {
            for (uint64_t h = std::exchange(resume[1], 0); h < block[2]; h++) {
              const uint64_t row_position = lane_position + n * t.buffer_stride[0] +
                                            c * t.buffer_stride[1] + h * t.buffer_stride[2];
              const uint64_t row_spad = outer * t.spad_outer_stride + n * t.block_stride[0] +
                                        c * t.block_stride[1] + h * t.block_stride[2];
              uint64_t w = std::exchange(resume[0], 0);
              progress_->done = element;
              if (by_runs && block[3] - w > 1 &&
                  mvin_contiguous(ctx, t, lane, row_position + w * t.buffer_stride[3],
                                  row_spad + w * t.block_stride[3], block[3] - w)) {
                element += block[3] - w;
                continue;
              }
              for (; w < block[3]; w++, element++) {
                progress_->done = element;
                const uint64_t position = row_position + w * t.buffer_stride[3];
                const uint64_t spad_index = row_spad + w * t.block_stride[3];
                bool used = lane < t.used_lanes;
                const uint64_t to =
                    t.scratchpad + spad_index * t.element_size + lane * spad_lane_bytes_;
                uint64_t from = 0;
                if (used) {
                  uint64_t axis[4] = {first[0] + n, first[1] + c, first[2] + h, first[3] + w};
                  if (!exact) {
                    locate(t, position, axis);
                  }
                  from = dma_address(t, "mvin", position, axis);
                }
                if (from == SKIP) {
                  continue;
                }
                used = used && from != 0;
                if (t.scratchpad + spad_index * t.element_size >= spad_base_ + spad_lane_bytes_) {
                  finish();
                  return overflow("MVIN", to);
                }
                if (t.indirect && used) {
                  const uint64_t at[4] = {n, c, h, w};
                  from += indexed_offset(ctx, t, "mvin", outer, lane, at, spad_index);
                }
                if (t.memory_bytes && (from < t.memory_base ||
                                       from + t.element_size > t.memory_base + t.memory_bytes)) {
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
            }
          }
        }
      }
    }
    finish();
    return "";
  }

  // The same for an mvout, over the used lanes only.
  std::string mvout(const cp::ExecContext &ctx, const Insn &insn) {
    uint64_t start;
    const Transfer &t = begin(ctx, insn, "mvout", false, start);
    const uint64_t *block = t.block_dim;
    const bool by_runs = contiguous(t) && !t.accumulate;
    const bool by_tiles = transposable(t, true);
    uint64_t resume[6];
    resume_point(t, t.used_lanes, start, resume);
    uint64_t element = start;
    for (uint64_t outer = std::exchange(resume[5], 0); outer < t.outer_loops; outer++) {
      progress_->done = element;
      if (by_tiles && !(resume[4] | resume[3] | resume[2] | resume[1] | resume[0]) &&
          mvout_transpose(ctx, t, outer)) {
        element += t.used_lanes * block[3];
        continue;
      }
      for (uint64_t lane = std::exchange(resume[4], 0); lane < t.used_lanes; lane++) {
        const uint64_t lane_position = outer * t.outer_stride + lane * t.lane_stride;
        uint64_t first[4];
        locate(t, lane_position, first);
        const bool exact = inside(t, first);
        for (uint64_t n = std::exchange(resume[3], 0); n < block[0]; n++) {
          for (uint64_t c = std::exchange(resume[2], 0); c < block[1]; c++) {
            for (uint64_t h = std::exchange(resume[1], 0); h < block[2]; h++) {
              const uint64_t row_position = lane_position + n * t.buffer_stride[0] +
                                            c * t.buffer_stride[1] + h * t.buffer_stride[2];
              const uint64_t row_spad = outer * t.spad_outer_stride + n * t.block_stride[0] +
                                        c * t.block_stride[1] + h * t.block_stride[2];
              uint64_t w = std::exchange(resume[0], 0);
              progress_->done = element;
              if (by_runs && block[3] - w > 1 &&
                  mvout_contiguous(ctx, t, lane, row_position + w * t.buffer_stride[3],
                                   row_spad + w * t.block_stride[3], block[3] - w)) {
                element += block[3] - w;
                continue;
              }
              for (; w < block[3]; w++, element++) {
                progress_->done = element;
                const uint64_t position = row_position + w * t.buffer_stride[3];
                const uint64_t spad_index = row_spad + w * t.block_stride[3];
                uint64_t axis[4] = {first[0] + n, first[1] + c, first[2] + h, first[3] + w};
                if (!exact) {
                  locate(t, position, axis);
                }
                const uint64_t from =
                    t.scratchpad + spad_index * t.element_size + lane * spad_lane_bytes_;
                uint64_t to = dma_address(t, "mvout", position, axis);
                if (to == 0) {
                  continue;
                }
                if (t.scratchpad + spad_index * t.element_size >= spad_base_ + spad_lane_bytes_) {
                  finish();
                  return overflow("MVOUT", from);
                }
                if (t.indirect) {
                  const uint64_t at[4] = {n, c, h, w};
                  to += indexed_offset(ctx, t, "mvout", outer, lane, at, spad_index);
                }
                if (t.memory_bytes &&
                    (to < t.memory_base || to + t.element_size > t.memory_base + t.memory_bytes)) {
                  continue;
                }

                mvout_element(ctx, t, from, to);
              }
            }
          }
        }
      }
    }
    finish();
    return "";
  }

  // One element from the scratchpad at `from` to memory at `to`, added to what is there if the
  // transfer accumulates.
  static void mvout_element(const cp::ExecContext &ctx, const Transfer &t, uint64_t from,
                            uint64_t to) {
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

  // What memory holds at `to` plus what the scratchpad holds at `from`, read in that order; a NaN
  // is from's first.
  template <class F>
  static F accumulated(const cp::ExecContext &ctx, uint64_t to, uint64_t from) {
    const F current = load<F>(ctx, to);
    const F added   = load<F>(ctx, from);
    return sse_nan(added, current, current + added);
  }

  // The memory address of element `position` of the tensor, whose coordinates are `axis`: 0 past
  // the tensor (the buffer's rounding), SKIP outside a skipped axis of a masked transfer.
  static uint64_t dma_address(const Transfer &t, const char *name, uint64_t position,
                              const uint64_t axis[4]) {
    if (position >= t.buffer_size) {
      fail("%s: the descriptor reaches position %llu of a tensor of %llu", name,
           static_cast<unsigned long long>(position),
           static_cast<unsigned long long>(t.buffer_size));
    }
    if (position >= t.elements) {
      return 0;
    }
    const uint64_t offset = (axis[0] * t.mm_stride[0] + axis[1] * t.mm_stride[1] +
                             axis[2] * t.mm_stride[2] + axis[3] * t.mm_stride[3]) *
                            t.element_size;
    if (!t.masked) {
      return t.memory + offset;
    }
    bool in_box = true;
    uint64_t outside = 0;
    for (int i = 0; i < 4; i++) {
      const bool inside = axis[i] >= t.dim_low[i] && axis[i] < t.dim_high[i];
      in_box = in_box && inside;
      if ((t.skip_axes >> i & 1) && !inside) {
        outside = SKIP;
      }
    }
    return in_box ? t.memory + offset : outside;
  }

  // The same for an element whose coordinates are not at hand.
  static uint64_t dma_address(const Transfer &t, const char *name, uint64_t position) {
    uint64_t axis[4];
    locate(t, position, axis);
    return dma_address(t, name, position, axis);
  }

 private:
  static constexpr const char *SPAD_BASE_KEY = "vpu_spad_base_vaddr";

  uint64_t spad_lane_bytes_ = 0;
  uint64_t spad_base_       = 0xD0000000;

  uint64_t                  descriptor_ = 0;
  std::shared_ptr<Progress> progress_       = std::make_shared<Progress>();
};

}  // namespace tpu

#endif
