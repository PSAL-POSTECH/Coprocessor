// A TPU model's matrix unit: `tpu_mxu_units` arrays of tpu_mxu_registers x lanes each way, an
// operand that many registers; tpu_mxu_issue_slots sets its issue slots, and tpu_mxu_macs_per_pe, a mapping of bf16,
// int8 and fp8 to the multiply-accumulates a processing element does a cycle for that format (its rows a cycle:
// tpu_mxu_registers times them); a format not in the mapping is refused. The rest are required. An array's
// vmatpush follows its last by the cycles tpu_mxu_push_cycles states for the last one's format
// (tpu_mxu_xpose_push_cycles if that one was transposed) for each vector register that one read, a latching vmatmul
// by one less; its vpop follows its last by tpu_mxu_pop_cycles, by what that one wrote, for each register it wrote.
// 0 is no wait, however many registers. Each
// array: an input queue -> a line of tpu_mxu_delay_cycles -> one output queue per half of its
// columns. The field at 19:15: [1:0] what
// a word holds (1 four int8, 2 four 8-bit floats, 3 two bfloat16; 0 a single, an operand format only where the
// machine states tpu_mxu_single_inputs 1: it is rounded to bfloat16 as it enters, at bfloat16's rows a cycle;
// else it faults), and what a vpop writes (0 singles, 1 int32); [2] which operand a vmatprep is for (0
// weights, 1 inputs), whether a vmatmul latches the staged weights, or which half of the columns a
// vpop takes (0 lower, 1 upper);
// [4:3] which half of the depth a vmatpush fills (1 lower, 2 upper), of the columns a transposed one
// (a vmatpush's [2], the v6e's vmatpush.xpose: a lane is a depth and a register's rows are columns). A vpop's [3]: each row is its
// array's plus the next array's, as the v6e's vpop.add of mxu0 and mxu1. A vmatmul's outputs go to the upper
// half's queue only if the weights it computes with hold an upper half of the columns (a vmatpush that took a held
// vmatprep, or a transposed one of the upper columns, since the last latch), as the v6e pops only the lower half of
// a product no wider than the lanes; no vpop takes an upper half of the others. Format 1: four int8 a
// word, summed as int32, which a vpop of format 1 writes. sf.vc.iv's rd: [3:0] the array, [4] the
// 8-bit float of format 2 is E5M2 (else E4M3). Rows that enter the line together: a word of four
// rows at most. The encodings are funct6, vm and funct3 of custom-2: sf.vc.iv 0, 1 and 2, and
// sf.vc.v.i 2, as the tpu model's two arrays have them. The masked vmatprep, as the v6e's vmatprep.subr.msk, is for
// weights and is sf.vc.xv 2 (bfloat16), 3 (int8) and 1 (8-bit float, E5M2 by rd[4]); its rs1 is a scalar register
// whose value is the rows live: the held rows at and past it are zero. The rows counter's rows an entry at most,
// and each array's capacity: tpu_mxu_registers, a 16-bit format's rows a cycle. Rows over
// capacity is then the cycles a line took entries, whatever the format, a word of four 8-bit rows
// counted as two. A vmatprep while its operand's half is held fails with no reason: it waits. A
// vpop asking more rows than its idle array and queue hold faults. A failed check is a fault too.
// An int32 sum wraps as an int32 accumulator does.
#ifndef TPU_MXU_HPP
#define TPU_MXU_HPP

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

#if defined(__x86_64__)
#include <immintrin.h>
#endif
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "../required.hpp"
#include "machine.hpp"
#include "values.hpp"

namespace tpu {

class Mxu : public cp::Unit {
  using Cycle   = cp::Cycle;
  using Insn    = cp::Insn;
  using Counter = cp::Counter;

 public:
  // `name` is the component as its statistics report it; the model that holds the component says
  // it.
  Mxu(cp::Model &model, const char *name) : cp::Unit(model, name) {
    for (const cp::Encoding &e : {VMATMUL, VMATPUSH, VMATPREP, VPOP, PREP_MSK_BF16, PREP_MSK_INT8, PREP_MSK_FP8}) {
      register_insn(e);
    }
  }

  static constexpr uint32_t FORMAT    = 0x3;
  static constexpr uint32_t SECOND    = 0x4;
  static constexpr uint32_t LATCH     = 0x4;
  static constexpr uint32_t XPOSE     = 0x4;
  static constexpr uint32_t DEPTH     = 0x18;
  static constexpr uint32_t ADD       = 0x8;
  static constexpr uint32_t INT8      = 1;
  static constexpr uint32_t FP8       = 2;
  static constexpr uint32_t ARRAY     = 0xF;
  static constexpr uint32_t E5M2_RD   = 0x10;
  static constexpr uint32_t LINE_ROWS = 4;

  static uint32_t rows_in_word(uint32_t field) {
    return (field & FORMAT) == 0 ? 1 : (field & FORMAT) == 3 ? 2 : 4;
  }

  static uint32_t array_of(const cp_insn &insn) {
    return is_pop(insn) ? cp::rs2(insn) : cp::rd(insn) & ARRAY;
  }

  static constexpr uint64_t MAX_ARRAYS = 16;

  // The first tpu_mxu_units arrays are made here, their blocks the component's; an array's line
  // is tpu_mxu_delay_cycles stages (a systolic array's width + depth - 1). insns() takes as many a
  // cycle as the slots and pops can carry out, twice that deep.
  void configure(const cp::Params &config) override {
    using examples::required;
    const uint64_t lanes   = required(config, LANES_KEY, "the machine's lanes");
    const uint64_t entries = required(config, QUEUE_KEY, "the rows each array's queues hold");
    const uint64_t arrays  = required(config, ARRAYS_KEY, "the machine's arrays");
    if (lanes < 1) {
      throw cp::ParamError(LANES_KEY, config.get(LANES_KEY),
                                 "is not a lane count the array can have");
    }
    if (entries < LINE_ROWS || entries > UINT32_MAX) {
      throw cp::ParamError(QUEUE_KEY, config.get(QUEUE_KEY),
                                 "is not a queue size: a word of four rows needs 4");
    }
    if (arrays < 1 || arrays > MAX_ARRAYS) {
      throw cp::ParamError(
          ARRAYS_KEY, config.get(ARRAYS_KEY),
          "is not a number of arrays the instruction's rd[3:0] can name: 1 to 16");
    }

    const uint64_t registers =
        required(config, REGISTERS_KEY, "the registers an operand takes, 1 or 2");
    if (registers < 1 || registers > 2) {
      throw cp::ParamError(
          REGISTERS_KEY, config.get(REGISTERS_KEY),
          "is not 1 or 2: an operand is one register, or an upper and a lower half");
    }

    const uint64_t slots = required(config, SLOTS_KEY, "the MXU instructions issued a cycle");
    if (slots < 1 || slots > UINT32_MAX) {
      throw cp::ParamError(SLOTS_KEY, config.get(SLOTS_KEY),
                                 "is not a number of instructions a cycle");
    }
    registers_ = static_cast<uint32_t>(registers);
    for (uint32_t format = 1; format <= FORMAT; format++) {
      macs_[format] = 0;
      const char *key = MACS_KEYS[format];
      if (!config.get(key)) {
        continue;
      }
      const uint64_t macs = config.uint(key, 0);
      if (macs < 1 || registers * macs > LINE_ROWS) {
        throw cp::ParamError(key, config.get(key),
                             "is not a number of multiply-accumulates a cycle: tpu_mxu_registers times it is 1 to 4 rows");
      }
      macs_[format] = static_cast<uint32_t>(macs);
    }
    singles_ = config.get(SINGLES_KEY) && config.uint(SINGLES_KEY, 0) != 0;
    register_words_ = static_cast<uint32_t>(config.uint("vpu_vector_length_bits", 256) / 32);
    for (uint32_t format = 0; format <= FORMAT; format++) {
      const bool taken = format == 0 ? singles_ : macs_[format] != 0;
      push_cycles_[0][format] = taken ? cycles(config, PUSH_KEYS[format], "the cycles a register of a vmatpush holds back its array's next") : 0;
      push_cycles_[1][format] =
          taken ? cycles(config, XPOSE_PUSH_KEYS[format], "the cycles a register of a transposed vmatpush holds back its array's next") : 0;
    }
    for (uint32_t format = 0; format <= INT8; format++) {
      pop_cycles_[format] = cycles(config, POP_KEYS[format], "the cycles a register of a vpop holds back its array's next");
    }
    const uint64_t stages = required(config, DELAY_KEY, "the cycles of each array's line");
    if (stages < 1 || stages > UINT32_MAX) {
      throw cp::ParamError(DELAY_KEY, config.get(DELAY_KEY), "is not a delay in cycles");
    }

    insns().configure(2 * (slots + arrays), slots + arrays);
    uint32_t widest = 1;
    for (uint32_t format = 0; format <= FORMAT; format++) {
      widest = std::max(widest, rows_a_cycle(format));
    }
    entry_.set_width(widest * arrays);
    rows_.set_capacity(registers_ * arrays);
    issue_.set_width(slots);
    pop_.set_width(entries);
    units_ = arrays;
    for (size_t i = 0; i < units_; i++) {
      if (!arrays_[i]) {
        arrays_[i].emplace(*this, i, registers_);
      }
      arrays_[i]->configure(stages, entries);
    }
  }

  void reset() override {
    for (size_t i = 0; i < units_; i++) {
      arrays_[i]->state   = {};
      arrays_[i]->values  = {};
      arrays_[i]->in_line = 0;
    }
  }

  // Each array's line hands its finished word on and takes its next; then insns() in order, each
  // can_start out whole (or faulted). active_cycles counts the cycles some line holds a row.
  void cycle() override {
    uint64_t in_line = 0;
    for (size_t i = 0; i < units_; i++) {
      in_line += arrays_[i]->flow(entry_, rows_, registers_);
    }
    while (insns().length() && start(insns().front())) {
      insns().pop();
    }
    rows_in_flight_.add(in_line);
    active_cycles_.add(in_line != 0);
  }

  // What the cp_trace line adds to an issue: the array when there are several, and its queues.
  void trace_queues(const cp::Insn &insn) const override {
    const uint32_t which = array_of(insn);
    if (units_ > 1) {
      std::printf(", array %u", which);
    }
    if (which >= units_) {
      return;
    }
    const Array &a = *arrays_[which];
    std::printf(", input queue %u", static_cast<uint32_t>(a.input.size()));
    if (a.output_upper) {
      std::printf(", output queues %u and %u", static_cast<uint32_t>(a.output.size()),
                  static_cast<uint32_t>(a.output_upper->size()));
    } else {
      std::printf(", output queue %u", static_cast<uint32_t>(a.output.size()));
    }
  }

  static constexpr uint32_t     FORM = 0xFE00707F;
  static constexpr cp::Encoding VMATMUL{0x2200305B, FORM, "vmatmul"};
  static constexpr cp::Encoding VMATPUSH{0x2600305B, FORM, "vmatpush"};
  static constexpr cp::Encoding VMATPREP{0x2A00305B, FORM, "vmatprep"};
  static constexpr cp::Encoding VPOP{0x0800305B, FORM, "vpop"};
  static constexpr cp::Encoding PREP_MSK_BF16{0x2A00405B, FORM, "vmatprep_msk_bf16"};
  static constexpr cp::Encoding PREP_MSK_INT8{0x2E00405B, FORM, "vmatprep_msk_int8"};
  static constexpr cp::Encoding PREP_MSK_FP8{0x2600405B, FORM, "vmatprep_msk_fp8"};

 private:
  enum Operand : uint32_t { WEIGHTS, INPUTS };

  // One array's state: whether each operand's upper half is held, of how many rows and of which
  // kind; whether a push has staged weights, and a latch made them active; and whether the staged
  // and the active weights are int8; and whether the staged and the active weights hold an upper half of
  // the columns, which the pushes since the last latch brought; and the first cycles the array takes its next
  // vmatpush, latching vmatmul and vpop in.
  struct State {
    bool     held[2]       = {false, false};
    uint64_t rows[2]       = {0, 0};
    uint32_t kind[2]       = {0, 0};
    bool     pushed        = false;
    bool     staged_upper  = false;
    bool     active_upper  = false;
    bool     latched       = false;
    bool     staged_int8   = false;
    bool     active_int8   = false;
    Cycle    next_push     = 0;
    Cycle    next_latch    = 0;
    Cycle    next_pop      = 0;
  };

  // The outputs of one vmatmul (Spike), made when it is can_start out: `rows` x `width` 32-bit
  // words, a single's or an int32's, at [row * width + column].
  struct Batch {
    uint32_t              width = 0;
    std::vector<uint32_t> out;
  };

  // One array's values (Spike), flat: the upper half each vmatprep holds at [row * lanes + lane];
  // the weight of each column at each depth at [depth * width + column], as the pushes left them
  // (staged) and as the last latch took them (active), in the format they are computed in (floats,
  // int32, or int8 in groups of four depths for the dot product).
  struct Values {
    std::vector<float>   upper[2];
    std::vector<float>   staged;
    std::vector<float>   active_f32;
    std::vector<int32_t> active_i32;
    std::vector<int8_t>  active_i8x4;
    uint32_t             width = 0;
  };

  // A row's outputs: whether its inputs were int8, and (Spike) each column's 32 bits, a single's or
  // an int32's, from `offset` in its vmatmul's batch, shared by its copies.
  struct Out {
    bool                   int8 = false;
    std::shared_ptr<Batch> batch;
    size_t                 offset = 0;

    uint32_t bits(size_t column) const {
      return batch->out[offset + column];
    }
  };

  // A row in an input queue: its outputs, on the first row of an entry the rows that enter the line
  // with it, and whether its outputs go to the lower half's queue alone (the weights hold no upper columns).
  struct Input {
    uint32_t word;
    Out      out;
    bool     lower = false;
  };

  // An entry of a line: rows entered and left together, and whether they leave to the lower queue
  // alone.
  struct Word {
    uint32_t rows;
    Out      out[LINE_ROWS];
    bool     lower = false;
  };

  // One array: its issue slots, one instruction a cycle each; its queues and line, named
  // array<i>_<block>; its state, its values, and the rows in its line.
  struct Array {
    Array(Mxu &mxu, size_t i, uint32_t halves)
        : weight_issue{mxu, "weight_issue", 1},
          input_issue{mxu, "input_issue", 1},
          pop_issue{mxu, "pop_issue", 1},
          input{mxu, named(i, "input").c_str()},
          pipeline{mxu, named(i, "line").c_str()},
          output{mxu, named(i, halves > 1 ? "lower" : "output").c_str()} {
      if (halves > 1) {
        output_upper.emplace(mxu, named(i, "upper").c_str());
      }
    }

    void configure(uint64_t stages, uint64_t entries) {
      input.configure(entries);
      pipeline.configure(stages, 1);
      output.configure(entries);
      if (output_upper) {
        output_upper->configure(entries);
      }
    }

    cp::Queue<Out> &out(uint32_t half) {
      return half ? *output_upper : output;
    }

    const cp::Queue<Out> &out(uint32_t half) const {
      return half ? *output_upper : output;
    }

    // The finished word into every output queue, if each has room for all its rows; then the next
    // word in, if the shared input port has room for its rows, counted in `rows_in` up to `counted`
    // an entry. Returns the rows in the line.
    uint64_t flow(cp::Port &entry, Counter &rows_in, uint32_t counted) {
      if (pipeline.length()) {
        const uint32_t rows  = pipeline.front().rows;
        const bool     upper = output_upper && !pipeline.front().lower;
        if (output.available() >= rows && (!upper || output_upper->available() >= rows)) {
          Word w = pipeline.pop();
          for (uint32_t k = 0; k < rows; k++) {
            if ((upper && !output_upper->push(w.out[k])) || !output.push(std::move(w.out[k]))) {
              std::abort();
            }
          }
          in_line -= rows;
        }
      }

      if (input.length() && pipeline.available() && entry.utilize(input.front().word)) {
        Word w{input.front().word, {}, input.front().lower};
        for (uint32_t k = 0; k < w.rows; k++) {
          w.out[k] = input.pop().out;
        }
        rows_in.add(std::min(w.rows, counted));
        in_line += w.rows;
        if (!pipeline.push(std::move(w))) {
          std::abort();
        }
      }
      return in_line;
    }

    static std::string named(size_t i, const char *block) {
      return "array" + std::to_string(i) + "_" + block;
    }

    cp::Port                    weight_issue;
    cp::Port                    input_issue;
    cp::Port                    pop_issue;
    cp::Queue<Input>             input;
    cp::Pipeline<Word>           pipeline;
    cp::Queue<Out>               output;
    std::optional<cp::Queue<Out>> output_upper;
    State                   state;
    Values                  values;
    uint64_t                in_line = 0;
  };

  static bool is(const cp_insn &insn, const cp::Encoding &e) {
    return (insn.bits & e.mask) == e.match;
  }

  // The vector registers an operand of `vl` words spans.
  uint32_t registers_of(uint32_t vl) const { return (vl + register_words_ - 1) / register_words_; }

  // A required number of cycles.
  static uint32_t cycles(const cp::Params &config, const char *key, const char *what) {
    const uint64_t value = examples::required(config, key, what);
    if (value > 65535) {
      throw cp::ParamError(key, config.get(key), "is not a number of cycles: 0 to 65535");
    }
    return static_cast<uint32_t>(value);
  }

  // The instruction's field: sf.vc.iv's rs1 (an immediate); a masked vmatprep's is its encoding's format.
  static uint32_t field_of(const cp_insn &insn) {
    if (is(insn, PREP_MSK_BF16)) {
      return 3;
    }
    if (is(insn, PREP_MSK_INT8)) {
      return INT8;
    }
    return is(insn, PREP_MSK_FP8) ? FP8 : cp::rs1(insn);
  }

  static bool is_masked(const cp_insn &insn) {
    return is(insn, PREP_MSK_BF16) || is(insn, PREP_MSK_INT8) || is(insn, PREP_MSK_FP8);
  }

  static bool is_prep(const cp_insn &insn) {
    return is(insn, VMATPREP) || is_masked(insn);
  }

  static bool is_pop(const cp_insn &insn) {
    return is(insn, VPOP);
  }

  static bool e5m2(const cp_insn &insn) {
    return !is_pop(insn) && (cp::rd(insn) & E5M2_RD);
  }

  // What an operand's words hold: the format, and E5M2 apart from E4M3 (4 + 2).
  static uint32_t kind(const cp_insn &insn) {
    return (field_of(insn) & FORMAT) | (e5m2(insn) ? 4 : 0);
  }

  // The name of what an operand's words hold.
  static const char *kind_name(uint32_t kind) {
    static const char *const names[] = {"single", "int8", "E4M3", "bfloat16", "", "", "E5M2", ""};
    return names[kind & 7];
  }

  // Rows of `format` that enter the line together, one entry a cycle: tpu_mxu_registers times the
  // format's tpu_mxu_macs_per_pe member; 0 for a format the mapping has no member for. A single is rounded to
  // bfloat16 as its word enters the queue: its rows enter as bfloat16's do.
  uint32_t rows_a_cycle(uint32_t format) const {
    return registers_ * macs_[format == 0 ? FORMAT : format];
  }

  // Two results of one column added as a vpop of [3] adds them: int32 as an int32 accumulator
  // wraps, singles as floats.
  static uint32_t sum(uint32_t a, uint32_t b, bool int8) {
    if (int8) {
      return a + b;
    }
    float x;
    float y;
    std::memcpy(&x, &a, sizeof x);
    std::memcpy(&y, &b, sizeof y);
    const float z = x + y;
    uint32_t    bits;
    std::memcpy(&bits, &z, sizeof bits);
    return bits;
  }

  // A failed check, in `why`.
  template <class... A>
  static bool no(std::string &why, const char *format, A... a) {
    why = message(format, a...);
    return false;
  }

  // Whether the instruction is ever can_start out, its checks (of its fields, then of its array's
  // state) in their order; the first that fails is `why`.
  bool can_start(const Insn &insn, std::string &why) const {
    const uint32_t field  = field_of(insn);
    const uint32_t sew    = insn.sew_bits;
    const uint32_t format = field & FORMAT;
    const uint32_t which  = array_of(insn);
    const bool     prep   = is_prep(insn);
    const bool     push   = is(insn, VMATPUSH);
    const char    *what   = is_pop(insn) ? "vpop"
                            : prep       ? "vmatprep"
                            : push       ? "vmatpush"
                                         : "vmatmul";
    if (which >= units_) {
      return no(why, "%s: array %u, and the machine has %zu (tpu_mxu_units)", what, which, units_);
    }

    if (is_pop(insn)) {
      if (sew != 32 || (format != 0 && format != INT8)) {
        return no(
            why,
            "vpop: a result is a single or an int32 (format 0 or 1), and format %u of %u bits was asked",
            format, sew);
      }
      if ((field & ADD) && which + 1 >= units_) {
        return no(why, "vpop: [3] adds array %u's rows, and the machine has %zu (tpu_mxu_units)",
                  which + 1, units_);
      }
      return !(field & SECOND) || registers_ > 1 ||
             no(why,
                "vpop: [2] names the upper half of the columns, which an array of lanes x lanes has not");
    }

    if (format == 0 && !singles_) {
      return no(why,
                "%s: format 0 (singles) is not an operand format; the matrix unit takes int8, 8-bit floats and bfloat16",
                what);
    }
    if (rows_a_cycle(format) == 0) {
      return no(why, "%s: tpu_mxu_macs_per_pe has no %s, so the machine has no operand format %u",
                what, MACS_KEYS[format == 0 ? FORMAT : format] + sizeof("tpu_mxu_macs_per_pe"), format);
    }
    const State   &s       = arrays_[which]->state;
    const Operand  operand = !prep && !push ? INPUTS : prep && (field & SECOND) ? INPUTS : WEIGHTS;
    if (prep && s.held[operand]) {
      return false;
    }
    if (prep && registers_ < 2) {
      return no(
          why,
          "vmatprep: an operand of an array of lanes x lanes is one register, with no upper half");
    }
    if (sew != 32) {
      return no(why, "%s: its elements are words of 32 bits, not of %u", what, sew);
    }
    if ((cp::rd(insn) & E5M2_RD) && format != 2) {
      return no(why, "%s: rd[4] names E5M2, and format %u is no 8-bit float", what, format);
    }
    if (prep) {
      return true;
    }

    const uint32_t half = (field & DEPTH) >> 3;
    if (push && half == 0) {
      return no(why, "vmatpush: field %u names no half of the depth: [4:3] is 1 or 2", field);
    }
    if (push && half == 3) {
      return no(why, "vmatpush: [4:3] 3 is the v6e's vmatpush3, which is not modelled");
    }
    if (push && half == 2 && registers_ < 2) {
      return no(
          why,
          "vmatpush: [4:3] 2 names a second half of the depth, which an array of lanes x lanes has not");
    }
    const uint64_t rows = uint64_t{insn.vl} * rows_in_word(field);
    const bool columns_only = push && !(field & XPOSE);
    if (registers_ > 1 && !s.held[operand] && !columns_only) {
      return no(why, "%s: no vmatprep of its upper half came before it", what);
    }
    if (registers_ > 1 && s.held[operand] && s.rows[operand] != rows) {
      return no(why, "%s: %zu rows, and the vmatprep before it held %zu", what,
                static_cast<size_t>(rows), static_cast<size_t>(s.rows[operand]));
    }
    if (registers_ > 1 && s.held[operand] && s.kind[operand] != kind(insn)) {
      return no(why, "%s: words of %s, and the vmatprep before it held %s", what,
                kind_name(kind(insn)), kind_name(s.kind[operand]));
    }
    if (push) {
      return true;
    }

    const bool int8  = format == INT8;
    const bool latch = field & LATCH;
    if (latch && !s.pushed) {
      return no(why, "vmatmul: no weight was pushed before it");
    }
    if (!latch && !s.latched) {
      return no(why, "vmatmul: no weights were latched before it, and it does not latch");
    }
    const bool weights_int8 = latch ? s.staged_int8 : s.active_int8;
    return weights_int8 == int8 ||
           no(why, "vmatmul: inputs of %s, and the weights it computes with are %s",
              kind_name(kind(insn)), weights_int8 ? "int8" : "not int8");
  }

  // The head of insns(), can_start out whole in this cycle when its slots, its rows and its room
  // allow: a vpop takes its rows of one output queue through the pop port, a vmatmul puts its rows
  // in the input queue. True once it completed, or faulted.
  bool start(const Insn &insn) {
    std::string why;
    if (!can_start(insn, why)) {
      return why.empty() ? false : (fail(insn, why), true);
    }
    const uint32_t field = field_of(insn);
    const uint32_t vl    = insn.vl;
    Array         &a     = *arrays_[array_of(insn)];

    if (is_pop(insn)) {
      const uint32_t  half = field & SECOND ? 1 : 0;
      const bool      int8 = (field & FORMAT) == INT8;
      cp::Queue<Out> &out  = a.out(half);
      if (out.size() < vl && !a.input.size() && a.pipeline.idle()) {
        fail(insn, message("vpop: %u rows asked of the %s half, %zu computed", vl,
                           half ? "upper" : "lower", static_cast<size_t>(out.size())));
        return true;
      }
      Array *const          next = field & ADD ? &*arrays_[array_of(insn) + 1] : nullptr;
      cp::Queue<Out> *const more = next ? &next->out(half) : nullptr;
      if (more && more->size() < vl && !next->input.size() && next->pipeline.idle()) {
        fail(insn,
             message("vpop: %u rows asked of the next array's %s half, %zu computed", vl,
                     half ? "upper" : "lower", static_cast<size_t>(more->size())));
        return true;
      }
      if (now() < a.state.next_pop || (next && now() < next->state.next_pop)) {
        moved();
        return false;
      }
      if (out.length() < vl || (more && more->length() < vl) || pop_.available() < vl ||
          !a.pop_issue.available() || (next && !next->pop_issue.available())) {
        return false;
      }
      if (!a.pop_issue.utilize(1) || (next && !next->pop_issue.utilize(1)) || !pop_.utilize(vl)) {
        std::abort();
      }
      a.state.next_pop = now() + Cycle{pop_cycles_[field & FORMAT]} * registers_of(vl);
      if (next) {
        next->state.next_pop = a.state.next_pop;
      }

      std::vector<Out> rows;
      std::vector<Out> added;
      rows.reserve(vl);
      if (more) {
        added.reserve(vl);
      }
      uint32_t wrong = vl;
      for (uint32_t i = 0; i < vl && wrong == vl; i++) {
        Out row    = out.pop();
        Out second = more ? more->pop() : Out{int8, {}};
        if (row.int8 != int8 || second.int8 != int8) {
          wrong = i;
        } else {
          rows.push_back(std::move(row));
          if (more) {
            added.push_back(std::move(second));
          }
        }
      }
      if (functional()) {
        const cp::ExecContext &ctx = this->ctx();
        for (uint32_t lane = 0, first = half ? ctx.num_lanes() : 0; lane < ctx.num_lanes();
             lane++) {
          uint32_t *words = ctx.vreg_mut<uint32_t>(lane, cp::rd(insn));
          for (uint32_t i = 0; i < rows.size(); i++) {
            words[i] = more ? sum(rows[i].bits(first + lane), added[i].bits(first + lane), int8)
                            : rows[i].bits(first + lane);
          }
        }
      }
      if (wrong != vl) {
        fail(insn, message("vpop: format %u writes %s, and its row %u is of %s inputs",
                           field & FORMAT, int8 ? "int32" : "singles", wrong,
                           int8 ? "float" : "int8"));
        return true;
      }
      complete(insn);
      return true;
    }

    const bool      weights = is(insn, VMATPUSH) || (is_prep(insn) && !(field & SECOND));
    cp::Port      &slot    = weights ? a.weight_issue : a.input_issue;
    const uint64_t  rows    = uint64_t{vl} * rows_in_word(field);
    if ((is(insn, VMATPUSH) && now() < a.state.next_push) ||
        (is(insn, VMATMUL) && (field & LATCH) && now() < a.state.next_latch)) {
      moved();
      return false;
    }
    if (!issue_.available() || (is(insn, VMATMUL) && a.input.available() < rows) ||
        !slot.utilize(1) || !issue_.utilize(1)) {
      return false;
    }
    if (is_prep(insn)) {
      prep(insn, a, weights ? WEIGHTS : INPUTS, rows);
    } else if (is(insn, VMATPUSH)) {
      push(insn, a);
    } else {
      matmul(insn, a, rows);
    }
    complete(insn);
    return true;
  }

  // vmatprep holds the upper half of its operand until the next vmatpush or vmatmul of that operand
  // takes it; a masked one holds zero in the rows at and past the bound its rs1 names.
  void prep(const Insn &insn, Array &a, Operand operand, uint64_t rows) {
    a.state.held[operand] = true;
    a.state.rows[operand] = rows;
    a.state.kind[operand] = kind(insn);
    if (functional()) {
      Values &v = a.values;
      operand_rows(ctx(), insn, v.upper[operand]);
      if (is_masked(insn)) {
        const uint64_t bound = ctx().read_xreg(cp::rs1(insn));
        const size_t   lanes = ctx().num_lanes();
        for (size_t row = std::min<uint64_t>(bound, rows); row < rows; row++) {
          std::fill_n(v.upper[operand].data() + row * lanes, lanes, 0.0f);
        }
      }
    }
  }

  // vmatpush stages a weight per row in every column in one half of the depth: what it held moves
  // down as many depths, past its last is gone, and the rows take its top in their order. Nothing
  // enters the array. A transposed one (XPOSE) stages a column per row at every depth in one half of
  // the columns, which moves the same way.
  void push(const Insn &insn, Array &a) {
    const uint32_t half = (field_of(insn) & DEPTH) >> 3;
    if (functional()) {
      stage(ctx(), insn, a.values, half, a.state.held[WEIGHTS]);
    }
    a.state.staged_upper |= (field_of(insn) & XPOSE) ? half == 2 : a.state.held[WEIGHTS];
    a.state.held[WEIGHTS] = false;
    a.state.pushed        = true;
    const Cycle wait =
        Cycle{push_cycles_[field_of(insn) & XPOSE ? 1 : 0][field_of(insn) & FORMAT]} * registers_of(insn.vl);
    a.state.next_push     = now() + wait;
    a.state.next_latch    = now() + (wait ? wait - 1 : 0);
    a.state.staged_int8   = (field_of(insn) & FORMAT) == INT8;
  }

  // The values of a push: the rows into the flat staged weights.
  void stage(const cp::ExecContext &ctx, const Insn &insn, Values &v, uint32_t half, bool held) const {
    const uint32_t lanes  = ctx.num_lanes();
    const uint32_t width  = registers_ * lanes;
    const uint32_t format = field_of(insn) & FORMAT;
    const size_t   rows   = size_t{insn.vl} * rows_in_word(format);
    const size_t   top    = half == 1 ? 0 : lanes;
    const size_t   kept   = std::min<size_t>(rows, lanes);
    if (v.staged.empty()) {
      v.staged.assign(size_t{width} * width, 0.0f);
      v.width = width;
    }
    if (field_of(insn) & XPOSE) {
      stage_transposed(ctx, insn, v, top, rows, kept);
      return;
    }
    float *block = v.staged.data() + top * width;
    if (rows < lanes) {
      std::memmove(block + rows * width, block, (lanes - rows) * width * sizeof(float));
    }
    for (uint32_t lane = 0; lane < lanes; lane++) {
      gather(ctx, insn, lane, block + lane, width, kept);
    }
    if (registers_ > 1) {
      for (size_t row = 0; row < kept; row++) {
        if (held) {
          std::copy_n(&v.upper[WEIGHTS][row * lanes], lanes, block + row * width + lanes);
        } else {
          std::fill_n(block + row * width + lanes, lanes, 0.0f);
        }
      }
    }
  }

  // The values of a transposed push: lane l's rows are columns top.. at depth l, the vmatprep's
  // upper half the depths past the lanes; the half's older columns move along by the rows.
  void stage_transposed(const cp::ExecContext &ctx, const Insn &insn, Values &v, size_t top,
                        size_t rows, size_t kept) const {
    const uint32_t lanes = ctx.num_lanes();
    const uint32_t width = registers_ * lanes;
    for (uint32_t depth = 0; depth < width; depth++) {
      float *line = v.staged.data() + size_t{depth} * width + top;
      if (rows < lanes) {
        std::memmove(line + rows, line, (lanes - rows) * sizeof(float));
      }
    }
    for (uint32_t lane = 0; lane < lanes; lane++) {
      gather(ctx, insn, lane, v.staged.data() + size_t{lane} * width + top, 1, kept);
    }
    if (registers_ > 1) {
      for (size_t row = 0; row < kept; row++) {
        for (uint32_t lane = 0; lane < lanes; lane++) {
          v.staged[size_t{lanes + lane} * width + top + row] = v.upper[WEIGHTS][row * lanes + lane];
        }
      }
    }
  }

  // vmatmul: one that latches first makes the staged weights the active; then its outputs are made
  // and its vl words of 1, 2 or 4 rows enter the input queue, rows_a_cycle of them one entry.
  void matmul(const Insn &insn, Array &a, uint64_t rows) {
    const uint32_t         field = field_of(insn);
    const uint32_t         word  = rows_a_cycle(field & FORMAT);
    const bool             latch = field & LATCH;
    std::shared_ptr<Batch> batch;
    if (functional()) {
      if (latch) {
        latch_weights(a);
      }
      batch = make_batch(ctx(), insn, a, rows);
    }
    const bool lower = registers_ > 1 && !(latch ? a.state.staged_upper : a.state.active_upper);
    for (uint64_t row = 0; row < rows; row++) {
      Input in{row % word ? 0 : word,
               {(field & FORMAT) == INT8, batch, batch ? row * batch->width : 0},
               lower};
      if (!a.input.push(std::move(in))) {
        std::abort();
      }
    }
    a.state.held[INPUTS] = false;
    a.state.latched |= latch;
    if (latch) {
      a.state.active_int8  = a.state.staged_int8;
      a.state.active_upper = a.state.staged_upper;
      a.state.staged_upper = false;
    }
  }

  // The floats of the 8-bit formats' 256 bytes, E4M3 then E5M2, made once.
  static const float *fp8_table(bool e5m2) {
    static const std::vector<float> table = [] {
      std::vector<float> t(512);
      for (uint32_t byte = 0; byte < 256; byte++) {
        t[byte]       = fp8_to_float(static_cast<uint8_t>(byte), E4M3);
        t[256 + byte] = fp8_to_float(static_cast<uint8_t>(byte), E5M2);
      }
      return t;
    }();
    return table.data() + (e5m2 ? 256 : 0);
  }

  // One lane's words of an operand as floats, `PACK` rows a word, row r at dst[r * stride], the
  // first `limit` rows only.
  template <uint32_t PACK, class C>
  static void gather_rows(const cp::ExecContext &ctx, const Insn &insn, uint32_t lane, float *dst,
                          size_t stride, size_t limit, C convert) {
    const uint32_t *words = ctx.vreg<uint32_t>(lane, cp::rs2(insn));
    for (uint32_t i = 0; i < insn.vl; i++) {
      for (uint32_t slot = 0; slot < PACK; slot++) {
        const size_t row = size_t{i} * PACK + slot;
        if (row < limit) {
          dst[row * stride] = convert(words[i], slot);
        }
      }
    }
  }

  // One lane's words of an operand as floats, each read by a loop of its own format.
  static void gather(const cp::ExecContext &ctx, const Insn &insn, uint32_t lane, float *dst,
                     size_t stride, size_t limit) {
    switch (field_of(insn) & FORMAT) {
      case INT8:
        gather_rows<4>(ctx, insn, lane, dst, stride, limit, [](uint32_t word, uint32_t slot) {
          return static_cast<float>(static_cast<int8_t>(word >> (8 * slot)));
        });
        break;
      case 2: {
        const float *table = fp8_table(e5m2(insn));
        gather_rows<4>(ctx, insn, lane, dst, stride, limit, [table](uint32_t word, uint32_t slot) {
          return table[(word >> (8 * slot)) & 0xff];
        });
        break;
      }
      case 0:
        gather_rows<1>(ctx, insn, lane, dst, stride, limit, [](uint32_t word, uint32_t) {
          return bf16_to_float(single_to_bf16(word));
        });
        break;
      default:
        gather_rows<2>(ctx, insn, lane, dst, stride, limit, [](uint32_t word, uint32_t slot) {
          return bf16_to_float(static_cast<uint16_t>(word >> (16 * slot)));
        });
    }
  }

  // A single's bits rounded to bfloat16, to nearest-even (as the misc unit's pack rounds); a NaN stays a
  // quiet NaN.
  static uint16_t single_to_bf16(uint32_t bits) {
    if ((bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu)) {
      return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    return static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
  }

  // An int8 value as a float tile holds it; 0 for what no int8 is (a weight a float tile left at a
  // depth no int8 push reached).
  static int32_t float_to_int8(float value) {
    return value >= -128 && value <= 127 ? static_cast<int32_t>(value) : 0;
  }

  // The rows of one register group, flat at [row * lanes + lane].
  static void operand_rows(const cp::ExecContext &ctx, const Insn &insn,
                           std::vector<float> &rows) {
    const uint32_t lanes = ctx.num_lanes();
    rows.resize(size_t{insn.vl} * rows_in_word(field_of(insn) & FORMAT) * lanes);
    for (uint32_t lane = 0; lane < lanes; lane++) {
      gather(ctx, insn, lane, rows.data() + lane, lanes, rows.size() / lanes);
    }
  }

  // The latch: the staged weights become the active, in the format they are computed in.
  void latch_weights(Array &a) const {
    Values        &v     = a.values;
    const uint32_t width = v.width;
    if (!a.state.staged_int8) {
      v.active_f32 = v.staged;
      v.active_i32.clear();
      v.active_i8x4.clear();
      return;
    }

    if (!HAS_SDOT || width % 16 != 0) {
      v.active_i8x4.clear();
      v.active_i32.resize(v.staged.size());
      for (size_t i = 0; i < v.staged.size(); i++) {
        v.active_i32[i] = float_to_int8(v.staged[i]);
      }
      return;
    }

    v.active_i32.clear();
    v.active_i8x4.resize(v.staged.size());
    for (size_t k = 0; k < width; k++) {
      for (size_t c = 0; c < width; c++) {
        v.active_i8x4[(k / 4 * width + c) * 4 + k % 4] =
            static_cast<int8_t>(float_to_int8(v.staged[k * width + c]));
      }
    }
  }

  typedef int32_t  I4 __attribute__((vector_size(16), aligned(4), may_alias));
  typedef uint32_t U4 __attribute__((vector_size(16), aligned(4), may_alias));

  // RR rows of int8 inputs times the weights, the products as int32 summed wrapping as an int32
  // accumulator does, 8 columns at a time.
  template <int RR>
  static void micro_kernel_int8(const int32_t *in, const int32_t *w, uint32_t *out, uint32_t depth,
                        uint32_t width) {
    uint32_t c = 0;
    for (; c + 8 <= width; c += 8) {
      U4 acc[RR][2] = {};
      for (uint32_t k = 0; k < depth; k++) {
        const I4 w0 = *reinterpret_cast<const I4 *>(w + size_t(k) * width + c);
        const I4 w1 = *reinterpret_cast<const I4 *>(w + size_t(k) * width + c + 4);
        for (int r = 0; r < RR; r++) {
          const int32_t x = in[size_t(r) * depth + k];
          const I4      a = {x, x, x, x};
          acc[r][0]       = acc[r][0] + (U4)(a * w0);
          acc[r][1]       = acc[r][1] + (U4)(a * w1);
        }
      }
      for (int r = 0; r < RR; r++) {
        std::memcpy(out + size_t(r) * width + c, acc[r], sizeof acc[r]);
      }
    }
    for (; c < width; c++) {
      for (int r = 0; r < RR; r++) {
        uint32_t sum = 0;
        for (uint32_t k = 0; k < depth; k++) {
          sum += static_cast<uint32_t>(in[size_t(r) * depth + k] * w[size_t(k) * width + c]);
        }
        out[size_t(r) * width + c] = sum;
      }
    }
  }

#if defined(__aarch64__)
  // aarch64 needs the NEON dot product (built with -march=armv8.2-a+dotprod); a width that is not
  // a multiple of 16 takes micro_kernel_int8 on int32 weights.
  static constexpr bool HAS_SDOT = true;

  // RR rows of int8 inputs, four to a word, times weights as [depth / 4][column][4 depths], 16
  // columns at a time: sdot sums four products into an int32, and integer sums wrap the same in
  // any order.
  template <int RR>
  static void micro_kernel_sdot(const int8_t *in, const int8_t *w, uint32_t *out, uint32_t depth,
                                uint32_t width) {
    for (uint32_t c = 0; c < width; c += 16) {
      int32x4_t acc[RR][4] = {};
      for (uint32_t k = 0; k < depth / 4; k++) {
        const int8_t   *weight = w + (size_t{k} * width + c) * 4;
        const int8x16_t w0     = vld1q_s8(weight);
        const int8x16_t w1     = vld1q_s8(weight + 16);
        const int8x16_t w2     = vld1q_s8(weight + 32);
        const int8x16_t w3     = vld1q_s8(weight + 48);
        for (int r = 0; r < RR; r++) {
          int32_t four;
          std::memcpy(&four, in + (size_t(r) * (depth / 4) + k) * 4, sizeof four);
          const int8x16_t a = vreinterpretq_s8_s32(vdupq_n_s32(four));
          acc[r][0]         = vdotq_s32(acc[r][0], w0, a);
          acc[r][1]         = vdotq_s32(acc[r][1], w1, a);
          acc[r][2]         = vdotq_s32(acc[r][2], w2, a);
          acc[r][3]         = vdotq_s32(acc[r][3], w3, a);
        }
      }
      for (int r = 0; r < RR; r++) {
        for (int j = 0; j < 4; j++) {
          vst1q_s32(reinterpret_cast<int32_t *>(out + size_t(r) * width + c + 4 * j), acc[r][j]);
        }
      }
    }
  }

  // The dot-product tile over `rows` rows: blocks of four, then the rest in one block.
  static void micro_kernel_sdot_rows(const int8_t *in, const int8_t *w, uint32_t *out, uint32_t depth,
                            uint32_t width, size_t rows) {
    size_t row = 0;
    for (; row + 4 <= rows; row += 4) {
      micro_kernel_sdot<4>(in + row * depth, w, out + row * width, depth, width);
    }
    switch (rows - row) {
      case 3:
        micro_kernel_sdot<3>(in + row * depth, w, out + row * width, depth, width);
        break;
      case 2:
        micro_kernel_sdot<2>(in + row * depth, w, out + row * width, depth, width);
        break;
      case 1:
        micro_kernel_sdot<1>(in + row * depth, w, out + row * width, depth, width);
        break;
      default:
        break;
    }
  }
#else
  static constexpr bool HAS_SDOT = false;
#endif

#if defined(__aarch64__)
  static constexpr int MICRO_ROWS    = 8;
  static constexpr int MICRO_COLUMNS = 8;

  // RR rows of inputs times 8 columns of weights, row r of `in` at in[r * depth]: fused
  // multiply-adds on NEON.
  template <int RR>
  static void micro_block(const float *in, uint32_t depth, const float *w, size_t w_stride,
                          uint32_t *out, size_t out_stride) {
    float32x4_t acc[RR][2] = {};
    for (uint32_t k = 0; k < depth; k++) {
      const float32x4_t w0 = vld1q_f32(w + size_t(k) * w_stride);
      const float32x4_t w1 = vld1q_f32(w + size_t(k) * w_stride + 4);
      for (int r = 0; r < RR; r++) {
        const float32x4_t a = vdupq_n_f32(in[size_t(r) * depth + k]);
        acc[r][0] = vfmaq_f32(acc[r][0], a, w0);
        acc[r][1] = vfmaq_f32(acc[r][1], a, w1);
      }
    }
    for (int r = 0; r < RR; r++) {
      vst1q_f32(reinterpret_cast<float *>(out + size_t(r) * out_stride), acc[r][0]);
      vst1q_f32(reinterpret_cast<float *>(out + size_t(r) * out_stride + 4), acc[r][1]);
    }
  }
#elif defined(__x86_64__)
  static constexpr int MICRO_ROWS    = 6;
  static constexpr int MICRO_COLUMNS = 16;

  // The block on x86-64 with AVX2 and FMA (built with -mavx2 -mfma): 16 columns of two 8-lane
  // vectors, 6 rows at a time.
  template <int RR>
  static void micro_block(const float *in, uint32_t depth, const float *w, size_t w_stride,
                          uint32_t *out, size_t out_stride) {
    __m256 acc[RR][2];
    for (int r = 0; r < RR; r++) {
      acc[r][0] = _mm256_setzero_ps();
      acc[r][1] = _mm256_setzero_ps();
    }
    for (uint32_t k = 0; k < depth; k++) {
      const __m256 w0 = _mm256_loadu_ps(w + size_t(k) * w_stride);
      const __m256 w1 = _mm256_loadu_ps(w + size_t(k) * w_stride + 8);
      for (int r = 0; r < RR; r++) {
        const __m256 a = _mm256_set1_ps(in[size_t(r) * depth + k]);
        acc[r][0] = _mm256_fmadd_ps(a, w0, acc[r][0]);
        acc[r][1] = _mm256_fmadd_ps(a, w1, acc[r][1]);
      }
    }
    for (int r = 0; r < RR; r++) {
      _mm256_storeu_ps(reinterpret_cast<float *>(out + size_t(r) * out_stride), acc[r][0]);
      _mm256_storeu_ps(reinterpret_cast<float *>(out + size_t(r) * out_stride + 8), acc[r][1]);
    }
  }
#else
#error "the MXU needs aarch64, or x86-64 with AVX2 and FMA"
#endif

  template <int RR>
  static void micro_kernel(const float *in, const float *w, uint32_t *out, uint32_t depth,
                           uint32_t width) {
    uint32_t c = 0;
    for (; c + MICRO_COLUMNS <= width; c += MICRO_COLUMNS) {
      micro_block<RR>(in, depth, w + c, width, out + c, width);
    }
    if (c < width) {
      micro_tail<RR, MICRO_COLUMNS>(micro_block<RR>, in, w, out, depth, width, c);
    }
  }

  // The columns [c, width) a block of NR does not fill: the weights copied into a strip of NR
  // columns padded with zeros, the block run on it, and the columns that exist copied out.
  template <int RR, int NR>
  static void micro_tail(void (*block)(const float *, uint32_t, const float *, size_t, uint32_t *,
                                       size_t),
                         const float *in, const float *w, uint32_t *out, uint32_t depth,
                         uint32_t width, uint32_t c) {
    const uint32_t     n = width - c;
    std::vector<float> strip(size_t{depth} * NR, 0.0f);
    for (uint32_t k = 0; k < depth; k++) {
      std::copy_n(w + size_t(k) * width + c, n, strip.data() + size_t(k) * NR);
    }
    uint32_t block_out[RR * NR];
    block(in, depth, strip.data(), NR, block_out, NR);
    for (int r = 0; r < RR; r++) {
      std::memcpy(out + size_t(r) * width + c, block_out + r * NR, n * sizeof(uint32_t));
    }
  }

  // The buffers a call looks up once: they only grow and belong to no model.
  template <class T>
  static std::vector<T> &scratch() {
    static thread_local std::vector<T> buffer;
    return buffer;
  }

  template <int N, class K>
  static void rest_rows(size_t left, size_t row, K &kernel) {
    if (left == N) {
      kernel(std::integral_constant<int, N>(), row);
    } else if constexpr (N > 1) {
      rest_rows<N - 1>(left, row, kernel);
    }
  }

  // kernel(std::integral_constant<int, n>, first row) for the blocks of RT rows, then for the rest
  // in one block.
  template <int RT, class K>
  static void by_rows(size_t rows, K kernel) {
    size_t row = 0;
    for (; row + RT <= rows; row += RT) {
      kernel(std::integral_constant<int, RT>(), row);
    }
    if (row < rows) {
      rest_rows<RT - 1>(rows - row, row, kernel);
    }
  }

  // A vmatmul's outputs: its inputs read from the registers (and the vmatprep's upper half) as the
  // rows of its input vector, int8 as bytes by a four-lane transpose and floats gathered and
  // checked, then summed under the active weights.
  std::shared_ptr<Batch> make_batch(const cp::ExecContext &ctx, const Insn &insn,
                                    const Array &array, uint64_t rows) const {
    const Values  &v      = array.values;
    const uint32_t lanes  = ctx.num_lanes();
    const uint32_t width  = registers_ * lanes;
    const uint32_t format = field_of(insn) & FORMAT;
    auto           batch  = std::make_shared<Batch>();
    batch->width          = width;
    batch->out.resize(rows * width);
    if (format == INT8) {
      std::vector<int8_t> &input = scratch<int8_t>();
      input.assign(rows * width, 0);
      int8_t                *bytes = input.data();
      uint32_t               lane  = 0;
      std::vector<uint32_t> &t     = scratch<uint32_t>();
      for (; lane + 4 <= lanes; lane += 4) {
        t.resize(size_t{4} * insn.vl);
        for (uint32_t q = 0; q < 4; q++) {
          const uint32_t *words = ctx.vreg<uint32_t>(lane + q, cp::rs2(insn));
          std::copy(words, words + insn.vl, t.begin() + q * insn.vl);
        }
        for (uint32_t i = 0; i < insn.vl; i++) {
          for (uint32_t slot = 0; slot < 4; slot++) {
            uint32_t four = 0;
            for (uint32_t q = 0; q < 4; q++) {
              four |= ((t[q * insn.vl + i] >> (8 * slot)) & 0xff) << (8 * q);
            }
            std::memcpy(bytes + (size_t{i} * 4 + slot) * width + lane, &four, 4);
          }
        }
      }
      for (; lane < lanes; lane++) {
        const uint32_t *words = ctx.vreg<uint32_t>(lane, cp::rs2(insn));
        for (uint32_t i = 0; i < insn.vl; i++) {
          for (uint32_t slot = 0; slot < 4; slot++) {
            bytes[(size_t{i} * 4 + slot) * width + lane] =
                static_cast<int8_t>(words[i] >> (8 * slot));
          }
        }
      }
      if (registers_ > 1) {
        for (size_t row = 0; row < rows; row++) {
          for (uint32_t j = 0; j < lanes; j++) {
            bytes[row * width + lanes + j] =
                static_cast<int8_t>(float_to_int8(v.upper[INPUTS][row * lanes + j]));
          }
        }
      }
      micro_kernels_int8(v, bytes, rows, width, batch->out.data());
      return batch;
    }

    std::vector<float> &input = scratch<float>();
    input.resize(rows * width);
    float *in = input.data();
    for (uint32_t lane = 0; lane < lanes; lane++) {
      gather(ctx, insn, lane, in + lane, width, rows);
    }
    if (registers_ > 1) {
      for (size_t row = 0; row < rows; row++) {
        std::copy_n(&v.upper[INPUTS][row * lanes], lanes, in + row * width + lanes);
      }
    }
    micro_kernels(v, in, rows, width, batch->out.data());
    return batch;
  }

  // The outputs of `rows` rows of floats, [row * width + column], a single each: by the micro
  // kernels in blocks of rows, each product and add one fused multiply-add.
  static void micro_kernels(const Values &v, const float *in, size_t rows, uint32_t width,
                            uint32_t *out) {
    const float *w = v.active_f32.data();
    by_rows<MICRO_ROWS>(rows, [&](auto n, size_t row) {
      micro_kernel<decltype(n)::value>(in + row * width, w, out + row * width, width, width);
    });
  }

  // The same for int8 inputs: an int32 each, the sum wrapping as an int32 accumulator does.
  static void micro_kernels_int8(const Values &v, const int8_t *bytes, size_t rows, uint32_t width,
                        uint32_t *out) {
#if defined(__aarch64__)
    if (!v.active_i8x4.empty()) {
      micro_kernel_sdot_rows(bytes, v.active_i8x4.data(), out, width, width, rows);
      return;
    }
#endif
    std::vector<int32_t> &unpacked = scratch<int32_t>();
    unpacked.resize(rows * width);
    for (size_t i = 0; i < rows * width; i++) {
      unpacked[i] = bytes[i];
    }
    by_rows<4>(rows, [&](auto n, size_t row) {
      micro_kernel_int8<decltype(n)::value>(unpacked.data() + row * width, v.active_i32.data(),
                                    out + row * width, width, width);
    });
  }

  static constexpr const char *LANES_KEY     = "vpu_num_lanes";
  static constexpr const char *QUEUE_KEY     = "tpu_mxu_queue_entries";
  static constexpr const char *DELAY_KEY     = "tpu_mxu_delay_cycles";
  static constexpr const char *ARRAYS_KEY    = "tpu_mxu_units";
  static constexpr const char *REGISTERS_KEY = "tpu_mxu_registers";
  static constexpr const char *SLOTS_KEY     = "tpu_mxu_issue_slots";
  static constexpr const char *SINGLES_KEY   = "tpu_mxu_single_inputs";
  static constexpr const char *MACS_KEYS[4]  = {"", "tpu_mxu_macs_per_pe.int8",
                                                "tpu_mxu_macs_per_pe.fp8",
                                                "tpu_mxu_macs_per_pe.bf16"};
  // By format, 0 a single's: required for the formats the machine takes, and both of a vpop's.
  static constexpr const char *PUSH_KEYS[4] = {"tpu_mxu_push_cycles.f32", "tpu_mxu_push_cycles.int8",
                                               "tpu_mxu_push_cycles.fp8", "tpu_mxu_push_cycles.bf16"};
  static constexpr const char *XPOSE_PUSH_KEYS[4] = {
      "tpu_mxu_xpose_push_cycles.f32", "tpu_mxu_xpose_push_cycles.int8", "tpu_mxu_xpose_push_cycles.fp8",
      "tpu_mxu_xpose_push_cycles.bf16"};
  static constexpr const char *POP_KEYS[2] = {"tpu_mxu_pop_cycles.f32", "tpu_mxu_pop_cycles.int32"};

  cp::Port                    entry_{*this, "input", 1};
  Counter                      rows_{*this, "rows", 1};
  Counter                      rows_in_flight_{*this, "rows_in_flight"};
  Counter                      active_cycles_{*this, "active_cycles"};
  cp::Port                    issue_{*this, "issue", 1};
  std::optional<Array>         arrays_[MAX_ARRAYS];
  cp::Port                    pop_{*this, "pop", 256};
  uint32_t                     registers_    = 1;
  uint32_t                     macs_[4]      = {0, 0, 0, 0};
  uint32_t                     push_cycles_[2][4] = {};
  uint32_t                     pop_cycles_[2] = {};
  uint32_t                     register_words_ = 8;
  bool                         singles_      = false;
  size_t                       units_        = 1;
};

}

#endif
