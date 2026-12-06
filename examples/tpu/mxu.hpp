// A TPU model's matrix unit: `tpu_mxu_units` arrays of tpu_mxu_registers x lanes each way (lanes x lanes under
// tpu_mxu_bound_to_lanes: 1), an operand that many registers; tpu_mxu_issue_slots, tpu_mxu_word_a_cycle and
// tpu_mxu_int8_macs_per_pe set its issue slots and its rows a cycle. A key the machine leaves out is the model's Shape.
// Each array: an input queue -> a line of tpu_mxu_delay_cycles -> one output queue per half of its columns.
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

#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#endif
#if defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#include <arm_neon.h>
#include <sys/auxv.h>
#endif

#include "machine.hpp"
#include "values.hpp"

namespace tpu {

template <class Shape>
class Mxu : public Component {
  static_assert(Shape::REGISTERS == 1 || Shape::REGISTERS == 2, "an operand is one register, or an upper and a lower half");
  using Config = cp::Config;
  using Cycle = cp::Cycle;
  using Host = cp::Host;
  using Insn = cp::Insn;
  using Counter = cp::Counter;
  using Port = cp::Port;

 public:
  // `name` is the component as its statistics report it; the model that holds the component says it.
  Mxu(cp::Coprocessor &cp, const char *name) : Component(cp, name) {
    for (const cp::Encoding &e : {MATMUL, PUSH, PREP, POP}) register_insn(e);
  }

  // The field at 19:15: [1:0] what a word holds (0 a single, 1 four int8, 2 four 8-bit floats, 3 two bfloat16), and
  // what a vpop writes (0 singles, 1 int32); [2] which operand a vmatprep is for (0 weights, 1 inputs), whether a
  // vmatmul latches the staged weights, or which half of the columns a vpop takes (0 lower, 1 upper); [4:3] which half
  // of the depth a vmatpush fills (1 lower, 2 upper).
  static constexpr uint32_t FORMAT = 0x3, SECOND = 0x4, LATCH = 0x4, DEPTH = 0x18;
  // A vpop's [3]: each row is its array's plus the next array's, as the v6e's vpop.add of mxu0 and mxu1.
  static constexpr uint32_t ADD = 0x8;
  // Format 1: four int8 a word, summed as int32, which a vpop of format 1 writes.
  static constexpr uint32_t INT8 = 1;
  // sf.vc.iv's rd: [3:0] the array, [4] the 8-bit float of format 2 is E5M2 (else E4M3).
  static constexpr uint32_t ARRAY = 0xF, E5M2_RD = 0x10;
  // Rows that enter the line together: a word of four rows at most.
  static constexpr uint32_t LINE_ROWS = 4;
  static uint32_t rows_in_word(uint32_t field) { return (field & FORMAT) == 3 ? 2 : (field & FORMAT) ? 4 : 1; }
  static uint32_t array_of(const vcix_insn &insn) { return is_pop(insn) ? cp::rs2(insn) : cp::rd(insn) & ARRAY; }
  static constexpr uint64_t MAX_ARRAYS = 16;

  // The first tpu_mxu_units arrays are made here, their blocks the component's; an array's line defaults to its
  // width + depth - 1 stages. insns() takes as many a cycle as the slots and pops can carry out, twice that deep.
  void configure(const Config &config) override {
    const uint64_t lanes = config.uint(LANES_KEY, 128), entries = config.uint(QUEUE_KEY, 256), arrays = config.uint(ARRAYS_KEY, 1);
    if (lanes < 1)
      throw cp::ConfigError(LANES_KEY, config.get(LANES_KEY), "is not a lane count the array can have");
    if (entries < LINE_ROWS || entries > UINT32_MAX)
      throw cp::ConfigError(QUEUE_KEY, config.get(QUEUE_KEY), "is not a queue size: a word of four rows needs 4");
    if (arrays < 1 || arrays > MAX_ARRAYS)
      throw cp::ConfigError(ARRAYS_KEY, config.get(ARRAYS_KEY),
                                    "is not a number of arrays the instruction's rd[3:0] can name: 1 to 16");
    const uint64_t bound = config.uint(BOUND_KEY, 0);
    if (bound > 1)
      throw cp::ConfigError(BOUND_KEY, config.get(BOUND_KEY), "is not 0 (the model's array) or 1 (an array of lanes x lanes)");
    const uint64_t registers = config.uint(REGISTERS_KEY, bound ? 1 : Shape::REGISTERS);
    if (registers < 1 || registers > 2)
      throw cp::ConfigError(REGISTERS_KEY, config.get(REGISTERS_KEY), "is not 1 or 2: an operand is one register, or an upper and a lower half");
    if (bound && registers != 1)
      throw cp::ConfigError(REGISTERS_KEY, config.get(REGISTERS_KEY), "is not 1, and tpu_mxu_bound_to_lanes: 1 makes the array lanes x lanes");
    const uint64_t slots = config.uint(SLOTS_KEY, Shape::SLOTS), word = config.uint(WORD_KEY, Shape::WORD_A_CYCLE);
    if (slots < 1 || slots > UINT32_MAX)
      throw cp::ConfigError(SLOTS_KEY, config.get(SLOTS_KEY), "is not a number of instructions a cycle");
    if (word > 1)
      throw cp::ConfigError(WORD_KEY, config.get(WORD_KEY), "is not 0 (a row a cycle) or 1 (a word a cycle)");
    const uint64_t macs = config.uint(INT8_MACS_KEY, Shape::INT8_MACS);
    if (macs < 1 || macs > 2)
      throw cp::ConfigError(INT8_MACS_KEY, config.get(INT8_MACS_KEY),
                            "is not 1 or 2: an int8 row a cycle is the work of one or two 16-bit rows");
    registers_ = static_cast<uint32_t>(registers), word_a_cycle_ = word, int8_macs_ = static_cast<uint32_t>(macs);
    const uint64_t stages = config.uint(DELAY_KEY, 2 * registers_ * lanes - 1);
    if (stages < 1 || stages > UINT32_MAX)
      throw cp::ConfigError(DELAY_KEY, config.get(DELAY_KEY), "is not a delay in cycles");
    insns().configure(2 * (slots + arrays), slots + arrays);
    uint32_t widest = 1;
    for (uint32_t format = 0; format <= FORMAT; format++) widest = std::max(widest, rows_a_cycle(format));
    entry_.set_width(widest * arrays);
    rows_.set_capacity(counted_rows(word_a_cycle_) * arrays);
    issue_.set_width(slots);
    pop_.set_width(entries);
    units_ = arrays;
    for (size_t i = 0; i < units_; i++) {
      if (!arrays_[i]) arrays_[i].emplace(*this, i, registers_);
      arrays_[i]->configure(stages, entries);
    }
  }
  // Registers and its own state only: no memory of the host's, so no Spike trap.
  bool may_trap(const Insn &) const override { return false; }
  void reset() override {
    for (size_t i = 0; i < units_; i++) arrays_[i]->state = {}, arrays_[i]->shared = std::make_shared<Values>(), arrays_[i]->in_line = 0;
  }
  // Each array's line hands its finished word on and takes its next; then insns() in order, each carried out whole
  // (or faulted). active_cycles counts the cycles some line holds a row.
  void cycle() override {
    uint64_t in_line = 0;
    for (size_t i = 0; i < units_; i++) in_line += arrays_[i]->flow(entry_, rows_, counted_rows(word_a_cycle_));
    while (insns().length() && carry_out(insns().front())) insns().pop();
    rows_in_flight_.add(in_line);
    active_cycles_.add(in_line != 0);
  }

  // What the [tpu] trace adds to an issue: the array when there are several, and its queues.
  void trace_queues(const vcix_insn &insn) const override {
    const uint32_t which = array_of(insn);
    if (units_ > 1) std::printf(", array %u", which);
    if (which >= units_) return;
    const Array &a = *arrays_[which];
    std::printf(", input queue %u", static_cast<uint32_t>(a.input.size()));
    if (a.upper)
      std::printf(", output queues %u and %u", static_cast<uint32_t>(a.lower.size()), static_cast<uint32_t>(a.upper->size()));
    else
      std::printf(", output queue %u", static_cast<uint32_t>(a.lower.size()));
  }

  // funct6, vm and funct3 of custom-2: sf.vc.iv 0, 1 and 2, and sf.vc.v.i 2, as the tpu model's two arrays have them.
  static constexpr uint32_t FORM = 0xFE00707F;
  static constexpr cp::Encoding MATMUL{0x2200305B, FORM, "vmatmul"};
  static constexpr cp::Encoding PUSH{0x2600305B, FORM, "vmatpush"};
  static constexpr cp::Encoding PREP{0x2A00305B, FORM, "vmatprep"};
  static constexpr cp::Encoding POP{0x0800305B, FORM, "vpop"};

 private:
  enum Operand : uint32_t { WEIGHTS, INPUTS };
  // One array's state: whether each operand's upper half is held, of how many rows and of which kind; whether a push
  // has staged weights, and a latch made them active; and whether the staged and the active weights are int8.
  struct State {
    bool held[2] = {false, false};
    uint64_t rows[2] = {0, 0};
    uint32_t kind[2] = {0, 0};
    bool pushed = false, latched = false;
    bool staged_int8 = false, active_int8 = false;
  };
  // The inputs of one vmatmul (Spike), as it read them, until a flush makes their outputs: `rows` x `width` floats, or
  // int8 bytes, [row][depth], for int8; whether a float is a NaN, or makes an inexact product; then the outputs, [row * width + column].
  struct Batch {
    bool int8 = false, nan = false, inexact = false, finite = true, done = false;
    uint32_t width = 0;
    size_t rows = 0;
    std::vector<float> in;
    std::vector<int8_t> in8;
    std::vector<uint32_t> out;
  };
  // One array's values (Spike), flat: the upper half each operand's vmatprep holds at [row * lanes + lane]; the weight
  // of each column (registers x lanes) at each depth as the pushes left them (staged) and as the last latch took them
  // (active), at [depth * width + column]; the active weights as the format they are computed in: floats and whether any is a NaN and whether every product they make is exact, or int8 weights as int32,
  // or as int8 in groups of four depths for the dot product; and when a latch left out all-zero depths and columns,
  // the kept ones and the weights as [kept depth][kept column padded to 16] (latch_weights).
  struct Values {
    std::vector<float> upper[2];
    std::vector<int8_t> upper8[2];
    std::vector<float> staged, active;
    std::vector<int32_t> active_i32;
    std::vector<std::shared_ptr<Batch>> pending;
    std::vector<int8_t> active_dot, staged_dot;
    bool dot_valid = false;
    // Every push so far was int8 and kept `staged` equal to staged_dot's values (int8_only); the push then writes only
    // staged_dot and leaves `staged` stale until a float push or a float latch needs it (restore_floats).
    bool int8_only = false, staged_stale = false, whole_groups = false;
    uint32_t width = 0;
    bool active_nan = false, active_exact = false;
    bool compact = false;
    uint32_t kept_depths = 0, kept_columns = 0, padded_columns = 0;
    std::vector<uint32_t> depths, columns;
    std::vector<float> packed;
    std::vector<int32_t> packed_i32;
    std::vector<int8_t> packed_dot;
  };
  // A row's outputs: whether its inputs were int8, and (Spike) each column's 32 bits, a single's or an int32's, from
  // `offset` in its vmatmul's batch, made once by a flush and shared by every copy of the row.
  struct Out {
    bool int8 = false;
    std::shared_ptr<Batch> batch;
    size_t offset = 0;
    uint32_t bits(size_t column) const { return batch->out[offset + column]; }
  };
  // A row in an input queue: its outputs, and on the first row of an entry the rows that enter the line with it.
  struct Input {
    uint32_t word;
    Out out;
  };
  // An entry of a line: rows entered and left together.
  struct Word {
    uint32_t rows;
    Out out[LINE_ROWS];
  };
  // One array: its issue slots, one instruction a cycle each; its queues and line, named array<i>_<block>; its state,
  // its values, and the rows in its line.
  struct Array {
    Array(Mxu &mxu, size_t i, uint32_t halves)
        : weight_issue{mxu, "weight_issue", 1},
          input_issue{mxu, "input_issue", 1},
          pop_issue{mxu, "pop_issue", 1},
          input{mxu, named(i, "input")},
          line{mxu, named(i, "line")},
          lower{mxu, named(i, halves > 1 ? "lower" : "output")} {
      if (halves > 1) upper.emplace(mxu, named(i, "upper"));
    }
    void configure(uint64_t stages, uint64_t entries) {
      input.configure(entries);
      line.configure(stages, 1);
      lower.configure(entries);
      if (upper) upper->configure(entries);
    }
    cp::Queue<Out> &out(uint32_t half) { return half ? *upper : lower; }
    const cp::Queue<Out> &out(uint32_t half) const { return half ? *upper : lower; }
    // The finished word into every output queue, if each has room for all its rows; then the next word in, if the
    // shared input port has room for its rows, counted in `rows_in` up to `counted` an entry. Returns the rows in the
    // line.
    uint64_t flow(Port &entry, Counter &rows_in, uint32_t counted) {
      if (line.length()) {
        const uint32_t rows = line.front().rows;
        if (lower.available() >= rows && (!upper || upper->available() >= rows)) {
          Word w = line.pop();
          for (uint32_t k = 0; k < rows; k++)
            if ((upper && !upper->push(w.out[k])) || !lower.push(std::move(w.out[k]))) std::abort();
          in_line -= rows;
        }
      }
      if (input.length() && line.available() && entry.utilize(input.front().word)) {
        Word w{input.front().word, {}};
        for (uint32_t k = 0; k < w.rows; k++) w.out[k] = input.pop().out;
        rows_in.add(std::min(w.rows, counted));
        in_line += w.rows;
        if (!line.push(std::move(w))) std::abort();
      }
      return in_line;
    }
    static const char *named(size_t i, const char *block) { return cp::intern("array" + std::to_string(i) + "_" + block); }

    Port weight_issue, input_issue, pop_issue;
    cp::Queue<Input> input;
    cp::Pipeline<Word> line;
    cp::Queue<Out> lower;
    std::optional<cp::Queue<Out>> upper;
    State state;
    // The values sit behind a pointer: the copy of the model before a DMA's execute shares them (an Mxu execute is
    // never copied, a DMA's never reads or writes them, gem5 never writes them), so a rollback restores the same ones.
    std::shared_ptr<Values> shared = std::make_shared<Values>();
    Values &values() { return *shared; }
    const Values &values() const { return *shared; }
    uint64_t in_line = 0;
  };

  static bool is(const vcix_insn &insn, const cp::Encoding &e) { return (insn.bits & e.mask) == e.match; }
  static bool is_pop(const vcix_insn &insn) { return is(insn, POP); }
  static bool e5m2(const vcix_insn &insn) { return !is_pop(insn) && (cp::rd(insn) & E5M2_RD); }
  // What an operand's words hold: the format, and E5M2 apart from E4M3 (4 + 2); its name.
  static uint32_t kind(const vcix_insn &insn) { return (cp::rs1(insn) & FORMAT) | (e5m2(insn) ? 4 : 0); }
  static const char *kind_name(uint32_t kind) {
    static const char *const names[] = {"singles", "int8", "E4M3", "bfloat16", "", "", "E5M2", ""};
    return names[kind & 7];
  }
  // Rows of `format` that enter the line together, one entry a cycle: a word under tpu_mxu_word_a_cycle, else a row;
  // int8's tpu_mxu_int8_macs_per_pe times a 16-bit format's.
  uint32_t rows_a_cycle(uint32_t format) const {
    if (format == INT8) return (word_a_cycle_ ? 2 : 1) * int8_macs_;
    return word_a_cycle_ ? rows_in_word(format) : 1;
  }
  // Two results of one column added as a vpop of [3] adds them: int32 as an int32 accumulator wraps, singles as floats.
  static uint32_t sum(uint32_t a, uint32_t b, bool int8) {
    if (int8) return a + b;
    float x, y;
    std::memcpy(&x, &a, sizeof x), std::memcpy(&y, &b, sizeof y);
    const float z = x + y;
    uint32_t bits;
    std::memcpy(&bits, &z, sizeof bits);
    return bits;
  }
  // The rows counter's rows an entry at most, and each array's capacity: a 16-bit word's rows under
  // tpu_mxu_word_a_cycle, else one. Rows over capacity is then the cycles a line took entries, whatever the format,
  // a word of four 8-bit rows counted as two.
  static constexpr uint32_t counted_rows(bool word_a_cycle) { return word_a_cycle ? 2 : 1; }
  // A failed check, in `why`.
  template <class... A>
  static bool no(std::string &why, const char *format, A... a) {
    why = message(format, a...);
    return false;
  }
  // Whether the instruction is ever carried out, its checks (of its fields, then of its array's state) in their order;
  // the first that fails is `why`. A vmatprep while its operand's half is held fails with no reason: it waits.
  bool carried(const Insn &insn, std::string &why) const {
    const uint32_t field = cp::rs1(insn), sew = insn.sew_bits, format = field & FORMAT;
    const uint32_t which = array_of(insn);
    const bool prep = is(insn, PREP), push = is(insn, PUSH);
    const char *what = is_pop(insn) ? "vpop" : prep ? "vmatprep" : push ? "vmatpush" : "vmatmul";
    if (which >= units_) return no(why, "%s: array %u, and the machine has %zu (tpu_mxu_units)", what, which, units_);
    if (is_pop(insn)) {
      if (sew != 32 || (format != 0 && format != INT8))
        return no(why, "vpop: a result is a single or an int32 (format 0 or 1), and format %u of %u bits was asked",
                  format, sew);
      if ((field & ADD) && which + 1 >= units_)
        return no(why, "vpop: [3] adds array %u's rows, and the machine has %zu (tpu_mxu_units)", which + 1, units_);
      return !(field & SECOND) || registers_ > 1 ||
             no(why, "vpop: [2] names the upper half of the columns, which an array of lanes x lanes has not");
    }
    const State &s = arrays_[which]->state;
    const Operand operand = !prep && !push ? INPUTS : prep && (field & SECOND) ? INPUTS : WEIGHTS;
    if (prep && s.held[operand]) return false;
    if (prep && registers_ < 2)
      return no(why, "vmatprep: an operand of an array of lanes x lanes is one register, with no upper half");
    if (sew != 32) return no(why, "%s: its elements are words of 32 bits, not of %u", what, sew);
    if ((cp::rd(insn) & E5M2_RD) && format != 2)
      return no(why, "%s: rd[4] names E5M2, and format %u is no 8-bit float", what, format);
    if (prep) return true;
    const uint32_t half = (field & DEPTH) >> 3;
    if (push && half == 0) return no(why, "vmatpush: field %u names no half of the depth: [4:3] is 1 or 2", field);
    if (push && half == 3) return no(why, "vmatpush: [4:3] 3 is the v6e's vmatpush3, which is not modelled");
    if (push && half == 2 && registers_ < 2)
      return no(why, "vmatpush: [4:3] 2 names a second half of the depth, which an array of lanes x lanes has not");
    const uint64_t rows = uint64_t{insn.vl} * rows_in_word(field);
    if (registers_ > 1 && !s.held[operand]) return no(why, "%s: no vmatprep of its upper half came before it", what);
    if (registers_ > 1 && s.rows[operand] != rows)
      return no(why, "%s: %zu rows, and the vmatprep before it held %zu", what, static_cast<size_t>(rows),
                static_cast<size_t>(s.rows[operand]));
    if (registers_ > 1 && s.kind[operand] != kind(insn))
      return no(why, "%s: words of %s, and the vmatprep before it held %s", what, kind_name(kind(insn)),
                kind_name(s.kind[operand]));
    if (push) return true;
    const bool int8 = format == INT8, latch = field & LATCH;
    if (latch && !s.pushed) return no(why, "vmatmul: no weight was pushed before it");
    if (!latch && !s.latched) return no(why, "vmatmul: no weights were latched before it, and it does not latch");
    const bool weights_int8 = latch ? s.staged_int8 : s.active_int8;
    return weights_int8 == int8 || no(why, "vmatmul: inputs of %s, and the weights it computes with are %s",
                                      kind_name(kind(insn)), weights_int8 ? "int8" : "not int8");
  }
  // The head of insns(), carried out whole in this cycle when its slots, its rows and its room allow: a vpop takes
  // its rows of one output queue through the pop port, a vmatmul puts its rows in the input queue, both at once. True
  // once it completed, or faulted: a failed check, or a vpop asking more rows than its idle array and queue hold.
  bool carry_out(const Insn &insn) {
    std::string why;
    if (!carried(insn, why)) return why.empty() ? false : (fault(insn, why), true);
    const uint32_t field = cp::rs1(insn), vl = insn.vl;
    Array &a = *arrays_[array_of(insn)];
    if (is_pop(insn)) {
      const uint32_t half = field & SECOND ? 1 : 0;
      const bool int8 = (field & FORMAT) == INT8;
      cp::Queue<Out> &out = a.out(half);
      if (out.size() < vl && !a.input.size() && a.line.idle())
        return fault(insn, message("vpop: %u rows asked of the %s half, %zu computed", vl, half ? "upper" : "lower",
                                   static_cast<size_t>(out.size()))),
               true;
      Array *const next = field & ADD ? &*arrays_[array_of(insn) + 1] : nullptr;
      cp::Queue<Out> *const more = next ? &next->out(half) : nullptr;
      if (more && more->size() < vl && !next->input.size() && next->line.idle())
        return fault(insn, message("vpop: %u rows asked of the next array's %s half, %zu computed", vl,
                                   half ? "upper" : "lower", static_cast<size_t>(more->size()))),
               true;
      if (out.length() < vl || (more && more->length() < vl) || pop_.available() < vl || !a.pop_issue.available() ||
          (next && !next->pop_issue.available()))
        return false;
      if (!a.pop_issue.utilize(1) || (next && !next->pop_issue.utilize(1)) || !pop_.utilize(vl)) std::abort();
      std::vector<Out> rows, added;
      rows.reserve(vl);
      if (more) added.reserve(vl);
      uint32_t wrong = vl;
      for (uint32_t i = 0; i < vl && wrong == vl; i++) {
        Out row = out.pop();
        Out next = more ? more->pop() : Out{int8, {}};
        if (row.int8 != int8 || next.int8 != int8) wrong = i;
        else {
          rows.push_back(std::move(row));
          if (more) added.push_back(std::move(next));
        }
      }
      values([&](const Host &host) {
        flush(a);
        if (next) flush(*next);
        for (uint32_t lane = 0, first = half ? host.lanes() : 0; lane < host.lanes(); lane++)
          store_words(host, lane, cp::rd(insn), static_cast<uint32_t>(rows.size()), [&](uint32_t i) {
            return more ? sum(rows[i].bits(first + lane), added[i].bits(first + lane), int8) : rows[i].bits(first + lane);
          });
      });
      if (wrong != vl)
        return fault(insn, message("vpop: format %u writes %s, and its row %u is of %s inputs", field & FORMAT,
                                   int8 ? "int32" : "singles", wrong, int8 ? "float" : "int8")),
               true;
      complete(insn);
      return true;
    }
    const bool weights = is(insn, PUSH) || (is(insn, PREP) && !(field & SECOND));
    Port &slot = weights ? a.weight_issue : a.input_issue;
    const uint64_t rows = uint64_t{vl} * rows_in_word(field);
    if (!issue_.available() || (is(insn, MATMUL) && a.input.available() < rows) || !slot.utilize(1) || !issue_.utilize(1))
      return false;
    if (is(insn, PREP)) prep(insn, a, weights ? WEIGHTS : INPUTS, rows);
    else if (is(insn, PUSH)) push(insn, a);
    else matmul(insn, a, rows);
    complete(insn);
    return true;
  }
  // vmatprep holds the upper half of its operand until the next vmatpush or vmatmul of that operand takes it.
  void prep(const Insn &insn, Array &a, Operand operand, uint64_t rows) {
    a.state.held[operand] = true, a.state.rows[operand] = rows, a.state.kind[operand] = kind(insn);
    values([&](const Host &host) {
      Values &v = a.values();
      operand_rows(host, insn, v.upper[operand]);
      v.upper8[operand].resize(v.upper[operand].size());
      const float *__restrict from = v.upper[operand].data();
      int8_t *__restrict to = v.upper8[operand].data();
      for (size_t i = 0, n = v.upper[operand].size(); i < n; i++) to[i] = static_cast<int8_t>(int8_of(from[i]));
    });
  }
  // vmatpush stages a weight per row in every column in one half of the depth: what it held moves down as many
  // depths, past its last is gone, and the rows take its top in their order. Nothing enters the array.
  void push(const Insn &insn, Array &a) {
    const uint32_t half = (cp::rs1(insn) & DEPTH) >> 3;
    values([&](const Host &host) {
      Values &v = a.values();
      const uint32_t lanes = host.lanes(), width = registers_ * lanes, format = cp::rs1(insn) & FORMAT;
      const uint32_t pack = rows_in_word(format);
      const size_t rows = size_t{insn.vl} * pack, top = half == 1 ? 0 : lanes, kept = std::min<size_t>(rows, lanes);
      const bool dot = dot_product() && width % 16 == 0;
      if (v.staged.empty()) {
        v.staged.assign(size_t{width} * width, 0.0f), v.width = width;
        if (dot) v.staged_dot.assign(v.staged.size(), 0), v.dot_valid = true, v.int8_only = true;
      }
      if (dot && format == INT8 && v.dot_valid && v.int8_only) {
        push_words(host, insn, v, top, kept, lanes, width);
        v.staged_stale = true;
        return;
      }
      restore_floats(v);
      v.int8_only = false;
      float *block = v.staged.data() + top * width;
      if (rows < lanes) std::memmove(block + rows * width, block, (lanes - rows) * width * sizeof(float));
      for (uint32_t lane = 0; lane < lanes; lane++) gather(host, insn, lane, block + lane, width, kept);
      if (registers_ > 1)
        for (size_t row = 0; row < kept; row++)
          std::copy_n(&v.upper[WEIGHTS][row * lanes], lanes, block + row * width + lanes);
      if (dot && format == INT8 && v.dot_valid) push_dot(v, block, top, rows, kept, lanes, width);
      else v.dot_valid = false;
    });
    a.state.held[WEIGHTS] = false, a.state.pushed = true, a.state.staged_int8 = (cp::rs1(insn) & FORMAT) == INT8;
  }
  // vmatmul: one that latches first makes the staged weights the active; then its vl words of 1, 2 or 4 rows enter the
  // input queue, their outputs made later (flush()), rows_a_cycle of them one entry.
  void matmul(const Insn &insn, Array &a, uint64_t rows) {
    const uint32_t field = cp::rs1(insn), word = rows_a_cycle(field & FORMAT);
    const bool latch = field & LATCH;
    std::shared_ptr<Batch> batch;
    values([&](const Host &host) {
      if (latch) flush(a), latch_weights(a);
      batch = make_batch(host, insn, a, rows);
      a.values().pending.push_back(batch);
    });
    for (uint64_t row = 0; row < rows; row++) {
      Input in{row % word ? 0 : word, {(field & FORMAT) == INT8, batch, batch ? row * batch->width : 0}};
      if (!a.input.push(std::move(in))) std::abort();
    }
    a.state.held[INPUTS] = false, a.state.latched |= latch;
    if (latch) a.state.active_int8 = a.state.staged_int8;
  }
  // The floats of the 8-bit format's 256 bytes, E4M3 then E5M2, made once.
  static const float *fp8_table(bool e5m2) {
    static const std::vector<float> table = [] {
      std::vector<float> t(512);
      for (uint32_t byte = 0; byte < 256; byte++) t[byte] = fp8_to_float(static_cast<uint8_t>(byte), E4M3), t[256 + byte] = fp8_to_float(static_cast<uint8_t>(byte), E5M2);
      return t;
    }();
    return table.data() + (e5m2 ? 256 : 0);
  }
  // One lane's words of an operand as floats, `pack` rows a word, row r at dst[r * stride], the first `limit` rows only.
  template <uint32_t PACK, class C>
  static void gather_rows(const Host &host, const Insn &insn, uint32_t lane, float *dst, size_t stride, size_t limit, C convert) {
    for_words(host, insn, lane, [&](uint32_t i, uint32_t word) {
      for (uint32_t slot = 0; slot < PACK; slot++)
        if (size_t row = size_t{i} * PACK + slot; row < limit) dst[row * stride] = convert(word, slot);
    });
  }
  static void gather(const Host &host, const Insn &insn, uint32_t lane, float *dst, size_t stride, size_t limit) {
    switch (cp::rs1(insn) & FORMAT) {
      case 0:
        gather_rows<1>(host, insn, lane, dst, stride, limit, [](uint32_t word, uint32_t) {
          float value;
          std::memcpy(&value, &word, sizeof value);
          return value;
        });
        break;
      case INT8:
        gather_rows<4>(host, insn, lane, dst, stride, limit, [](uint32_t word, uint32_t slot) { return static_cast<float>(static_cast<int8_t>(word >> (8 * slot))); });
        break;
      case 2: {
        const float *table = fp8_table(e5m2(insn));
        gather_rows<4>(host, insn, lane, dst, stride, limit, [table](uint32_t word, uint32_t slot) { return table[(word >> (8 * slot)) & 0xff]; });
        break;
      }
      default:
        gather_rows<2>(host, insn, lane, dst, stride, limit, [](uint32_t word, uint32_t slot) { return bf16_to_float(static_cast<uint16_t>(word >> (16 * slot))); });
    }
  }
  // An int8 value as a float tile holds it; 0 for what no int8 is (a weight a float tile left at a depth no int8
  // push reached).
  static int32_t int8_of(float value) { return value >= -128 && value <= 127 ? static_cast<int32_t>(value) : 0; }
  // Calls f(index, word) for each of the vl words of one lane's register group, one vreg callback a register.
  template <class F>
  static void for_words(const Host &host, const Insn &insn, uint32_t lane, F f) {
    const uint32_t per_register = host.vlen_bits() / 32;
    for (uint32_t first = 0, reg = cp::rs2(insn); first < insn.vl; first += per_register, reg++) {
      const uint32_t *words = host.vreg<uint32_t>(lane, reg);
      const uint32_t count = std::min(per_register, insn.vl - first);
      for (uint32_t i = 0; i < count; i++) f(first + i, words[i]);
    }
  }
  // Writes f(index) as the word `index` of one lane's register group, for `count` words, one vreg callback a register.
  template <class F>
  static void store_words(const Host &host, uint32_t lane, uint32_t reg, uint32_t count, F f) {
    const uint32_t per_register = host.vlen_bits() / 32;
    for (uint32_t first = 0; first < count; first += per_register, reg++) {
      uint32_t *words = host.vreg_mut<uint32_t>(lane, reg);
      const uint32_t n = std::min(per_register, count - first);
      for (uint32_t i = 0; i < n; i++) words[i] = f(first + i);
    }
  }
  // The rows of one register group, flat at [row * lanes + lane].
  static void operand_rows(const Host &host, const Insn &insn, std::vector<float> &rows) {
    const uint32_t format = cp::rs1(insn) & FORMAT, pack = rows_in_word(format), lanes = host.lanes();
    rows.resize(size_t{insn.vl} * pack * lanes);
    for (uint32_t lane = 0; lane < lanes; lane++) gather(host, insn, lane, rows.data() + lane, lanes, rows.size() / lanes);
  }
  // The latch: the staged weights become the active, as int8 too when they are, and whether any is a NaN.
  // The staged weights in the sdot layout follow an int8 push as the float ones do: the half's groups of four depths
  // move down with one memmove when the push is a whole number of groups, else the half is made again from the floats.
  // An int8 push straight into the sdot layout: a lane's word of four rows is the word of four depths at its column.
  void push_words(const Host &host, const Insn &insn, Values &v, size_t top, size_t kept, uint32_t lanes, uint32_t width) {
    int8_t *dot = v.staged_dot.data();
    const size_t rows = size_t{insn.vl} * 4;
    if (rows < lanes) std::memmove(dot + (top / 4 + rows / 4) * width * 4, dot + top / 4 * width * 4, (lanes - rows) / 4 * width * 4);
    for (uint32_t lane = 0; lane < lanes; lane++)
      for_words(host, insn, lane, [&](uint32_t i, uint32_t word) {
        if (size_t{i} * 4 < kept) std::memcpy(dot + ((top / 4 + i) * size_t{width} + lane) * 4, &word, 4);
      });
    if (registers_ > 1)
      for (size_t row = 0; row < kept; row++)
        for (uint32_t j = 0; j < lanes; j++)
          dot[((top + row) / 4 * width + lanes + j) * 4 + (top + row) % 4] = v.upper8[WEIGHTS][row * lanes + j];
  }
  // The float staged weights from the sdot ones, when int8 pushes left them stale (they were equal before those).
  static void restore_floats(Values &v) {
    if (!v.staged_stale) return;
    for (size_t k = 0; k < v.width; k++)
      for (size_t c = 0; c < v.width; c++) v.staged[k * v.width + c] = v.staged_dot[(k / 4 * v.width + c) * 4 + k % 4];
    v.staged_stale = false;
  }
  static void push_dot(Values &v, const float *block, size_t top, size_t rows, size_t kept, uint32_t lanes, uint32_t width) {
    int8_t *dot = v.staged_dot.data();
    size_t last = kept;
    if (rows < lanes && rows % 4 == 0)
      std::memmove(dot + (top / 4 + rows / 4) * width * 4, dot + top / 4 * width * 4, (lanes - rows) / 4 * width * 4);
    else if (rows < lanes)
      last = lanes;
    for (size_t row = 0; row < last; row++)
      for (size_t c = 0; c < width; c++)
        dot[((top + row) / 4 * width + c) * 4 + (top + row) % 4] = static_cast<int8_t>(int8_of(block[row * width + c]));
  }
  // The latch: the staged weights become the active, and the all-zero depths and columns are left out of a compact copy; x * 0 = +-0 and acc + (+-0) == acc
  // bit for bit (acc starts +0, is never -0), a zero column sums to +0 as the full sum, so with finite inputs (0 x inf is a NaN) the sums are identical.
  void latch_weights(Array &a) const {
    Values &v = a.values();
    const uint32_t width = v.width;
    if (a.state.staged_int8) {
      v.active_nan = v.active_exact = false;
      if (dot_product() && width % 16 == 0) {
        v.active_i32.clear();
        if (!v.dot_valid) {
          v.staged_dot.resize(v.staged.size());
          for (size_t k = 0; k < width; k++)
            for (size_t c = 0; c < width; c++)
              v.staged_dot[(k / 4 * width + c) * 4 + k % 4] = static_cast<int8_t>(int8_of(v.staged[k * width + c]));
          v.dot_valid = true;
        }
        v.active_dot = v.staged_dot;
        const int8_t *dot = v.active_dot.data();
        std::vector<uint8_t> &depth = scratch<uint8_t>(0), &column = scratch<uint8_t>(1);
        depth.assign(width, 0), column.assign(width, 0);
        for (size_t g = 0; g < width / 4; g++) {
          uint32_t any = 0;
          for (size_t c = 0; c < width; c++) {
            uint32_t word;
            std::memcpy(&word, dot + (g * width + c) * 4, sizeof word);
            any |= word, column[c] |= word != 0;
          }
          for (size_t i = 0; i < 4; i++) depth[g * 4 + i] = (any >> (8 * i)) & 0xff ? 1 : 0;
        }
        find_zeros(v, 4, depth, column);
        if (v.compact) {
          v.packed_dot.assign(size_t{v.depths.size()} / 4 * v.padded_columns * 4, 0);
          bool whole = v.kept_depths % 4 == 0;
          v.whole_groups = false;
          for (size_t kk = 0; whole && kk < v.kept_depths; kk += 4) whole = v.depths[kk] % 4 == 0 && v.depths[kk + 3] == v.depths[kk] + 3 && v.depths[kk + 1] == v.depths[kk] + 1 && v.depths[kk + 2] == v.depths[kk] + 2;
          v.whole_groups = whole;
          if (whole)
            for (size_t kg = 0; kg < v.kept_depths / 4; kg++)
              for (size_t j = 0; j < v.kept_columns; j++)
                std::memcpy(&v.packed_dot[(kg * v.padded_columns + j) * 4], dot + (v.depths[kg * 4] / 4 * width + v.columns[j]) * 4, 4);
          else
            for (size_t kk = 0; kk < v.kept_depths; kk++) {
              const size_t k = v.depths[kk];
              for (size_t j = 0; j < v.kept_columns; j++)
                v.packed_dot[(kk / 4 * v.padded_columns + j) * 4 + kk % 4] = dot[(k / 4 * width + v.columns[j]) * 4 + k % 4];
            }
        }
      } else {
        v.active_dot.clear();
        v.active_i32.resize(v.staged.size());
        for (size_t i = 0; i < v.staged.size(); i++) v.active_i32[i] = int8_of(v.staged[i]);
        const int32_t *w = v.active_i32.data();
        flags(w, width, [](int32_t x) { return x != 0; }, v);
        if (v.compact) {
          v.packed_i32.assign(v.depths.size() * v.padded_columns, 0);
          for (size_t kk = 0; kk < v.kept_depths; kk++)
            for (size_t j = 0; j < v.kept_columns; j++) v.packed_i32[kk * v.padded_columns + j] = w[size_t{v.depths[kk]} * width + v.columns[j]];
        }
      }
    } else {
      restore_floats(v);
      v.active = v.staged;
      v.active_i32.clear(), v.active_dot.clear();
      bool inexact, nonfinite;
      scan(v.active.data(), v.active.size(), v.active_nan, inexact, nonfinite);
      v.active_exact = !inexact;
      const uint32_t *bits = reinterpret_cast<const uint32_t *>(v.active.data());
      flags(bits, width, [](uint32_t x) { return (x & 0x7fffffff) != 0; }, v);
      if (v.compact) {
        v.packed.assign(v.depths.size() * v.padded_columns, 0.0f);
        for (size_t kk = 0; kk < v.kept_depths; kk++)
          for (size_t j = 0; j < v.kept_columns; j++) v.packed[kk * v.padded_columns + j] = v.active[size_t{v.depths[kk]} * width + v.columns[j]];
      }
    }
  }
  // The nonzero depths and columns of weights at [depth * width + column].
  template <class T, class NZ>
  static void flags(const T *w, uint32_t width, NZ nonzero, Values &v) {
    std::vector<uint8_t> &depth = scratch<uint8_t>(0), &column = scratch<uint8_t>(1);
    depth.assign(width, 0), column.assign(width, 0);
    uint8_t *__restrict columns = column.data(), *__restrict depths = depth.data();
    const T *__restrict weights = w;
    for (size_t k = 0; k < width; k++) {
      uint8_t any = 0;
      for (size_t c = 0; c < width; c++) {
        const uint8_t nz = nonzero(weights[k * width + c]);
        any |= nz, columns[c] |= nz;
      }
      depths[k] = any;
    }
    find_zeros(v, 1, depth, column);
  }
  // The kept depths (padded to `group` with zero weights) and columns (padded to 16); compact when some are left out.
  static void find_zeros(Values &v, size_t group, const std::vector<uint8_t> &depth, const std::vector<uint8_t> &column) {
    const uint32_t width = v.width;
    v.depths.clear(), v.columns.clear();
    for (size_t i = 0; i < width; i++) {
      if (depth[i]) v.depths.push_back(i);
      if (column[i]) v.columns.push_back(i);
    }
    v.kept_depths = v.depths.size(), v.kept_columns = v.columns.size(), v.padded_columns = (v.kept_columns + 15) / 16 * 16;
    v.compact = v.kept_depths < width || v.kept_columns < width;
    if (v.compact)
      while (v.depths.size() % group) v.depths.push_back(v.depths.empty() ? 0 : v.depths.front());
    else
      v.depths.clear(), v.columns.clear();
  }
  typedef float F4 __attribute__((vector_size(16), aligned(4), may_alias));
  typedef int32_t I4 __attribute__((vector_size(16), aligned(4), may_alias));
  typedef uint32_t U4 __attribute__((vector_size(16), aligned(4), may_alias));
  // RR rows of inputs times the weights, CB columns at a time (16: the fastest of 8 and 16 on both architectures at 64 rows and more),
  // one product rounded then one sum rounded, k in order: each column's sum is the scalar chain's, with no NaN to carry.
  static constexpr uint32_t CB = 16;
  template <int RR>
  static void tile(const float *in, const float *w, uint32_t *out, uint32_t depth, uint32_t width) {
    uint32_t c = 0;
    for (; c + CB <= width; c += CB) {
      F4 acc[RR][CB / 4] = {};
      for (uint32_t k = 0; k < depth; k++) {
        const F4 *weight = reinterpret_cast<const F4 *>(w + size_t(k) * width + c);
        for (int r = 0; r < RR; r++) {
          const float x = in[size_t(r) * depth + k];
          const F4 a = {x, x, x, x};
          for (uint32_t j = 0; j < CB / 4; j++) {
            const F4 p = a * weight[j];
            acc[r][j] = acc[r][j] + p;
          }
        }
      }
      for (int r = 0; r < RR; r++) std::memcpy(out + size_t(r) * width + c, acc[r], sizeof acc[r]);
    }
    for (; c < width; c++)
      for (int r = 0; r < RR; r++) {
        float sum = 0;
        for (uint32_t k = 0; k < depth; k++) {
          const float p = in[size_t(r) * depth + k] * w[size_t(k) * width + c];
          sum = sum + p;
        }
        std::memcpy(out + size_t(r) * width + c, &sum, sizeof sum);
      }
  }
  // The same for int8: RR rows, the products as int32 summed wrapping as an int32 accumulator does, 8 columns at a time.
  template <int RR>
  static void tile_int8(const int32_t *in, const int32_t *w, uint32_t *out, uint32_t depth, uint32_t width) {
    uint32_t c = 0;
    for (; c + 8 <= width; c += 8) {
      U4 acc[RR][2] = {};
      for (uint32_t k = 0; k < depth; k++) {
        const I4 w0 = *reinterpret_cast<const I4 *>(w + size_t(k) * width + c);
        const I4 w1 = *reinterpret_cast<const I4 *>(w + size_t(k) * width + c + 4);
        for (int r = 0; r < RR; r++) {
          const int32_t x = in[size_t(r) * depth + k];
          const I4 a = {x, x, x, x};
          acc[r][0] = acc[r][0] + (U4)(a * w0), acc[r][1] = acc[r][1] + (U4)(a * w1);
        }
      }
      for (int r = 0; r < RR; r++) std::memcpy(out + size_t(r) * width + c, acc[r], sizeof acc[r]);
    }
    for (; c < width; c++)
      for (int r = 0; r < RR; r++) {
        uint32_t sum = 0;
        for (uint32_t k = 0; k < depth; k++) sum += static_cast<uint32_t>(in[size_t(r) * depth + k] * w[size_t(k) * width + c]);
        out[size_t(r) * width + c] = sum;
      }
  }
#if defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
  // Whether the CPU has the NEON dot product (sdot), found once.
  static bool dot_product() {
    static const bool has = getauxval(AT_HWCAP) & (1ul << 20);
    return has;
  }
  // RR rows of int8 inputs, four to a word, times weights as [depth / 4][column][4 depths], 16 columns at a time: sdot
  // sums four products into an int32, and integer sums wrap the same in any order.
  template <int RR>
  __attribute__((target("arch=armv8.2-a+dotprod"))) static void tile_dot(const int8_t *in, const int8_t *w, uint32_t *out, uint32_t depth, uint32_t width) {
    for (uint32_t c = 0; c < width; c += 16) {
      int32x4_t acc[RR][4] = {};
      for (uint32_t k = 0; k < depth / 4; k++) {
        const int8_t *weight = w + (size_t{k} * width + c) * 4;
        const int8x16_t w0 = vld1q_s8(weight), w1 = vld1q_s8(weight + 16), w2 = vld1q_s8(weight + 32), w3 = vld1q_s8(weight + 48);
        for (int r = 0; r < RR; r++) {
          int32_t four;
          std::memcpy(&four, in + (size_t(r) * (depth / 4) + k) * 4, sizeof four);
          const int8x16_t a = vreinterpretq_s8_s32(vdupq_n_s32(four));
          acc[r][0] = vdotq_s32(acc[r][0], w0, a), acc[r][1] = vdotq_s32(acc[r][1], w1, a);
          acc[r][2] = vdotq_s32(acc[r][2], w2, a), acc[r][3] = vdotq_s32(acc[r][3], w3, a);
        }
      }
      for (int r = 0; r < RR; r++)
        for (int j = 0; j < 4; j++) vst1q_s32(reinterpret_cast<int32_t *>(out + size_t(r) * width + c + 4 * j), acc[r][j]);
    }
  }
  static void tile_dot_rows(const int8_t *in, const int8_t *w, uint32_t *out, uint32_t depth, uint32_t width, size_t rows) {
    size_t row = 0;
    for (; row + 4 <= rows; row += 4) tile_dot<4>(in + row * depth, w, out + row * width, depth, width);
    switch (rows - row) {
      case 3: tile_dot<3>(in + row * depth, w, out + row * width, depth, width); break;
      case 2: tile_dot<2>(in + row * depth, w, out + row * width, depth, width); break;
      case 1: tile_dot<1>(in + row * depth, w, out + row * width, depth, width); break;
      default: break;
    }
  }
#else
  static bool dot_product() { return false; }
  static void tile_dot_rows(const int8_t *, const int8_t *, uint32_t *, uint32_t, uint32_t, size_t) { std::abort(); }
#endif
  // The outputs of a vmatmul's `rows` rows, [row * width + column], a single or an int32 each (the input vector is vs2's
  // lanes then the vmatprep's upper half). Sums run in blocks when no NaN is in the inputs or the weights, else as
  // the scalar multiply_add chain.
  // Whether any of x is a NaN, or an infinity too (nonfinite), and whether any makes inexact products: an exact one is zero, or has at most 8 significant
  // bits (a bfloat16, or an 8-bit float) and a magnitude in [2^-63, 2^63), so a product has 16 bits and neither
  // underflows nor overflows a single.
  static void scan(const float *x, size_t n, bool &nan, bool &inexact, bool &nonfinite) {
    uint32_t nans = 0, inexacts = 0, nonfinites = 0;
    for (size_t i = 0; i < n; i++) {
      uint32_t bits;
      std::memcpy(&bits, x + i, sizeof bits);
      const uint32_t magnitude = bits & 0x7fffffff, exponent = magnitude >> 23;
      nans |= magnitude > 0x7f800000;
      nonfinites |= magnitude >= 0x7f800000;
      inexacts |= (magnitude != 0) & (((bits & 0xffff) != 0) | (exponent < 64) | (exponent > 189));
    }
    nan = nans, inexact = inexacts, nonfinite = nonfinites;
  }
#if defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
  static bool fma_available() { return true; }
  // RR rows of inputs times the weights, 8 columns at a time, each sum a fused multiply-add. Where every product is
  // exact (scan) the fma's one rounding is the two roundings of tile(), bit for bit; with an infinity or a NaN
  // it is not (the NaN's sign and payload), so this runs only when both operands are finite and exact.
  template <int RR>
  static void tile_fma(const float *in, const float *w, uint32_t *out, uint32_t depth, uint32_t width) {
    for (uint32_t c = 0; c + 8 <= width; c += 8) {
      float32x4_t acc[RR][2] = {};
      for (uint32_t k = 0; k < depth; k++) {
        const float32x4_t w0 = vld1q_f32(w + size_t(k) * width + c), w1 = vld1q_f32(w + size_t(k) * width + c + 4);
        for (int r = 0; r < RR; r++) {
          const float32x4_t a = vdupq_n_f32(in[size_t(r) * depth + k]);
          acc[r][0] = vfmaq_f32(acc[r][0], a, w0), acc[r][1] = vfmaq_f32(acc[r][1], a, w1);
        }
      }
      for (int r = 0; r < RR; r++) {
        vst1q_f32(reinterpret_cast<float *>(out + size_t(r) * width + c), acc[r][0]);
        vst1q_f32(reinterpret_cast<float *>(out + size_t(r) * width + c + 4), acc[r][1]);
      }
    }
  }
  static constexpr int FMA_ROWS = 8;
#elif defined(__x86_64__) && defined(__GNUC__)
  static constexpr int FMA_ROWS = 6;
  static bool fma_available() {
    static const bool has = __builtin_cpu_supports("fma") && __builtin_cpu_supports("avx2");
    return has;
  }
  // The same on x86 where the CPU has FMA (found at run time): 16 columns of two 8-lane vectors, 6 rows at a time.
  template <int RR>
  __attribute__((target("avx2,fma"))) static void tile_fma(const float *in, const float *w, uint32_t *out, uint32_t depth, uint32_t width) {
    for (uint32_t c = 0; c + 16 <= width; c += 16) {
      __m256 acc[RR][2];
      for (int r = 0; r < RR; r++) acc[r][0] = acc[r][1] = _mm256_setzero_ps();
      for (uint32_t k = 0; k < depth; k++) {
        const __m256 w0 = _mm256_loadu_ps(w + size_t(k) * width + c), w1 = _mm256_loadu_ps(w + size_t(k) * width + c + 8);
        for (int r = 0; r < RR; r++) {
          const __m256 a = _mm256_set1_ps(in[size_t(r) * depth + k]);
          acc[r][0] = _mm256_fmadd_ps(a, w0, acc[r][0]), acc[r][1] = _mm256_fmadd_ps(a, w1, acc[r][1]);
        }
      }
      for (int r = 0; r < RR; r++) {
        _mm256_storeu_ps(reinterpret_cast<float *>(out + size_t(r) * width + c), acc[r][0]);
        _mm256_storeu_ps(reinterpret_cast<float *>(out + size_t(r) * width + c + 8), acc[r][1]);
      }
    }
  }
#else
  static constexpr int FMA_ROWS = 1;
  static bool fma_available() { return false; }
  template <int RR>
  static void tile_fma(const float *, const float *, uint32_t *, uint32_t, uint32_t) { std::abort(); }
#endif
  template <class T>
  static std::vector<T> &scratch(int which) {
    static thread_local std::vector<T> buffers[3];
    return buffers[which];
  }
  template <int N, class K>
  static void rest_rows(size_t left, size_t row, K &kernel) {
    if (left == N) kernel(std::integral_constant<int, N>(), row);
    else if constexpr (N > 1) rest_rows<N - 1>(left, row, kernel);
  }
  // kernel(std::integral_constant<int, n>, first row) for the blocks of RT rows, then for the rest in one block.
  template <int RT, class K>
  static void by_rows(size_t rows, K kernel) {
    size_t row = 0;
    for (; row + RT <= rows; row += RT) kernel(std::integral_constant<int, RT>(), row);
    if (row < rows) rest_rows<RT - 1>(rows - row, row, kernel);
  }
  // A vmatmul's inputs, read from the registers (and the vmatprep's upper half) as the rows of its input vector.
  std::shared_ptr<Batch> make_batch(const Host &host, const Insn &insn, const Array &array, uint64_t rows) const {
    const Values &v = array.values();
    const uint32_t lanes = host.lanes(), width = registers_ * lanes, format = cp::rs1(insn) & FORMAT;
    auto batch = std::make_shared<Batch>();
    batch->width = width, batch->rows = rows, batch->int8 = format == INT8;
    if (format == INT8) {
      batch->in8.assign(rows * width, 0);
      int8_t *bytes = batch->in8.data();
      uint32_t lane = 0;
      std::vector<uint32_t> &t = scratch<uint32_t>(2);
      for (; lane + 4 <= lanes; lane += 4) {
        t.resize(size_t{4} * insn.vl);
        for (uint32_t q = 0; q < 4; q++) for_words(host, insn, lane + q, [&](uint32_t i, uint32_t word) { t[q * insn.vl + i] = word; });
        for (uint32_t i = 0; i < insn.vl; i++)
          for (uint32_t slot = 0; slot < 4; slot++) {
            uint32_t four = 0;
            for (uint32_t q = 0; q < 4; q++) four |= ((t[q * insn.vl + i] >> (8 * slot)) & 0xff) << (8 * q);
            std::memcpy(bytes + (size_t{i} * 4 + slot) * width + lane, &four, 4);
          }
      }
      for (; lane < lanes; lane++)
        for_words(host, insn, lane, [&](uint32_t i, uint32_t word) {
          for (uint32_t slot = 0; slot < 4; slot++) bytes[(size_t{i} * 4 + slot) * width + lane] = static_cast<int8_t>(word >> (8 * slot));
        });
      if (registers_ > 1)
        for (size_t row = 0; row < rows; row++)
          std::memcpy(bytes + row * width + lanes, &v.upper8[INPUTS][row * lanes], lanes);
      return batch;
    }
    batch->in.resize(rows * width);
    float *in = batch->in.data();
    for (uint32_t lane = 0; lane < lanes; lane++) gather(host, insn, lane, in + lane, width, rows);
    if (registers_ > 1)
      for (size_t row = 0; row < rows; row++) std::copy_n(&v.upper[INPUTS][row * lanes], lanes, in + row * width + lanes);
    bool nonfinite;
    scan(in, batch->in.size(), batch->nan, batch->inexact, nonfinite);
    batch->finite = !nonfinite;
    return batch;
  }
  // The sums the pending rows need, by kind: 0 the scalar multiply_add chain (a NaN), 1 fma, 2 the two-rounding tile,
  // 3 int8, 4 the tile with an infinity in the inputs (the full weights, not the compact).
  int kind_of(const Values &v, const Batch &b) const {
    if (b.int8) return 3;
    if (v.active_nan || b.nan) return 0;
    if (v.active_exact && !b.inexact && b.width % 16 == 0 && fma_available()) return 1;
    return b.finite ? 2 : 4;
  }
  // The outputs of every row still pending in the array, with the weights they were read under (a latch flushes before
  // it replaces them). Rows are independent, so all of one kind go through one call, whatever vmatmul they came from.
  void flush(Array &a) const {
    Values &v = a.values();
    if (v.pending.empty()) return;
    std::vector<Batch *> &group = scratch<Batch *>(0);
    std::vector<uint32_t> &out = scratch<uint32_t>(0);
    std::vector<int8_t> &whole = scratch<int8_t>(0);
    std::vector<float> &in = scratch<float>(0);
    for (int kind = 0; kind < 5; kind++) {
      group.clear();
      size_t rows = 0;
      for (const std::shared_ptr<Batch> &b : v.pending)
        if (kind_of(v, *b) == kind) group.push_back(b.get()), rows += b->rows;
      if (group.empty()) continue;
      const uint32_t width = group[0]->width;
      out.resize(rows * width);
      if (kind == 3) {
        whole.resize(rows * width);
        size_t at = 0;
        for (Batch *b : group) std::copy(b->in8.begin(), b->in8.end(), whole.begin() + at * width), at += b->rows;
        sums_int8(v, whole.data(), rows, width, out.data());
      } else {
        in.resize(rows * width);
        size_t at = 0;
        for (Batch *b : group) std::copy(b->in.begin(), b->in.end(), in.begin() + at * width), at += b->rows;
        sums(v, kind, in.data(), rows, width, out.data());
      }
      size_t at = 0;
      for (Batch *b : group) {
        b->out.assign(out.begin() + at * width, out.begin() + (at + b->rows) * width);
        at += b->rows, b->done = true;
        std::vector<float>().swap(b->in), std::vector<int8_t>().swap(b->in8);
      }
    }
    v.pending.clear();
  }
  // The outputs of `rows` rows of floats, [row * width + column], a single each, of one kind (kind_of); kinds 1 and 2
  // run on the compact weights when the latch made them (the kept depths' inputs, the kept columns' sums, +0 elsewhere).
  static void sums(const Values &v, int kind, const float *in, size_t rows, uint32_t width, uint32_t *out) {
    const float *w = v.active.data();
    if (kind == 0) {
      for (size_t row = 0; row < rows; row++)
        for (uint32_t column = 0; column < width; column++) {
          float sum = 0;
          for (uint32_t k = 0; k < width; k++) sum = multiply_add(sum, in[row * width + k], w[size_t(k) * width + column]);
          std::memcpy(&out[row * width + column], &sum, sizeof sum);
        }
      return;
    }
    const bool compact = v.compact && kind != 4;
    uint32_t depth = width, columns = width;
    uint32_t *dst = out;
    if (compact) {
      w = v.packed.data(), depth = v.kept_depths, columns = v.padded_columns;
      std::vector<float> &gathered = scratch<float>(1);
      gathered.resize(rows * depth);
      for (size_t row = 0; row < rows; row++)
        for (uint32_t k = 0; k < depth; k++) gathered[row * depth + k] = in[row * width + v.depths[k]];
      in = gathered.data();
      std::vector<uint32_t> &sums = scratch<uint32_t>(1);
      sums.resize(rows * columns), dst = sums.data();
    }
    if (kind == 1) by_rows<FMA_ROWS>(rows, [&](auto n, size_t row) { tile_fma<decltype(n)::value>(in + row * depth, w, dst + row * columns, depth, columns); });
    else by_rows<4>(rows, [&](auto n, size_t row) { tile<decltype(n)::value>(in + row * depth, w, dst + row * columns, depth, columns); });
    if (compact) scatter(v, dst, rows, width, out);
  }
  // The compact sums, [row * padded columns + j], at their columns in the rows of `out`; the other columns are +0.
  static void scatter(const Values &v, const uint32_t *compact, size_t rows, uint32_t width, uint32_t *out) {
    std::memset(out, 0, rows * width * sizeof *out);
    for (size_t row = 0; row < rows; row++)
      for (uint32_t j = 0; j < v.kept_columns; j++) out[row * width + v.columns[j]] = compact[row * v.padded_columns + j];
  }
  // The same for int8 inputs: an int32 each, the sum wrapping as an int32 accumulator does.
  static void sums_int8(const Values &v, const int8_t *whole, size_t rows, uint32_t width, uint32_t *out) {
    const bool compact = v.compact;
    const uint32_t depth = compact ? v.depths.size() : width, columns = compact ? v.padded_columns : width;
    uint32_t *dst = out;
    if (compact) {
      std::vector<uint32_t> &sums = scratch<uint32_t>(1);
      sums.resize(rows * columns), dst = sums.data();
    }
    if (!v.active_dot.empty()) {
      const int8_t *x = whole;
      if (compact) {
        std::vector<int8_t> &gathered = scratch<int8_t>(1);
        gathered.resize(rows * depth);
        for (size_t row = 0; row < rows; row++) {
          const int8_t *from = whole + row * width;
          int8_t *to = gathered.data() + row * depth;
          if (v.whole_groups)
            for (size_t g = 0; g < depth; g += 4) std::memcpy(to + g, from + v.depths[g], 4);
          else
            for (size_t k = 0; k < depth; k++) to[k] = from[v.depths[k]];
        }
        x = gathered.data();
      }
      tile_dot_rows(x, compact ? v.packed_dot.data() : v.active_dot.data(), dst, depth, columns, rows);
    } else {
      std::vector<int32_t> &unpacked = scratch<int32_t>(2);
      unpacked.resize(rows * depth);
      for (size_t row = 0; row < rows; row++)
        for (uint32_t k = 0; k < depth; k++) unpacked[row * depth + k] = whole[row * width + (compact ? v.depths[k] : k)];
      const int32_t *w = compact ? v.packed_i32.data() : v.active_i32.data();
      by_rows<4>(rows, [&](auto n, size_t row) { tile_int8<decltype(n)::value>(unpacked.data() + row * depth, w, dst + row * columns, depth, columns); });
    }
    if (compact) scatter(v, dst, rows, width, out);
  }

  static constexpr const char *LANES_KEY = "vpu_num_lanes";
  static constexpr const char *QUEUE_KEY = "tpu_mxu_queue_entries";
  static constexpr const char *DELAY_KEY = "tpu_mxu_delay_cycles";
  static constexpr const char *ARRAYS_KEY = "tpu_mxu_units";
  static constexpr const char *BOUND_KEY = "tpu_mxu_bound_to_lanes";
  static constexpr const char *REGISTERS_KEY = "tpu_mxu_registers";
  static constexpr const char *SLOTS_KEY = "tpu_mxu_issue_slots";
  static constexpr const char *WORD_KEY = "tpu_mxu_word_a_cycle";
  static constexpr const char *INT8_MACS_KEY = "tpu_mxu_int8_macs_per_pe";

  Port entry_{*this, "input", std::max<uint32_t>(Shape::WORD_A_CYCLE ? LINE_ROWS : 1,
                                                 counted_rows(Shape::WORD_A_CYCLE) * Shape::INT8_MACS)};
  Counter rows_{*this, "rows", counted_rows(Shape::WORD_A_CYCLE)};
  Counter rows_in_flight_{*this, "rows_in_flight"};
  Counter active_cycles_{*this, "active_cycles"};
  Port issue_{*this, "issue", Shape::SLOTS};
  std::optional<Array> arrays_[MAX_ARRAYS];
  Port pop_{*this, "pop", 256};
  uint32_t registers_ = Shape::REGISTERS;
  bool word_a_cycle_ = Shape::WORD_A_CYCLE;
  uint32_t int8_macs_ = Shape::INT8_MACS;
  size_t units_ = 1;
};

}

#endif
