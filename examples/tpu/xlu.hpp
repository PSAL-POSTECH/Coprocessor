// A TPU's cross-lane unit, a black box: a push's elements wait in its input queue, then pass the
// stages (tpu_xlu_bytes_per_cycle bytes a cycle, a fold's tpu_xlu_fold_elements_per_cycle elements of its width)
// into its buffer.
// A tile closes at a push that says it is the last (rd[4]), or at the first pop after pushes; a
// closed tile's result is made (moved, exchanged or folded) once all its elements are in the buffer
// and the output queue has room for it, and leaves the output line into the output queue, where
// pops take it. So a closed tile's result can wait while the next tile is pushed. The first push
// after a pop forgets what that pop's result has left, unless the result is a move's. A pop asking
// more slots than its result has left is a fault, as is one whose pattern cannot walk its tile.
//
// A machine may hold several of these, each its own unit: constructed with a unit number u, it
// takes only the pushes whose rd[3:0] is u, the pops whose rs2 is u, the xlu_push_reduce whose
// field's [3] is u (units 0 and 1; its rd is a register, so the field's [4] closes its tile, as the
// v6e folds on xlu0 and xlu1), and unit 0 alone xlu_set_pattern, whose form has no field for it;
// constructed with none, it takes every push and pop, as before units were numbered. A numbered unit
// starts elements down another stage line the cycles its tpu_xlu<u>_conflict_cycles states for the two
// lines after the last ones entered; unstated, and on the only unit, once the other lines are empty. Numbered
// ones are the model's two XLUs, and refuse at configure a machine whose tpu_xlu_units is not 2.
// The pattern entries are counted on both hosts, so the fault (exit INVALID_XLU_PATTERN) comes on
// gem5 too, where the pop waited for good before. Every latency, queue and rate is the machine
// description's: a key it leaves out is refused at configure.
#ifndef TPU_XLU_HPP
#define TPU_XLU_HPP

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cstring>
#include <deque>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../required.hpp"
#include "machine.hpp"
#include "values.hpp"

namespace tpu {

// The v6e's vmax.f32, as MLIR's arith.maximumf: a NaN on either side is the result, and -0 is
// below +0.
inline float maximum(float a, float b) {
  if (std::isnan(a) || std::isnan(b)) {
    return std::numeric_limits<float>::quiet_NaN();
  }
  if (a == b) {
    return std::signbit(a) ? b : a;
  }
  return a > b ? a : b;
}

// vmin.f32 the same way, as arith.minimumf: a NaN on either side is the result, and -0 is below
// +0.
inline float minimum(float a, float b) {
  if (std::isnan(a) || std::isnan(b)) {
    return std::numeric_limits<float>::quiet_NaN();
  }
  if (a == b) {
    return std::signbit(a) ? a : b;
  }
  return a < b ? a : b;
}

// insns() in order, only the head working. box_: the open tile (pushed since it last closed);
// closed_: closed tiles whose results are not made yet, oldest first; pending_: closed results no
// pop has started yet, oldest first; left_: the slots of the result the pops are taking that no pop
// has taken; keep_: whether a push keeps them (a move's); skip_: forgotten slots still to come out
// of the output line; line_slots_: slots in the output line; pop_: the head pop once started;
// pattern_: the set pattern (values, functional only) and pattern_width_ its width; staged_: the
// elements in the stages.
class Xlu : public cp::Unit {
  using Insn     = cp::Insn;
  using Cycle    = cp::Cycle;
  using Tile     = std::vector<std::vector<uint32_t>>;
  using Elements = std::vector<uint32_t>;
  using Column   = std::vector<std::optional<uint32_t>>;

  // The stage lines: a fold's, a move's, an exchange's of 32-bit and of 16-bit elements.
  enum Line : uint32_t { FOLDS = 0, MOVES = 1, EXCHANGES = 2, EXCHANGES_16 = 3, LINES = 4 };

  struct Element {
    uint32_t group;
    Line     line;
    uint32_t bits;
    Elements lanes;
  };

  // The elements that enter a line together; seq: the groups entered before it.
  struct Group {
    uint32_t              count;
    uint64_t              seq;
    std::vector<Elements> elements;
  };

  struct Result {
    uint64_t            count;
    std::vector<Column> slots;
  };

  struct Box {
    uint32_t operation      = 0;
    uint32_t fold           = 0;
    uint32_t fold_bits      = 0;
    bool     moves          = false;
    uint64_t elements       = 0;
    uint64_t before_entries = 0;
    uint64_t after_entries  = 0;
    Tile     before;
    Tile     after;
  };

  struct Closed {
    Box      box;
    uint64_t out;
    uint64_t seq;
  };

  struct Pending {
    uint64_t out;
    uint64_t seq;
    bool     keep;
  };

  // short_: asked more than its result has left (a fault once that result is out); seq: the result
  // it took first.
  struct Pop {
    bool     started = false;
    bool     short_  = false;
    uint64_t taken   = 0;
    uint64_t left    = 0;
    uint64_t seq     = 0;
  };

 public:
  static constexpr uint32_t FORM = 0xFE00707F;

  static constexpr cp::Encoding XLU_PUSH{0x2E00305B, FORM, "xlu_push"};
  static constexpr cp::Encoding XLU_SET_PATTERN{0xAE00305B, FORM, "xlu_set_pattern"};
  static constexpr cp::Encoding XLU_PUSH_REDUCE{0xAA00305B, FORM, "xlu_push_reduce"};
  static constexpr cp::Encoding XLU_POP{0x0400305B, FORM, "xlu_pop"};

  static constexpr uint32_t UNITS = 2;

  // `name` is the component as its statistics report it; the model that holds the component says
  // it. `unit`: the unit's number on a machine of several (see above); -1, the only unit, taking
  // every push and pop.
  Xlu(cp::Model &model, const char *name, int unit = -1) : cp::Unit(model, name), unit_(unit) {
    if (unit >= static_cast<int>(UNITS)) {
      throw std::invalid_argument("tpu::Xlu: a unit number of 0 or 1");
    }
    if (unit < 0) {
      for (const cp::Encoding &e : {XLU_PUSH, XLU_SET_PATTERN, XLU_PUSH_REDUCE, XLU_POP}) {
        register_insn(e);
      }
      return;
    }
    static constexpr const char *PUSHES[UNITS] = {"xlu_push", "xlu1_push"};
    static constexpr const char *POPS[UNITS] = {"xlu_pop", "xlu1_pop"};
    const uint32_t u = static_cast<uint32_t>(unit);
    register_insn({XLU_PUSH.match | u << 7, XLU_PUSH.mask | UNIT_RD, PUSHES[u]});
    register_insn({XLU_POP.match | u << 20, XLU_POP.mask | UNIT_RS2, POPS[u]});
    static constexpr const char *FOLDS_OF[UNITS] = {"xlu_push_reduce", "xlu1_push_reduce"};
    register_insn({XLU_PUSH_REDUCE.match | u << FOLD_UNIT_BIT,
                   XLU_PUSH_REDUCE.mask | 1u << FOLD_UNIT_BIT, FOLDS_OF[u]});
    if (u == 0) {
      register_insn(XLU_SET_PATTERN);
    }
  }

  void configure(const cp::Params &config) override {
    using examples::required;
    const uint64_t latency =
        required(config, LATENCY_KEY, "the cycles a fold's tile takes through the stages");
    const uint64_t move_latency =
        required(config, MOVE_LATENCY_KEY, "the cycles a move's tile takes through the stages");
    const uint64_t entries = required(config, QUEUE_KEY, "the elements the input queue holds");
    const uint64_t lanes = required(config, LANES_KEY, "the machine's lanes");
    const uint64_t issue = required(config, ISSUE_KEY, "the instructions the unit starts a cycle");
    const uint64_t exchange_latency =
        required(config, EXCHANGE_LATENCY_KEY,
                 "the cycles an exchange's tile of 32-bit elements takes through the stages");
    const uint64_t exchange16_latency =
        required(config, EXCHANGE16_LATENCY_KEY,
                 "the cycles an exchange's tile of 16-bit elements takes through the stages");
    const uint64_t bytes =
        required(config, BYTES_KEY, "the bytes a cycle into the stages and out to the pops");
    const uint64_t results = required(config, RESULT_KEY, "the slots the output queue holds");

    if (latency < 1 || latency > UINT32_MAX) {
      throw cp::ParamError(LATENCY_KEY, config.get(LATENCY_KEY),
                           "is not a latency the unit can have");
    }
    if (move_latency < 1 || move_latency > UINT32_MAX) {
      throw cp::ParamError(MOVE_LATENCY_KEY, config.get(MOVE_LATENCY_KEY),
                           "is not a latency the unit can have");
    }
    if (entries < 1 || entries > UINT32_MAX) {
      throw cp::ParamError(QUEUE_KEY, config.get(QUEUE_KEY), "is not a queue size");
    }
    if (lanes < 1) {
      throw cp::ParamError(LANES_KEY, config.get(LANES_KEY),
                           "is not a lane count the unit can have");
    }
    if (lanes > MAX_SLOTS) {
      throw cp::ParamError(
          LANES_KEY, config.get(LANES_KEY),
          "is more than 65535 lanes: an exchange's result of that many slots does not fit one "
          "entry");
    }
    if (unit_ >= 0 && required(config, COUNT_KEY, "the machine states its XLUs") != UNITS) {
      throw cp::ParamError(COUNT_KEY, config.get(COUNT_KEY),
                           "is not 2: the model holds two XLUs");
    }
    if (issue < 1 || issue > UINT32_MAX) {
      throw cp::ParamError(ISSUE_KEY, config.get(ISSUE_KEY), "is not an issue rate");
    }
    if (exchange_latency < 1 || exchange_latency > UINT32_MAX) {
      throw cp::ParamError(EXCHANGE_LATENCY_KEY, config.get(EXCHANGE_LATENCY_KEY),
                           "is not a latency the unit can have");
    }
    if (exchange16_latency < 1 || exchange16_latency > UINT32_MAX) {
      throw cp::ParamError(EXCHANGE16_LATENCY_KEY, config.get(EXCHANGE16_LATENCY_KEY),
                           "is not a latency the unit can have");
    }
    if (results < lanes || results > MAX_SLOTS) {
      throw cp::ParamError(RESULT_KEY, config.get(RESULT_KEY),
                           "is not between vpu_num_lanes (an exchange's result) and 65535 slots");
    }
    if (bytes < lanes * 4) {
      throw cp::ParamError(BYTES_KEY, config.get(BYTES_KEY),
                           "is less than one 32-bit element a cycle (vpu_num_lanes x 4 bytes)");
    }

    issue_.set_width(issue);
    insns().configure(2 * issue, issue);
    input_.configure(entries);
    buffer_.configure(MAX_SLOTS);
    output_.configure(results);
    stages_.configure(latency, 1);
    moves_.configure(move_latency, 1);
    exchanges_.configure(exchange_latency, 1);
    exchanges16_.configure(exchange16_latency, 1);
    pipeline_.configure(1, 1);
    lanes_ = lanes;
    bytes_ = bytes;
    fold_rate_[0] = fold_rate(config, FOLD_F32_KEY, 32);
    fold_rate_[1] = fold_rate(config, FOLD_BF16_KEY, 16);
    configure_conflicts(config);
    bytes_in_.set_capacity(bytes);
  }

  void reset() override {
    box_ = {};
    pop_ = {};
    pattern_.clear();
    closed_.clear();
    pending_.clear();
    pattern_width_ = 0;
    left_          = 0;
    staged_        = 0;
    skip_          = 0;
    seq_           = 0;
    line_slots_    = 0;
    keep_          = false;
    entered_       = 0;
    left_lines_    = 0;
    last_line_     = LINES;
    last_entry_    = 0;
  }

  // The output line's result into the output queue (less what a push forgot of it), finished
  // elements into the buffer, the input queue's head into its stages, the oldest closed tile's
  // result made when it can be, then the instructions at the head of insns(), at most
  // tpu_xlu_issue_width starting.
  void cycle() override {
    out_bytes_ = 0;
    if (pipeline_.length()) {
      Result r = pipeline_.pop();
      line_slots_ -= r.count;
      for (uint64_t k = 0; k < r.count; k++) {
        if (!output_.push(k < r.slots.size() ? std::move(r.slots[k]) : Column{})) {
          std::abort();
        }
      }
    }
    while (skip_ && output_.length()) {
      output_.pop();
      skip_--;
    }

    cp::Pipeline<Group> *lines[LINES] = {&stages_, &moves_, &exchanges_, &exchanges16_};
    // The buffer keeps the elements in the order they were pushed: a finished group behind one still in
    // another line stops its own.
    for (bool out = true; out;) {
      out = false;
      for (cp::Pipeline<Group> *line : lines) {
        if (!line->length() || line->front().seq != left_lines_) {
          continue;
        }
        Group g = line->pop();
        out = true;
        left_lines_++;
        staged_ -= g.count;
        for (uint32_t k = 0; k < g.count; k++) {
          if (!buffer_.push(k < g.elements.size() ? std::move(g.elements[k]) : Elements{})) {
            std::abort();
          }
        }
      }
    }

    if (input_.length()) {
      const Element &head = input_.front();
      cp::Pipeline<Group> &line = *lines[head.line];
      if (clear_for(head.line, lines) && line.available()) {
        Group g{head.group, entered_++, {}};
        last_line_ = head.line;
        last_entry_ = now();
        bytes_in_.add(g.count * element_bytes(head.bits));
        for (uint32_t k = 0; k < g.count; k++) {
          g.elements.push_back(input_.pop().lanes);
        }
        staged_ += g.count;
        if (!line.push(std::move(g))) {
          std::abort();
        }
      }
    }

    make();
    while (insns().length() && issue_head(insns().front())) {
      insns().pop();
    }
    elements_in_flight_.add(staged_);
  }

  // What the cp_trace line adds to an issue: the input queue and the buffer the stages leave into.
  void trace_queues(const cp::Insn &) const override {
    std::printf(", input queue %u, output queue %u",
                static_cast<uint32_t>(input_.size()),
                static_cast<uint32_t>(buffer_.size()));
  }

 private:
  enum Shuffle : uint32_t { BYPASS = 0, REPLICATE = 1, ARBITRARY = 2, LOAD = 3 };
  enum Fold : uint32_t {
    FOLD_MAX    = 0,
    FOLD_SUM    = 1,
    FOLD_MIN    = 2,
    FOLD_ARGMAX = 3,
    FOLD_ARGMIN = 4
  };

  static constexpr uint32_t EXCHANGE = 4;
  static constexpr int INVALID_XLU_PATTERN = 201;
  static constexpr uint32_t UNIT_RD = 0xF << 7;
  static constexpr uint32_t UNIT_RS2 = 0x1F << 20;
  static constexpr uint32_t LAST_RD = 0x10;
  // xlu_push_reduce's field (19:15): [2:0] the fold, [3] its unit (0 or 1), [4] it closes its tile.
  static constexpr uint32_t FOLD_KIND = 0x7, FOLD_LAST = 0x10, FOLD_UNIT_BIT = 18;

  static bool is(const Insn &in, const cp::Encoding &e) { return (in.bits & e.mask) == e.match; }

  // Field 19:15 of a push: [4:3] shuffle before, [2] exchange, [1:0] shuffle after; [4:3] 3 loads
  // the after's pattern.
  static bool loads(const Insn &in) { return is(in, XLU_PUSH) && cp::rs1(in) >> 3 == LOAD; }

  // A push that closes its tile: rd[4] of xlu_push, or the field's [4] of xlu_push_reduce (whose rd
  // is a register); a tile no push closes closes at a pop.
  static bool last(const Insn &in) {
    return (is(in, XLU_PUSH) && cp::rd(in) & LAST_RD) ||
           (is(in, XLU_PUSH_REDUCE) && cp::rs1(in) & FOLD_LAST);
  }

  uint64_t slots(const Box &box) const {
    return !box.elements ? 0 : !box.fold && box.operation & EXCHANGE ? lanes_ : box.elements;
  }

  // The bytes of an element of `bits`-bit values, one a lane; an element width of 0 is read as 32.
  uint64_t element_bytes(uint32_t bits) const { return lanes_ * (bits ? bits : 32) / 8; }

  // Elements a cycle of `bits`-bit elements: through the stages, and out to the pops.
  uint64_t rate(uint32_t bits) const { return bytes_ / element_bytes(bits); }

  // Elements a cycle of a fold of `bits`-bit values into the stages.
  uint64_t fold_rate(const cp::Params &config, const char *key, uint32_t bits) const {
    const uint64_t value = examples::required(config, key, "the elements of a fold that enter the stages a cycle");
    if (value < 1 || value > rate(bits)) {
      throw cp::ParamError(key, config.get(key),
                           "is not between 1 and the elements tpu_xlu_bytes_per_cycle carries a cycle");
    }
    return value;
  }

  // conflict_: a machine that states one pair of lines of the unit states them all.
  void configure_conflicts(const cp::Params &config) {
    conflicts_ = false;
    if (unit_ < 0) {
      return;
    }
    const auto key = [this](uint32_t from, uint32_t to) {
      return "tpu_xlu" + std::to_string(unit_) + "_conflict_cycles." + LINE_NAMES[from] + "_" + LINE_NAMES[to];
    };
    for (uint32_t pair = 0; pair < LINES * LINES; pair++) {
      const uint32_t from = pair / LINES, to = pair % LINES;
      conflicts_ = conflicts_ || (from != to && config.get(key(from, to).c_str()));
    }
    for (uint32_t pair = 0; conflicts_ && pair < LINES * LINES; pair++) {
      const uint32_t from = pair / LINES, to = pair % LINES;
      conflict_[from][to] =
          from == to ? 0
                     : examples::required(config, key(from, to).c_str(),
                                          "the cycles from the last elements into one line to the first into another");
    }
  }

  // Whether elements may enter `line` now, as far as the others go.
  bool clear_for(Line line, cp::Pipeline<Group> *const (&lines)[LINES]) {
    if (last_line_ == line || last_line_ == LINES) {
      return true;
    }
    if (conflicts_) {
      if (now() - last_entry_ >= conflict_[last_line_][line]) {
        return true;
      }
      moved();
      return false;
    }
    for (uint32_t k = 0; k < LINES; k++) {
      if (k != line && !lines[k]->idle()) {
        return false;
      }
    }
    return true;
  }

  // One step of the head; true when it leaves: completed, or faulted for a field the unit has no
  // form of. A started pop needs no issue slot; everything else starts and ends now.
  bool issue_head(const Insn &in) {
    if (const std::string why = check_fields(in); !why.empty()) {
      fail(in, why);
      return true;
    }
    if (is(in, XLU_POP)) {
      return pop(in);
    }
    if (!issue_.available()) {
      return false;
    }
    if (is(in, XLU_SET_PATTERN)) {
      if (!issue_.utilize(1)) {
        return false;
      }
      set_pattern(in);
      complete(in);
      return true;
    }
    return push(in);
  }

  // Why the unit has no form of the instruction's fields, or "".
  std::string check_fields(const Insn &in) const {
    const uint32_t field = is(in, XLU_PUSH_REDUCE) ? cp::rs1(in) & FOLD_KIND : cp::rs1(in);
    const uint32_t bits = in.sew_bits;
    if (bits > 32) {
      return message("xlu: elements of %u bits; the unit takes 8, 16 and 32", bits);
    }
    if (is(in, XLU_SET_PATTERN) && bits != 32) {
      return message("xlu set_pattern: lane numbers are words of 32 bits, not of %u", bits);
    }
    if (!is(in, XLU_PUSH_REDUCE)) {
      return "";
    }
    if (field > FOLD_ARGMIN) {
      return message(
          "xlu push_reduce: fold %u, which is none of max (0), sum (1), min (2), argmax (3), "
          "argmin (4)",
          field);
    }
    if (bits != 32 && !(bits == 16 && (field == FOLD_MAX || field == FOLD_MIN || field == FOLD_SUM))) {
      return message(
          "xlu push_reduce: fold %u of %u-bit elements; every fold takes f32, max, min and "
          "sum also bf16",
          field, bits);
    }
    return "";
  }

  // Why a push never fits the tile, or "": of another kind or width, or past the 65535 elements
  // one result holds.
  std::string check_fit(const Insn &in) const {
    const bool fold = is(in, XLU_PUSH_REDUCE);
    const uint32_t kind = fold ? (cp::rs1(in) & FOLD_KIND) + 1 : 0;
    if (box_.elements && (box_.fold != kind || (fold && box_.fold_bits != in.sew_bits))) {
      return message(
          "xlu push: a tile of one kind takes a push of another (fold %u, or another width)", kind);
    }
    if (box_.elements + in.vl > MAX_SLOTS) {
      return message("xlu push: %llu elements held, and a result holds at most 65535; a pop must "
                     "take them first",
                     static_cast<unsigned long long>(box_.elements));
    }
    return "";
  }

  // vl elements into the input queue once it has room, element i taking set pattern entry i mod its
  // width; xlu_push_reduce: a fold of the field (0 max, 1 sum, 2 min, 3 argmax, 4 argmin; f32, or
  // bf16 for max and min). A push that never fits the tile is a fault.
  bool push(const Insn &in) {
    const uint32_t field = cp::rs1(in);
    const bool fold = is(in, XLU_PUSH_REDUCE);
    if (loads(in)) {
      if (!issue_.utilize(1)) {
        return false;
      }
      box_.after_entries += in.vl;
      if (functional()) {
        const cp::ExecContext &ctx = this->ctx();
        Tile &pattern = sized(box_.after, ctx);
        for (uint32_t lane = 0; lane < ctx.num_lanes(); lane++) {
          const uint32_t *words = ctx.vreg<uint32_t>(lane, cp::rs2(in));
          pattern[lane].insert(pattern[lane].end(), words, words + in.vl);
        }
      }
      complete(in);
      return true;
    }

    if (const std::string why = check_fit(in); !why.empty()) {
      fail(in, why);
      return true;
    }
    if (input_.available() < in.vl || !issue_.utilize(1)) {
      return false;
    }
    if (left_ && !keep_) {
      while (left_ && output_.length()) {
        output_.pop();
        left_--;
      }
      skip_ += left_;
      left_ = 0;
    }
    if (!box_.elements) {
      box_.moves = !fold && !(field & EXCHANGE);
    }
    if (fold) {
      box_.fold = (field & FOLD_KIND) + 1;
      box_.fold_bits = in.sew_bits;
    } else {
      box_.operation = field;
      box_.fold = 0;
    }
    box_.elements += in.vl;
    if (!fold && pattern_width_) {
      box_.before_entries += in.vl;
    }
    if (functional()) {
      const cp::ExecContext &ctx = this->ctx();
      if (!fold && !pattern_.empty() && !pattern_[0].empty()) {
        Tile &before = sized(box_.before, ctx);
        for (uint32_t lane = 0; lane < ctx.num_lanes(); lane++) {
          for (uint32_t i = 0; i < in.vl; i++) {
            before[lane].push_back(pattern_[lane][i % pattern_[lane].size()]);
          }
        }
      }
    }

    const uint32_t group = static_cast<uint32_t>(std::gcd<uint64_t>(
        in.vl, fold ? fold_rate_[in.sew_bits == 16 ? 1 : 0] : rate(in.sew_bits)));
    const Line line =
        box_.moves ? MOVES : fold ? FOLDS : in.sew_bits == 16 ? EXCHANGES_16 : EXCHANGES;
    std::vector<Elements> columns;
    if (functional()) {
      const cp::ExecContext &ctx = this->ctx();
      columns = elements(ctx, in);
    }
    for (uint32_t i = 0; i < in.vl; i++) {
      Element e{group, line, in.sew_bits, {}};
      if (functional()) {
        e.lanes = std::move(columns[i]);
      }
      if (!input_.push(std::move(e))) {
        std::abort();
      }
    }
    if (last(in)) {
      if (const std::string why = close(); !why.empty()) {
        fail(in, why, why_code_);
        return true;
      }
    }
    complete(in);
    return true;
  }

  // The open tile closed: its result queued to be made once its elements are in. Why it cannot be,
  // or "": a pattern that cannot walk it, or a result larger than the output queue
  // (tpu_xlu_output_entries) ever holds.
  std::string close() {
    const uint64_t out = slots(box_);
    why_code_ = 1;
    if (box_.elements && !box_.fold) {
      if (const std::string why = check_pattern(box_, box_.elements, out); !why.empty()) {
        why_code_ = INVALID_XLU_PATTERN;
        return why;
      }
    }
    if (out > output_.capacity()) {
      return message("xlu: a result of %llu slots, and the output queue holds %llu "
                     "(tpu_xlu_output_entries)",
                     static_cast<unsigned long long>(out),
                     static_cast<unsigned long long>(output_.capacity()));
    }
    if (box_.elements) {
      pending_.push_back({out, ++seq_, !box_.fold && !(box_.operation & EXCHANGE)});
      closed_.push_back({std::move(box_), out, seq_});
    }
    box_ = {};
    return "";
  }

  // The oldest closed tile's result into the output line, once all its elements are in the buffer
  // and the output queue has room for all its slots.
  void make() {
    if (closed_.empty() || !pipeline_.available()) {
      return;
    }
    Closed &c = closed_.front();
    if (buffer_.length() < c.box.elements ||
        output_.size() + line_slots_ + c.out > output_.capacity()) {
      return;
    }
    std::vector<Elements> tile;
    for (uint64_t k = 0; k < c.box.elements; k++) {
      tile.push_back(buffer_.pop());
    }
    Result r{c.out, {}};
    if (functional()) {
      const cp::ExecContext &ctx = this->ctx();
      r.slots = transform(ctx, c.box, tile, c.out);
    }
    line_slots_ += c.out;
    if (!pipeline_.push(std::move(r))) {
      std::abort();
    }
    closed_.pop_front();
  }

  // The before's pattern, as the v6e's vset.pattern.permute: rs2's vl words in each lane, a lane
  // number per element, kept until the next set; each push after it takes it, so a set between
  // pushes of one tile changes the later ones.
  void set_pattern(const Insn &in) {
    pattern_width_ = in.vl;
    if (functional()) {
      const cp::ExecContext &ctx = this->ctx();
      pattern_.assign(ctx.num_lanes(), {});
      for (uint32_t lane = 0; lane < ctx.num_lanes(); lane++) {
        const uint32_t *words = ctx.vreg<uint32_t>(lane, cp::rs2(in));
        pattern_[lane].insert(pattern_[lane].end(), words, words + in.vl);
      }
    }
  }

  // vl slots of the output queue, slot i to element i of vd, taken from the result the pops are on,
  // or, when it has none left, from the oldest closed result (a first pop: with none closed, it
  // closes the open tile). It waits for its slots in the output queue; the pops of a cycle together
  // take at most tpu_xlu_bytes_per_cycle bytes. One asking more slots than its result has left is a
  // fault, as is a first pop whose pattern cannot walk the tile it closes.
  bool pop(const Insn &in) {
    if (!pop_.started) {
      if (!issue_.available()) {
        return false;
      }
      if (!left_ && pending_.empty() && box_.elements) {
        if (const std::string why = close(); !why.empty()) {
          fail(in, why, why_code_);
          return true;
        }
      }
      const bool first = !left_ && !pending_.empty();
      const uint64_t left = first ? pending_.front().out : left_;
      if (!issue_.utilize(1)) {
        return false;
      }
      pop_ = {true, left < in.vl, 0, left, first ? pending_.front().seq : 0};
      if (first) {
        keep_ = pending_.front().keep;
        pending_.pop_front();
      }
      left_ = left > in.vl ? left - in.vl : 0;
      make();
    }

    // A pop asking more than its result has left faults once that result is all out of the output
    // line.
    if (pop_.short_) {
      const bool made = closed_.empty() || closed_.front().seq > pop_.seq;
      if (!made || !pipeline_.idle()) {
        return false;
      }
      fail(in, message("xlu pop: %u elements asked, %llu left", in.vl,
                       static_cast<unsigned long long>(pop_.left)));
      pop_ = {};
      return true;
    }

    // The unit's output rate is shared by the pops of a cycle: what one took, the next cannot.
    const uint64_t element = element_bytes(in.sew_bits);
    const uint64_t most = (bytes_ - std::min(bytes_, out_bytes_)) / element;
    const uint64_t take = std::min<uint64_t>({most, in.vl - pop_.taken, output_.length()});
    if (skip_ || (!take && pop_.taken < in.vl)) {
      return false;
    }
    out_bytes_ += take * element;
    for (uint64_t j = 0; j < take; j++) {
      const Column slot = output_.pop();
      const uint32_t i = static_cast<uint32_t>(pop_.taken + j);
      if (!functional()) {
        continue;
      }
      const cp::ExecContext &ctx = this->ctx();
      for (uint32_t lane = 0; lane < ctx.num_lanes() && lane < slot.size(); lane++) {
        if (!slot[lane]) {
          continue;
        }
        switch (in.sew_bits) {
          case 8:
            ctx.vreg_mut<uint8_t>(lane, cp::rd(in))[i] = static_cast<uint8_t>(*slot[lane]);
            break;
          case 16:
            ctx.vreg_mut<uint16_t>(lane, cp::rd(in))[i] = static_cast<uint16_t>(*slot[lane]);
            break;
          default: ctx.vreg_mut<uint32_t>(lane, cp::rd(in))[i] = *slot[lane]; break;
        }
      }
    }
    pop_.taken += take;
    if (pop_.taken < in.vl) {
      return false;
    }
    pop_ = {};
    complete(in);
    return true;
  }

  static Tile &sized(Tile &tile, const cp::ExecContext &ctx) {
    if (tile.size() != ctx.num_lanes()) {
      tile.assign(ctx.num_lanes(), {});
    }
    return tile;
  }

  // Elements 0 .. vl - 1 of rs2 in every lane, at the push's width: [i][lane].
  static std::vector<Elements> elements(const cp::ExecContext &ctx, const Insn &insn) {
    std::vector<Elements> columns(insn.vl, Elements(ctx.num_lanes()));
    const uint32_t reg = cp::rs2(insn);
    for (uint32_t lane = 0; lane < ctx.num_lanes(); lane++) {
      switch (insn.sew_bits) {
        case 8: {
          const uint8_t *p = ctx.vreg<uint8_t>(lane, reg);
          for (uint32_t i = 0; i < insn.vl; i++) columns[i][lane] = p[i];
          break;
        }
        case 16: {
          const uint16_t *p = ctx.vreg<uint16_t>(lane, reg);
          for (uint32_t i = 0; i < insn.vl; i++) columns[i][lane] = p[i];
          break;
        }
        case 32: {
          const uint32_t *p = ctx.vreg<uint32_t>(lane, reg);
          for (uint32_t i = 0; i < insn.vl; i++) columns[i][lane] = p[i];
          break;
        }
        default: break;
      }
    }
    return columns;
  }

  // The tile shuffled, exchanged and shuffled by the last push's operation (both patterns taken),
  // or folded over the lanes in order (argmax / argmin: the first lane holding it, NaN above and
  // below all), as the result's `out` slots.
  std::vector<Column> transform(const cp::ExecContext &ctx, Box &box,
                                const std::vector<Elements> &elements, uint64_t out) {
    const uint32_t lanes = ctx.num_lanes();
    const uint32_t operation = box.operation;
    std::vector<Column> result;
    Tile tile(lanes);
    for (const Elements &slot : elements) {
      for (uint32_t lane = 0; lane < lanes; lane++) {
        tile[lane].push_back(slot[lane]);
      }
    }

    if (box.fold) {
      const uint32_t kind = box.fold - 1;
      const bool bf16 = box.fold_bits == 16;
      for (uint64_t k = 0; k < out; k++) {
        float acc = 0.0f;
        uint32_t at = 0;
        for (uint32_t lane = 0; lane < lanes; lane++) {
          float x;
          const uint32_t raw = bf16 ? tile[lane][k] << 16 : tile[lane][k];
          std::memcpy(&x, &raw, sizeof x);
          if (!lane) {
            acc = x;
            continue;
          }
          switch (kind) {
            case FOLD_MAX: acc = maximum(acc, x); break;
            case FOLD_MIN: acc = minimum(acc, x); break;
            case FOLD_SUM: acc = acc + x; break;
            default:
              if (!std::isnan(acc) &&
                  (std::isnan(x) || (kind == FOLD_ARGMAX ? x > acc : x < acc))) {
                acc = x;
                at = lane;
              }
          }
        }
        uint32_t bits;
        std::memcpy(&bits, &acc, sizeof bits);
        result.emplace_back(lanes, kind >= FOLD_ARGMAX ? at : bf16 ? float_to_bf16(acc) : bits);
      }
      return result;
    }

    Tile got = shuffle(operation >> 3, tile, sized(box.before, ctx));
    if (operation & EXCHANGE) {
      got = cross(got, tile[0].size());
    }
    got = shuffle(operation & 3, got, sized(box.after, ctx));
    box.before.clear();
    box.after.clear();
    for (uint64_t k = 0; k < out; k++) {
      Column &slot = result.emplace_back(lanes);
      for (uint32_t lane = 0; lane < lanes; lane++) {
        if (k < got[lane].size()) {
          slot[lane] = got[lane][k];
        }
      }
    }
    return result;
  }

  // Why a first pop of `pushed` elements cannot walk its tile, or "": an ARBITRARY shuffle needs a
  // lane number per column, `pushed` before (each push took the set pattern) and `out` after.
  std::string check_pattern(const Box &box, uint64_t pushed, uint64_t out) const {
    const uint32_t operation = box.operation;
    const uint64_t walks[2] = {pushed, out};
    const uint64_t entries[2] = {box.before_entries, box.after_entries};
    const uint32_t shuffles[2] = {operation >> 3, operation & 3};
    for (int k = 0; k < 2; k++) {
      if (shuffles[k] != ARBITRARY || entries[k] == walks[k]) {
        continue;
      }
      char text[192];
      std::snprintf(text, sizeof text,
                    "XLU ERROR: the %s stage walks %zu columns but lane 0 carries %zu pattern "
                    "entries (SIMM5 %u)",
                    k ? "post" : "pre", static_cast<size_t>(walks[k]),
                    static_cast<size_t>(entries[k]), operation);
      return text;
    }
    return "";
  }

  // Every lane reads some lane's row: the lane its pattern names for ARBITRARY, a lane number per
  // column, and lane 0 otherwise. What is missing reads as 0.
  static Tile shuffle(uint32_t what, const Tile &tile, const Tile &pattern) {
    if (what == BYPASS) {
      return tile;
    }
    const size_t lanes = tile.size();
    size_t width = 0;
    for (const std::vector<uint32_t> &row : tile) {
      width = row.size() > width ? row.size() : width;
    }
    Tile got(lanes);
    for (size_t lane = 0; lane < lanes; lane++) {
      for (size_t k = 0; k < width; k++) {
        const size_t from = what == ARBITRARY ? pattern[lane][k] : 0;
        got[lane].push_back(from < lanes && k < tile[from].size() ? tile[from][k] : 0u);
      }
    }
    return got;
  }

  // Column k becomes lane k's row; only `depth` lanes receive anything.
  static Tile cross(const Tile &tile, uint64_t depth) {
    const size_t lanes = tile.size();
    Tile got(lanes);
    for (uint64_t k = 0; k < depth && k < lanes; k++) {
      for (size_t lane = 0; lane < lanes; lane++) {
        got[k].push_back(k < tile[lane].size() ? tile[lane][k] : 0u);
      }
    }
    return got;
  }

  static constexpr uint64_t    MAX_SLOTS        = UINT16_MAX;
  // A fold's stages (xlu_push_reduce), and a move's.
  static constexpr const char *LATENCY_KEY      = "tpu_xlu_fold_latency_cycles";
  static constexpr const char *MOVE_LATENCY_KEY = "tpu_xlu_move_latency_cycles";
  // An exchange's stages by the width of its elements.
  static constexpr const char *EXCHANGE_LATENCY_KEY   = "tpu_xlu_exchange_32bit_latency_cycles";
  static constexpr const char *EXCHANGE16_LATENCY_KEY = "tpu_xlu_exchange_16bit_latency_cycles";
  // Elements the input queue holds; slots the output queue holds, made results no pop has taken.
  static constexpr const char *QUEUE_KEY  = "tpu_xlu_input_entries";
  static constexpr const char *RESULT_KEY = "tpu_xlu_output_entries";
  // Instructions that start a cycle.
  static constexpr const char *ISSUE_KEY = "tpu_xlu_issue_width";
  // Bytes a cycle into the stages and out to the pops (an element is vpu_num_lanes values).
  static constexpr const char *BYTES_KEY = "tpu_xlu_bytes_per_cycle";
  // Elements of a fold into the stages a cycle, by their width.
  static constexpr const char *FOLD_F32_KEY  = "tpu_xlu_fold_elements_per_cycle.f32";
  static constexpr const char *FOLD_BF16_KEY = "tpu_xlu_fold_elements_per_cycle.bf16";
  // The lines as tpu_xlu<u>_conflict_cycles' members name them, <the line before>_<the line after>.
  static constexpr const char *LINE_NAMES[LINES] = {"fold", "move", "exchange32", "exchange16"};
  // XLUs the machine has: required, and 2, where units are numbered; unread otherwise.
  static constexpr const char *COUNT_KEY = "tpu_xlu_units";
  static constexpr const char *LANES_KEY = "vpu_num_lanes";

  cp::Counter           bytes_in_{*this, "bytes_in", 1};
  cp::Counter           elements_in_flight_{*this, "elements_in_flight"};
  cp::Port             issue_{*this, "issue", 1};
  cp::Queue<Element>    input_{*this, "queue"};
  cp::Pipeline<Group>   stages_{*this, "stages"};
  cp::Pipeline<Group>   moves_{*this, "moves"};
  cp::Pipeline<Group>   exchanges_{*this, "exchanges"};
  cp::Pipeline<Group>   exchanges16_{*this, "exchanges16"};
  cp::Queue<Elements>   buffer_{*this, "buffer"};
  cp::Pipeline<Result>  pipeline_{*this, "line"};
  cp::Queue<Column>     output_{*this, "out"};

  Box                 box_;
  Pop                 pop_;
  std::deque<Closed>  closed_;
  std::deque<Pending> pending_;
  Tile                pattern_;
  uint64_t pattern_width_ = 0;
  uint64_t left_          = 0;
  uint64_t staged_        = 0;
  uint64_t lanes_         = 128;
  int      unit_          = -1;
  uint64_t bytes_         = 0;
  uint64_t fold_rate_[2]  = {1, 1};
  bool     conflicts_     = false;
  uint64_t conflict_[LINES][LINES] = {};
  uint64_t entered_       = 0;  // groups into the lines, and out of them
  uint64_t left_lines_    = 0;
  Line     last_line_     = LINES;  // the last group's line, and the cycle it entered
  Cycle    last_entry_    = 0;
  uint64_t out_bytes_     = 0;  // bytes the pops took this cycle
  uint64_t skip_          = 0;
  uint64_t seq_           = 0;
  uint64_t line_slots_    = 0;
  int      why_code_      = 1;
  bool     keep_          = false;
};

}

#endif
