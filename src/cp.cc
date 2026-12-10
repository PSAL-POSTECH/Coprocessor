// Bodies of what include/cp/*.hpp declares, in the order of cp.hpp; the comment on each is at its
// declaration there. The offset helpers come first: units, blocks and counters are found by byte offset.
#include "cp.hpp"

#include <algorithm>
#include <charconv>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace cp {

namespace detail {

template <class T>
T &at(const void *from, ptrdiff_t offset) {
  char *base = static_cast<char *>(const_cast<void *>(from));
  return *static_cast<T *>(static_cast<void *>(base + offset));
}

ptrdiff_t distance(const void *from, const void *to) {
  return static_cast<const char *>(to) - static_cast<const char *>(from);
}

}  // namespace detail

uint32_t group_size(const cp_insn &insn) {
  return insn.lmul_log2 > 0 ? 1u << insn.lmul_log2 : 1u;
}

// A name kept for the life of the program (never destroyed): gem5 and Counter hold it as a
// const char *. Every constructor that takes a name keeps it through here.
static const char *intern(const std::string &name) {
  static auto *names = new std::set<std::string>;
  return names->insert(name).first->c_str();
}

ParamError::ParamError(const std::string &key, const std::string &value, const std::string &why)
    : std::runtime_error("machine description: " + key + ": '" + value + "' " + why) {}

Params::Params(const cp_params *c) : c_(c) {}

const char *Params::get(const std::string &key) const {
  return c_->get(c_->ctx, key.c_str());
}

uint64_t Params::uint(const std::string &key, uint64_t fallback) const {
  const char *value = get(key);
  if (!value) {
    return fallback;
  }

  const char *end = value + std::strlen(value);
  uint64_t number = 0;
  const std::from_chars_result parsed = std::from_chars(value, end, number, 10);
  if (parsed.ec == std::errc::invalid_argument || parsed.ptr != end) {
    throw ParamError(key, value, "is not an unsigned decimal number");
  }
  if (parsed.ec == std::errc::result_out_of_range) {
    throw ParamError(key, value, "does not fit in 64 bits");
  }
  if (value[0] == '0' && end - value > 1) {
    throw ParamError(
        key, value,
        "has a leading zero, which reads as octal or as decimal depending on the reader");
  }
  return number;
}

uint64_t Params::hex(const std::string &key, uint64_t fallback) const {
  const char *value = get(key);
  if (!value) {
    return fallback;
  }
  if (std::strncmp(value, "0x", 2) != 0) {
    throw ParamError(key, value, "is not a hexadecimal number written 0x...");
  }

  const char *end = value + std::strlen(value);
  uint64_t number = 0;
  const std::from_chars_result parsed = std::from_chars(value + 2, end, number, 16);
  if (parsed.ec == std::errc::invalid_argument || parsed.ptr != end) {
    throw ParamError(key, value, "is not a hexadecimal number written 0x...");
  }
  if (parsed.ec == std::errc::result_out_of_range) {
    throw ParamError(key, value, "does not fit in 64 bits");
  }
  return number;
}

ExecContext::ExecContext(const cp_exec_context *h) : h_(h) {}

uint32_t ExecContext::num_lanes() const {
  return h_->num_lanes(h_->ctx);
}

uint32_t ExecContext::vlen_bits() const {
  return h_->vlen_bits(h_->ctx);
}

uint64_t ExecContext::read_xreg(uint32_t reg) const {
  return h_->read_xreg(h_->ctx, reg);
}

void ExecContext::write_xreg(uint32_t reg, uint64_t v) const {
  h_->write_xreg(h_->ctx, reg, v);
}

uint64_t ExecContext::read_freg(uint32_t reg) const {
  return h_->read_freg(h_->ctx, reg);
}

uint64_t ExecContext::read_csr(uint32_t number) const {
  return h_->read_csr(h_->ctx, number);
}

void ExecContext::read_mem(uint64_t addr, void *dst, size_t n) const {
  h_->read_mem(h_->ctx, addr, dst, n);
}

void ExecContext::write_mem(uint64_t addr, const void *src, size_t n) const {
  h_->write_mem(h_->ctx, addr, src, n);
}

Counter::Counter(const char *group, const char *name, uint64_t capacity)
    : group_(group), name_(name), capacity_(capacity) {
  if (!group || !name) {
    throw std::invalid_argument("a counter's group and name are named");
  }
}

Counter::Counter(Unit &u, const char *name, uint64_t capacity)
    : Counter(u.name(), intern(name), capacity) {
  u.counters_.push_back(detail::distance(&u, this));
}

void Counter::set_capacity(uint64_t capacity) {
  capacity_ = capacity;
}

void Counter::add(uint64_t n) {
  value_ += n;
}

Block::Block(Unit &u, const char *name)
    : label_(intern(std::string(u.name()) + "." + name)), to_owner_(detail::distance(this, &u)) {
  u.blocks_.push_back(-to_owner_);
}

Unit &Block::owner() const {
  return detail::at<Unit>(this, to_owner_);
}

Cycle Block::now() const {
  return owner().now();
}

void Block::moved() const {
  owner().motion_++;
}

void Block::broken(const char *what) const {
  std::fprintf(stderr, "cp: %s %s in cycle %llu\n", label_, what,
               static_cast<unsigned long long>(now()));
  std::abort();
}

void Block::cycle() {}

Width::Width(Unit &u, const char *name, uint64_t width) : Block(u, name) {
  set_width(width);
}

void Width::set_width(uint64_t width) {
  if (!width) {
    throw std::invalid_argument(std::string("cp: width ") + label_ + ": width 0");
  }
  width_ = width;
}

uint64_t Width::available() const {
  return now() == cycle_ ? width_ - used_ : width_;
}

bool Width::utilize(uint64_t n) {
  if (n > available()) {
    return false;
  }
  if (!n) {
    return true;
  }
  if (now() != cycle_) {
    cycle_ = now();
    used_ = 0;
  }
  used_ += n;
  moved();
  return true;
}

void Width::clear() {
  cycle_ = Unknown;
  used_ = 0;
}

template <class T>
T &Unit::at(ptrdiff_t offset) const {
  return detail::at<T>(this, offset);
}

template <class T>
T &Model::at(ptrdiff_t offset) const {
  return detail::at<T>(this, offset);
}

template <class F>
void Model::each(F &&f) const {
  for (ptrdiff_t offset : units_) {
    f(at<Unit>(offset));
  }
}

template <class Done>
void Model::until(const Unit &u, Done &&done) {
  while (!done()) {
    const uint64_t before = u.motion_;
    tick(now_ + 1);
    if (done() || u.motion_ != before) {
      continue;
    }
    std::fprintf(
        stderr,
        "cp: %s waits, and nothing in its unit moves any more: on Spike, which runs each "
        "instruction to its end before the next, it never ends\n",
        u.encoding(executing_)->name);
    std::exit(1);
  }
}

Unit::Unit(Model &model, const char *name)
    : name_(intern(name)), to_model_(detail::distance(this, &model)) {
  model.units_.push_back(-to_model_);
  insns_.configure(2, 1);
}

Cycle Unit::now() const {
  return model().now_;
}

void Unit::configure(const Params &) {}

void Unit::reset() {}

void Unit::trace_queues(const Insn &) const {}

void Unit::register_insn(const Encoding &encoding) {
  encodings_.push_back(encoding);
}

void Unit::complete(const Insn &insn) {
  model().done_.push_back(insn.id);
  motion_++;
}

void Unit::fail(const Insn &insn, const std::string &why, int exit_code) {
  model().faults_.push_back({insn.id, why, exit_code});
  complete(insn);
}

bool Unit::functional() const {
  return model().ctx_ != nullptr;
}

const ExecContext &Unit::ctx() const {
  if (!functional()) {
    std::fprintf(stderr, "cp: %s asked for Spike's host on gem5\n", name_);
    std::abort();
  }
  return *model().ctx_;
}

void Unit::moved() {
  motion_++;
}

Model &Unit::model() const {
  return at<Model>(to_model_);
}

const Encoding *Unit::encoding(const cp_insn &insn) const {
  for (const Encoding &e : encodings_) {
    if ((insn.bits & e.mask) == e.match) {
      return &e;
    }
  }
  return nullptr;
}

Model::Model(const char *name) : name_(intern(name)) {}

std::vector<Encoding> Model::encodings() const {
  std::vector<Encoding> all;
  each([&](const Unit &u) { all.insert(all.end(), u.encodings_.begin(), u.encodings_.end()); });
  return all;
}

void Model::configure(const Params &params) {
  each([&](Unit &u) { u.configure(params); });
  trace_ = params.uint("cp_trace", 0) != 0;
  reset();
}

void Model::execute(const ExecContext &ctx, const cp_insn &insn) {
  ctx_ = &ctx;
  try {
    Unit &u = unit_of(insn);
    executing_ = Insn{insn, ++spike_id_};
    until(u, [&] { return can_accept(executing_, now_); });
    enter(u, executing_);
    until(u, [&] { return ready(executing_.id, now_); });
    retire(insn, executing_.id, now_);
  } catch (...) {
    ctx_ = nullptr;
    throw;
  }
  ctx_ = nullptr;
}

bool Model::can_accept(const cp_insn &insn, Cycle now) const {
  now_ = now;
  const Unit *u = decode(insn);
  return u && u->valid(Insn{insn}) && !u->insns_.full();
}

Cycle Model::issue(const cp_insn &insn, Id id, Cycle now) {
  now_ = now;
  if (trace_) {
    trace_issue(insn, now);
  }
  enter(unit_of(insn), Insn{insn, id});
  return Unknown;
}

void Model::commit(const cp_insn &insn, Id id, Cycle now) {
  if (trace_) {
    trace_commit(insn, now);
  }
  retire(insn, id, now);
}

void Model::tick(Cycle now) {
  now_ = now;
  each([](Unit &u) { u.cycle(); });
  each([](Unit &u) {
    for (ptrdiff_t offset : u.blocks_) {
      u.at<Block>(offset).cycle();
    }
  });
}

bool Model::ready(Id id, Cycle now) const {
  now_ = now;
  return std::find(done_.begin(), done_.end(), id) != done_.end();
}

void Model::reset() {
  each([](Unit &u) {
    for (ptrdiff_t offset : u.blocks_) {
      u.at<Block>(offset).clear();
    }
    u.reset();
  });
  done_.clear();
  faults_.clear();
  now_        = 0;
  spike_id_   = 0;
  issued_any_ = false;
  last_issue_ = 0;
  in_flight_.clear();
}

std::vector<const Counter *> Model::counters() const {
  std::vector<const Counter *> all;
  each([&](const Unit &u) {
    for (ptrdiff_t offset : u.counters_) {
      all.push_back(&u.at<Counter>(offset));
    }
  });
  return all;
}

const Unit *Model::decode(const cp_insn &insn) const {
  const Unit *found = nullptr;
  each([&](const Unit &u) {
    if (!found && u.encoding(insn)) {
      found = &u;
    }
  });
  return found;
}

void Model::check_layout(size_t bytes) const {
  const auto outside = [&](ptrdiff_t offset) {
    return offset < 0 || static_cast<size_t>(offset) >= bytes;
  };
  for (ptrdiff_t offset : units_) {
    const Unit &u = at<Unit>(offset);
    if (outside(offset)) {
      throw std::invalid_argument(std::string("cp: unit ") + u.name_ +
                                  " is not a member of the model");
    }
    for (const std::vector<ptrdiff_t> *parts : {&u.blocks_, &u.counters_}) {
      for (ptrdiff_t part : *parts) {
        if (outside(offset + part)) {
          throw std::invalid_argument(std::string("cp: a block or counter of ") + u.name_ +
                                      " lies outside the model object");
        }
      }
    }
  }
}

Unit &Model::unit_of(const cp_insn &insn) {
  if (const Unit *u = decode(insn)) {
    return const_cast<Unit &>(*u);
  }
  std::fprintf(stderr, "cp: instruction %08x has no unit\n", insn.bits);
  std::abort();
}

void Model::enter(Unit &u, const Insn &insn) {
  if (u.insns_.push(insn)) {
    return;
  }
  std::fprintf(stderr, "cp: instruction %08x issued to %s while its insns() was full\n",
               insn.bits, u.name_);
  std::abort();
}

void Model::retire(const cp_insn &, Id id, Cycle now) {
  now_ = now;
  failed(id);
  const auto it = std::find(done_.begin(), done_.end(), id);
  if (it != done_.end()) {
    done_.erase(it);
  }
}

void Model::failed(Id id) {
  for (const Fault &f : faults_) {
    if (f.id == id) {
      std::fprintf(stderr, "%s\n", f.why.c_str());
      std::exit(f.code);
    }
  }
}

const char *Model::name_of(const cp_insn &insn) const {
  const Unit *u = decode(insn);
  return u ? u->encoding(insn)->name : "?";
}

void Model::trace_issue(const cp_insn &insn, Cycle now) {
  std::printf("[cp] issue %s: ", name_of(insn));
  if (issued_any_) {
    std::printf("%" PRIu64 " cycles after the last issue, %zu in flight", now - last_issue_,
                in_flight_.size());
  } else {
    std::printf("the first");
  }
  if (const Unit *u = decode(insn)) {
    u->trace_queues(Insn{insn});
  }
  std::printf("\n");
  std::fflush(stdout);
  issued_any_ = true;
  last_issue_ = now;
  in_flight_.push_back(now);
}

void Model::trace_commit(const cp_insn &insn, Cycle now) {
  const Cycle issued = in_flight_.front();
  in_flight_.pop_front();
  if (replaying_) {
    return;
  }
  std::printf("[cp] commit %s: %" PRIu64 " cycles after its issue\n", name_of(insn),
              now - issued);
  std::fflush(stdout);
}

}  // namespace cp
