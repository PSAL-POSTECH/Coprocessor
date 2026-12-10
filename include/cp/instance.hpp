// Instance<M>: one model behind the C descriptor; it copies the model before each issue, and a
// squash puts the copy back.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "cp/counter.hpp"
#include "cp/exec_context.hpp"
#include "cp/insn.hpp"
#include "cp/model.hpp"
#include "cp/params.hpp"

namespace cp {

// One model behind the C descriptor: copies it before each issue; a squash puts the copy back and
// runs again the ticks and commits since. Its statistics are fixed at create.
template <class M>
class Instance {
  static_assert(std::is_copy_constructible<M>::value && std::is_copy_assignable<M>::value,
                "a model must be copyable: a squashed instruction is undone from a copy");

 public:
  M live;

  Instance() : encodings_(live.encodings()), committed_(encodings_.size(), 0) {}

  // The cells of the C descriptor.
  static void *create(const cp_params *params, char *error, size_t error_size) {
    try {
      std::unique_ptr<Instance> instance(new Instance);
      instance->configure(Params(params));
      return instance.release();
    } catch (const std::exception &e) {
      std::snprintf(error, error_size, "%s", e.what());
    } catch (...) {
      std::snprintf(error, error_size, "an exception that is not a std::exception");
    }
    return nullptr;
  }

  static void destroy(void *s) { delete static_cast<Instance *>(s); }

  // On a host that runs a trapped instruction again (reexecute), a trap out of execute leaves the
  // model as it was.
  static void execute(void *s, const cp_exec_context *c, const cp_insn *i) {
    Instance &self = *static_cast<Instance *>(s);
    if (!c->reexecute) {
      self.live.execute(ExecContext(c), *i);
      return;
    }
    M saved = self.live;
    try {
      self.live.execute(ExecContext(c), *i);
    } catch (...) {
      self.live = std::move(saved);
      throw;
    }
  }

  static int can_accept(void *s, const cp_insn *i, Cycle now) {
    Instance &self = *static_cast<Instance *>(s);
    return self.live.can_accept(*i, now);
  }

  static Cycle issue(void *s, const cp_insn *i, Id id, Cycle now) {
    Instance &self = *static_cast<Instance *>(s);
    self.issued_.push_back({id, now, self.live});
    return self.live.issue(*i, id, now);
  }

  static void squash(void *s, Id first, Cycle now) {
    Instance &self = *static_cast<Instance *>(s);
    auto from = self.issued_.begin();
    while (from != self.issued_.end() && from->id < first) {
      ++from;
    }
    if (from == self.issued_.end()) {
      return;
    }

    const Cycle issued = from->cycle;
    self.live = std::move(from->before);
    self.issued_.erase(from, self.issued_.end());
    auto commit = self.commits_.begin();
    while (commit != self.commits_.end() && commit->cycle <= issued) {
      ++commit;
    }

    self.live.replaying_ = true;
    for (Cycle cycle = issued + 1; cycle <= now; cycle++) {
      self.live.tick(cycle);
      for (; commit != self.commits_.end() && commit->cycle == cycle; ++commit) {
        self.live.commit(commit->insn, commit->id, cycle);
      }
    }
    self.live.replaying_ = false;
  }

  static void commit(void *s, const cp_insn *i, Id id, Cycle now) {
    Instance &self = *static_cast<Instance *>(s);
    for (size_t k = 0; k < self.encodings_.size(); k++) {
      if ((i->bits & self.encodings_[k].mask) == self.encodings_[k].match) {
        self.committed_[k]++;
        break;
      }
    }

    self.live.commit(*i, id, now);
    if (!self.issued_.empty()) {
      self.issued_.pop_front();
    }
    while (!self.commits_.empty() &&
           (self.issued_.empty() || self.commits_.front().cycle <= self.issued_.front().cycle)) {
      self.commits_.pop_front();
    }
    if (!self.issued_.empty()) {
      self.commits_.push_back({*i, id, now});
    }
  }

  static void tick(void *s, Cycle now) {
    Instance &self = *static_cast<Instance *>(s);
    self.live.tick(now);
  }

  static int ready(void *s, Id id, Cycle now) {
    Instance &self = *static_cast<Instance *>(s);
    return self.live.ready(id, now);
  }

  static void reset(void *s) {
    Instance &self = *static_cast<Instance *>(s);
    self.issued_.clear();
    self.commits_.clear();
    self.live.reset();
  }

  static size_t num_stats(void *s) {
    Instance &self = *static_cast<Instance *>(s);
    return self.stats_.size();
  }

  static const cp_stat *stat(void *s, size_t i) {
    Instance &self = *static_cast<Instance *>(s);
    return i < self.stats_.size() ? &self.stats_[i] : nullptr;
  }

  // Each counter's value in the order of counters(), then each encoding's commits.
  static void read_stats(void *s, uint64_t *values) {
    Instance &self = *static_cast<Instance *>(s);
    const std::vector<const Counter *> counters = self.live.counters();
    if (counters.size() != self.counted_) {
      broken("counters() changed its length since create");
    }
    for (size_t k = 0; k < counters.size(); k++) {
      if (std::strcmp(counters[k]->group(), self.stats_[k].group) ||
          std::strcmp(counters[k]->name(), self.stats_[k].name) ||
          counters[k]->capacity() != self.stats_[k].capacity) {
        broken("counters() changed since create");
      }
      values[k] = counters[k]->value();
    }
    for (size_t k = 0; k < self.committed_.size(); k++) {
      values[self.counted_ + k] = self.committed_[k];
    }
  }

 private:
  struct Issued {
    Id    id;
    Cycle cycle;
    M     before;
  };

  struct Committed {
    cp_insn insn;
    Id      id;
    Cycle   cycle;
  };

  [[noreturn]] static void broken(const char *why) {
    std::fprintf(stderr, "cp: %s\n", why);
    std::abort();
  }
  // Configures the model, then fixes its list of statistics; a counter list or a layout that breaks
  // the rules throws. The layout is checked before configure (blocks the constructors made) and
  // after it (blocks configure made).
  void configure(const Params &params) {
    live.check_layout(sizeof(M));
    live.configure(params);
    live.check_layout(sizeof(M));
    describe();
  }

  // A name as a gem5 statistic: each character outside [A-Za-z0-9_] becomes '_'.
  static std::string stat_name(const char *name) {
    std::string out(name);
    for (char &c : out) {
      if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
            c == '_')) {
        c = '_';
      }
    }
    return out;
  }

  const char *keep(const char *text) { return strings_.emplace_back(text).c_str(); }

  // Fixes the stat list: the counters, then the commits; names are checked as stat_name() prints
  // them.
  void describe() {
    stats_.clear();
    strings_.clear();
    const std::vector<const Counter *> counters = live.counters();
    for (size_t i = 0; i < counters.size(); i++) {
      const Counter &c = *counters[i];
      const std::string group = stat_name(c.group());
      const std::string name  = stat_name(c.name());
      if (group == "committed") {
        throw std::invalid_argument(
            "a counter's group is named 'committed', the name of the commit counts");
      }
      for (size_t j = 0; j < i; j++) {
        const Counter &other = *counters[j];
        if (stat_name(other.group()) != group) {
          continue;
        }
        if (std::strcmp(other.group(), c.group())) {
          throw std::invalid_argument(std::string("groups ") + other.group() + " and " + c.group() +
                                      " are both " + group + " as statistics");
        }
        if (stat_name(other.name()) == name) {
          throw std::invalid_argument(std::string("counters ") + c.group() + "." + other.name() +
                                      " and " + c.group() + "." + c.name() + " are both cp." +
                                      group + "." + name + " as statistics");
        }
      }
      stats_.push_back({keep(c.group()), keep(c.name()), c.capacity()});
    }
    counted_ = counters.size();

    for (size_t i = 0; i < encodings_.size(); i++) {
      for (size_t j = 0; j < i; j++) {
        if (stat_name(encodings_[j].name) == stat_name(encodings_[i].name)) {
          throw std::invalid_argument(std::string("encodings '") + encodings_[j].name + "' and '" +
                                      encodings_[i].name + "' are both committed." +
                                      stat_name(encodings_[i].name) + " as statistics");
        }
      }
    }
    const char *committed = keep("committed");
    for (const Encoding &e : encodings_) {
      stats_.push_back({committed, keep(e.name), 0});
    }
  }

  std::vector<Encoding>   encodings_;
  std::vector<uint64_t>   committed_;
  size_t                  counted_ = 0;
  std::vector<cp_stat>    stats_;
  std::deque<std::string> strings_;
  std::deque<Issued>      issued_;
  std::deque<Committed>   commits_;
};

}  // namespace cp
