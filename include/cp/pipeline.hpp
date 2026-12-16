// Pipeline<T>: a pipelined unit, as gem5's MinorFU.
#pragma once

#include <cstdint>
#include <deque>
#include <stdexcept>
#include <string>
#include <utility>

#include "cp/block.hpp"
#include "cp/insn.hpp"

namespace cp {

// A pipelined unit, as gem5's MinorFU: push(row) takes it when available() (issue_lat cycles since
// the last push, the finished head popped), else returns false and keeps it with the caller. A row
// pushed in t is at the head, length() 1, from t + op_lat unless stalled.
template <class T>
class Pipeline : public Block {
 public:
  Pipeline(Unit &u, const char *name);

  // In configure: op_lat and issue_lat from 1 to UINT32_MAX; empties the stages.
  void configure(uint64_t op_lat, uint64_t issue_lat);

  uint64_t available() const;

  template <class U = T>
  [[nodiscard]] bool push(U &&row);

  uint64_t length() const;
  const T &front() const;
  T &front();
  T pop();
  bool idle() const;
  uint64_t size() const;

 private:
  struct Slot {
    T        row;
    uint32_t age;
    Cycle    done_at;
  };

  bool blocked() const;
  void finished() const;

  // A stage on every row, or none while the head waits; an issue_lat still running is motion too.
  void cycle() override;
  void clear() override;

  std::deque<Slot> rows_;
  uint32_t         op_lat_    = 1;
  uint64_t         issue_lat_ = 1;
  bool             pushed_    = false;
  Cycle            last_      = 0;
};

template <class T>
Pipeline<T>::Pipeline(Unit &u, const char *name) : Block(u, name) {}

template <class T>
void Pipeline<T>::configure(uint64_t op_lat, uint64_t issue_lat) {
  if (!op_lat || op_lat > UINT32_MAX || !issue_lat || issue_lat > UINT32_MAX) {
    throw std::invalid_argument(std::string("cp: pipeline ") + label_ + ": latency " +
                                std::to_string(op_lat) + ", interval " +
                                std::to_string(issue_lat));
  }
  op_lat_    = static_cast<uint32_t>(op_lat);
  issue_lat_ = issue_lat;
  clear();
}

template <class T>
uint64_t Pipeline<T>::available() const {
  return !blocked() && (!pushed_ || now() - last_ >= issue_lat_);
}

template <class T>
template <class U>
bool Pipeline<T>::push(U &&row) {
  if (!available()) {
    return false;
  }
  rows_.push_back({std::forward<U>(row), 0, Unknown});
  pushed_ = true;
  last_   = now();
  moved();
  return true;
}

template <class T>
uint64_t Pipeline<T>::length() const {
  return blocked() && rows_.front().done_at < now();
}

template <class T>
const T &Pipeline<T>::front() const {
  finished();
  return rows_.front().row;
}

template <class T>
T &Pipeline<T>::front() {
  finished();
  return rows_.front().row;
}

template <class T>
T Pipeline<T>::pop() {
  finished();
  T row = std::move(rows_.front().row);
  rows_.pop_front();
  moved();
  return row;
}

template <class T>
bool Pipeline<T>::idle() const {
  return rows_.empty();
}

template <class T>
uint64_t Pipeline<T>::size() const {
  return rows_.size();
}

template <class T>
bool Pipeline<T>::blocked() const {
  return !rows_.empty() && rows_.front().age == op_lat_;
}

template <class T>
void Pipeline<T>::finished() const {
  if (!length()) {
    broken("has no finished row");
  }
}

template <class T>
void Pipeline<T>::cycle() {
  if (!blocked() && !rows_.empty()) {
    for (Slot &s : rows_) {
      if (++s.age == op_lat_) {
        s.done_at = now();
      }
    }
    moved();
  }
  if (pushed_ && now() - last_ < issue_lat_) {
    moved();
  }
}

template <class T>
void Pipeline<T>::clear() {
  rows_.clear();
  pushed_ = false;
}

}  // namespace cp
