// Queue<T>: a FIFO of at most capacity() rows and per_cycle pushes a cycle.
#pragma once

#include <algorithm>
#include <cstdint>
#include <deque>
#include <stdexcept>
#include <string>
#include <utility>

#include "cp/block.hpp"
#include "cp/insn.hpp"

namespace cp {

// A FIFO of at most capacity() rows and per_cycle pushes a cycle. A row pushed in cycle t is
// visible (length, front, pop) from t + 1, a slot a pop frees in t is free from t + 1. A push when
// full() returns false and keeps the row with the caller; a read past the visible rows stops the
// run.
template <class T>
class Queue : public Block {
 public:
  Queue(Unit &u, const char *name);

  // In configure: the capacity, at least 1, and the pushes a cycle (UNLIMITED: no bound); empties
  // the queue.
  void configure(uint64_t capacity, uint64_t per_cycle = UNLIMITED);

  uint64_t capacity() const { return capacity_; }

  // Every row held, visible or not.
  uint64_t size() const;
  uint64_t length() const;

  // The pushes still allowed in this cycle: free slots (a slot freed now still counts as taken)
  // and per_cycle.
  uint64_t available() const;

  bool full() const;

  template <class U = T>
  [[nodiscard]] bool push(U &&row);

  const T &front() const;
  T &front();
  T pop();

 private:
  uint64_t pushed() const;
  uint64_t freed() const;
  void visible() const;
  void clear() override;

  std::deque<T> rows_;
  uint64_t      capacity_  = 1;
  uint64_t      per_cycle_ = UNLIMITED;
  Cycle         pushed_at_ = Unknown;
  Cycle         freed_at_  = Unknown;
  uint64_t      pushed_    = 0;
  uint64_t      freed_     = 0;
};

template <class T>
Queue<T>::Queue(Unit &u, const char *name) : Block(u, name) {}

template <class T>
void Queue<T>::configure(uint64_t capacity, uint64_t per_cycle) {
  if (!capacity || !per_cycle) {
    throw std::invalid_argument(std::string("cp: queue ") + label_ +
                                ": capacity or per-cycle limit 0");
  }
  capacity_  = capacity;
  per_cycle_ = per_cycle;
  clear();
}

template <class T>
uint64_t Queue<T>::size() const {
  return rows_.size();
}

template <class T>
uint64_t Queue<T>::length() const {
  return rows_.size() - pushed();
}

template <class T>
uint64_t Queue<T>::available() const {
  const uint64_t slots = capacity_ == UNLIMITED ? UNLIMITED : capacity_ - rows_.size() - freed();
  return std::min(slots, per_cycle_ == UNLIMITED ? UNLIMITED : per_cycle_ - pushed());
}

template <class T>
bool Queue<T>::full() const {
  return !available();
}

template <class T>
template <class U>
bool Queue<T>::push(U &&row) {
  if (full()) {
    return false;
  }
  if (pushed_at_ != now()) {
    pushed_at_ = now();
    pushed_ = 0;
  }
  rows_.push_back(std::forward<U>(row));
  pushed_++;
  moved();
  return true;
}

template <class T>
const T &Queue<T>::front() const {
  visible();
  return rows_.front();
}

template <class T>
T &Queue<T>::front() {
  visible();
  return rows_.front();
}

template <class T>
T Queue<T>::pop() {
  visible();
  T row = std::move(rows_.front());
  rows_.pop_front();
  if (freed_at_ != now()) {
    freed_at_ = now();
    freed_ = 0;
  }
  freed_++;
  moved();
  return row;
}

template <class T>
uint64_t Queue<T>::pushed() const {
  return pushed_at_ == now() ? pushed_ : 0;
}

template <class T>
uint64_t Queue<T>::freed() const {
  return freed_at_ == now() ? freed_ : 0;
}

template <class T>
void Queue<T>::visible() const {
  if (!length()) {
    broken("read with no visible row");
  }
}

template <class T>
void Queue<T>::clear() {
  rows_.clear();
  pushed_    = 0;
  freed_     = 0;
  pushed_at_ = Unknown;
  freed_at_  = Unknown;
}

}  // namespace cp
