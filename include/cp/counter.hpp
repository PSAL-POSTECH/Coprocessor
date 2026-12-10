// Counter: a statistic `group`.`name` whose value add() only grows.
#pragma once

#include <cstdint>

namespace cp {

class Unit;

// A statistic `group`.`name` whose value add() only grows. capacity > 0: a unit doing at most
// capacity a cycle, which TOGSim times; 0: a plain count. Names must outlive the model.
class Counter {
 public:
  Counter(const char *group, const char *name, uint64_t capacity = 0);

  // Of unit u, its group u.name().
  Counter(Unit &u, const char *name, uint64_t capacity = 0);

  // In configure only.
  void set_capacity(uint64_t capacity);
  void add(uint64_t n);

  const char *group() const { return group_; }
  const char *name() const { return name_; }
  uint64_t capacity() const { return capacity_; }
  uint64_t value() const { return value_; }

 private:
  const char *group_;
  const char *name_;
  uint64_t    capacity_;
  uint64_t    value_ = 0;
};

}  // namespace cp
