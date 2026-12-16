// Params: a model's keys read in configure; ParamError stops the run with its message.
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>

#include "coprocessor.h"

namespace cp {

// Thrown from configure, it stops the run with this message.
class ParamError : public std::runtime_error {
 public:
  ParamError(const std::string &key, const std::string &value, const std::string &why);
};

class Params {
 public:
  explicit Params(const cp_params *c);

  // nullptr when the key is absent. Valid until configure returns.
  const char *get(const std::string &key) const;

  // Unsigned decimal; `fallback` only for an absent key.
  uint64_t uint(const std::string &key, uint64_t fallback) const;

  // Written 0x...; `fallback` only for an absent key.
  uint64_t hex(const std::string &key, uint64_t fallback) const;

 private:
  const cp_params *c_;
};

}  // namespace cp
