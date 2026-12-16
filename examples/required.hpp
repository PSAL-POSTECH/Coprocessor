// What the example models share for their machine values: every timing and size comes from the
// machine description, and a key it leaves out is refused at configure.
#ifndef EXAMPLES_REQUIRED_HPP
#define EXAMPLES_REQUIRED_HPP

#include <cstdint>
#include <string>

#include "cp.hpp"

namespace examples {

// The key's unsigned decimal value; an absent key throws cp::ParamError "is required: <what>".
inline uint64_t required(const cp::Params &config, const char *key, const std::string &what) {
  if (!config.get(key)) {
    throw cp::ParamError(key, "", "is required: " + what);
  }
  return config.uint(key, 0);
}

}

#endif
