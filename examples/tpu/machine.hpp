// What the TPU units share: message(), the text of a fault as fail() would print it.
#ifndef TPU_MACHINE_HPP
#define TPU_MACHINE_HPP

#include <cstdarg>
#include <cstdio>
#include <string>

#include "cp.hpp"

namespace tpu {

// A fault's why, as fail() would print it: "tpu: " and the formatted text.
inline std::string message(const char *format, ...) {
  char text[512];
  va_list arguments;
  va_start(arguments, format);
  std::vsnprintf(text, sizeof text, format, arguments);
  va_end(arguments);
  return std::string("tpu: ") + text;
}

}

#endif
