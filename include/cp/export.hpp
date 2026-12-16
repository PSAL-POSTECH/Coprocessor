// export_descriptor: the C descriptor of a model; CP_REGISTER_MODEL(YourModel) exports
// cp_get_descriptor() of coprocessor.h.
#pragma once

#include <cstdio>
#include <exception>
#include <vector>

#include "cp/instance.hpp"
#include "cp/insn.hpp"

namespace cp {

// The descriptor of model M. No exception from M crosses the C boundary but a trap out of execute.
template <class M>
__attribute__((visibility("hidden"))) const cp_descriptor *export_descriptor() {
  struct Description {
    const char           *name;
    std::vector<Encoding> encodings;
  };

  static const Description description = Description{M().name(), M().encodings()};
  static const cp_descriptor descriptor = {
      CP_ABI_VERSION,
      description.name,
      description.encodings.data(),
      description.encodings.size(),
      &Instance<M>::create,
      &Instance<M>::destroy,
      &Instance<M>::execute,
      &Instance<M>::can_accept,
      &Instance<M>::issue,
      &Instance<M>::squash,
      &Instance<M>::commit,
      &Instance<M>::tick,
      &Instance<M>::ready,
      &Instance<M>::reset,
      &Instance<M>::num_stats,
      &Instance<M>::stat,
      &Instance<M>::read_stats,
  };
  return &descriptor;
}

template <class M>
__attribute__((visibility("hidden"))) const cp_descriptor *export_descriptor_or_null() {
  try {
    return export_descriptor<M>();
  } catch (const std::exception &e) {
    std::fprintf(stderr, "cp: the model cannot be made: %s\n", e.what());
  } catch (...) {
    std::fprintf(stderr,
                 "cp: the model cannot be made: an exception that is not a std::exception\n");
  }
  return nullptr;
}

}  // namespace cp

#define CP_REGISTER_MODEL(ModelClass)                                                              \
  extern "C" __attribute__((visibility("default"))) const cp_descriptor *cp_get_descriptor(void) { \
    return cp::export_descriptor_or_null<ModelClass>();                                            \
  }
