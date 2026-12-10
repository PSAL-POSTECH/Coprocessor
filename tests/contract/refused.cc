// Built two ways, each a library a caller must refuse: WHICH 1 hands over no descriptor, 2 a descriptor of another ABI version.
#include "cp.hpp"

extern "C" __attribute__((visibility("default"))) const cp_descriptor *cp_get_descriptor(void) {
  static const cp_descriptor other_abi = {CP_ABI_VERSION + 1};
  return WHICH == 1 ? nullptr : &other_abi;
}
