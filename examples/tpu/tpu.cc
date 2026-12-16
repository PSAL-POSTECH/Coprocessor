// Example: a TPU's units as one model, libtpu.so; each call goes to the unit that owns the
// instruction.
#include "cp.hpp"

#include "machine.hpp"
#include "misc.hpp"
#include "sfu.hpp"
#include "xlu.hpp"

namespace {

class Tpu final : public cp::Model {
 public:
  Tpu() : cp::Model("tpu") {}

 private:
  tpu::Sfu  sfu_{*this, "SFU"};
  tpu::Misc misc_{*this, "MISC"};
  tpu::Xlu  xlu_{*this, "XLU"};
};

}

CP_REGISTER_MODEL(Tpu)
