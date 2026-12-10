// Test model, built twice (WHICH 1 and 2): both libraries define a class of the same global name.
#include "cp.hpp"

class Accel : public cp::Model {
 public:
  Accel() : cp::Model(WHICH == 1 ? "first" : "second") {}

 private:
  class Echo : public cp::Unit {
   public:
    explicit Echo(cp::Model &model) : cp::Unit(model, "ECHO") { register_insn({0x5Bu | (WHICH << 26), 0xFC00007Fu, "op"}); }
    void cycle() override {
      if (insns().length()) complete(insns().pop());
    }
  };
  Echo echo_{*this};
};

CP_REGISTER_MODEL(Accel)
