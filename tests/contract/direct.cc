// Checks made on the descriptors themselves, with no simulator. Usage: direct <directory of the model libraries>
#include <dlfcn.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>

#include "coprocessor.h"

namespace {

using Description = std::map<std::string, std::string>;

std::string directory;
int failed = 0;
cp_id_t next_id = 1;
const cp_insn owned = {0x062541db, 8, 32, 0};
const cp_insn base = {0x0e2541db, 8, 32, 0};

void expect(bool ok, const std::string &what) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
  fflush(stdout);
  if (!ok) failed = 1;
}

const cp_descriptor *descriptor(const std::string &library) {
  const std::string path = directory + "/lib" + library + ".so";
  void *lib = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  void *entry = lib ? dlsym(lib, "cp_get_descriptor") : nullptr;
  if (!entry) {
    fprintf(stderr, "%s: %s\n", path.c_str(), dlerror());
    exit(2);
  }
  return reinterpret_cast<const cp_descriptor *(*)()>(entry)();
}

void *create(const cp_descriptor *m, const Description &description, char *error, size_t error_size) {
  const cp_params config = {const_cast<Description *>(&description), [](void *ctx, const char *key) -> const char * {
                                const Description &d = *static_cast<const Description *>(ctx);
                                const auto found = d.find(key);
                                return found == d.end() ? nullptr : found->second.c_str();
                              }};
  return m->create(&config, error, error_size);
}

cp_cycle_t answer(const cp_descriptor *m, void *self, const cp_insn &insn) {
  const cp_id_t id = next_id++;
  const cp_cycle_t cycles = m->issue(self, &insn, id, 0);
  m->squash(self, id, 0);
  return cycles;
}

void commit_one(const cp_descriptor *m, void *self) {
  const cp_id_t id = next_id++;
  m->issue(self, &owned, id, 0);
  m->commit(self, &owned, id, 0);
}

bool accepts(const cp_descriptor *m, void *self, uint32_t which) {
  const cp_insn insn = {0x5Bu | (which << 26), 8, 32, 0};
  return m->can_accept(self, &insn, 0);
}

bool issued_unknown(const cp_descriptor *m, void *self, uint32_t which) {
  const cp_insn insn = {0x5Bu | (which << 26), 8, 32, 0};
  const cp_id_t id = next_id++;
  const bool unknown = m->issue(self, &insn, id, 0) == CP_LATENCY_UNKNOWN;
  m->squash(self, id, 0);
  return unknown;
}

void two_libraries(const std::string &name, const char *built) {
  const cp_descriptor *first = descriptor(name + "_1"), *second = descriptor(name + "_2");
  char error[64] = "";
  void *one = create(first, {}, error, sizeof error), *two = create(second, {}, error, sizeof error);
  expect(first != second && one && two && one != two && strcmp(first->name, "first") == 0 &&
             strcmp(second->name, "second") == 0 && first->encodings[0].match != second->encodings[0].match &&
             accepts(first, one, 1) && !accepts(first, one, 2) && accepts(second, two, 2) && !accepts(second, two, 1) &&
             issued_unknown(first, one, 1) && issued_unknown(second, two, 2),
         std::string("two libraries with a class of one name, built ") + built + ", have each its own descriptor and model");
}

void instances() {
  const cp_descriptor *m = descriptor("reports");
  char error[64] = "";
  void *one = create(m, {}, error, sizeof error), *two = create(m, {}, error, sizeof error);
  if (!one || !two) return;
  commit_one(m, one);
  expect(answer(m, one, owned) == 2 && answer(m, two, owned) == 1, "a commit on one instance does not change the other");
  commit_one(m, two);
  commit_one(m, two);
  m->destroy(one);
  one = create(m, {}, error, sizeof error);
  expect(one && answer(m, one, owned) == 1 && answer(m, two, owned) == 3,
         "destroy then create gives a fresh instance and leaves the other as it was");
  m->reset(two);
  expect(answer(m, two, owned) == 1, "reset returns an instance to the state create left");
  m->destroy(one);
  m->destroy(two);
}

struct Number {
  const char *key, *written;
  uint64_t read;
  const char *why_not;
};
const char NOT_DECIMAL[] = "is not an unsigned decimal number";
const char NOT_HEX[] = "is not a hexadecimal number written 0x...";
const char TOO_LARGE[] = "does not fit in 64 bits";
const Number NUMBERS[] = {
    {"latency", nullptr, 1},
    {"latency", "8", 8},
    {"latency", "0", 0},
    {"latency", "abc", 0, NOT_DECIMAL},
    {"latency", "-1", 0, NOT_DECIMAL},
    {"latency", "8 cycles", 0, NOT_DECIMAL},
    {"latency", "010", 0, "has a leading zero, which reads as octal or as decimal depending on the reader"},
    {"latency", "18446744073709551616", 0, TOO_LARGE},
    {"base", nullptr, 0x1000},
    {"base", "0x80001000", 0x80001000},
    {"base", "0xffffffffffffffff", UINT64_MAX},
    {"base", "80001000", 0, NOT_HEX},
    {"base", "0x", 0, NOT_HEX},
    {"base", "0x80zz", 0, NOT_HEX},
    {"base", "0X80", 0, NOT_HEX},
    {"base", "0x10000000000000000", 0, TOO_LARGE},
};

void numbers() {
  const cp_descriptor *m = descriptor("reports");
  unsigned wrong = 0;
  for (const Number &n : NUMBERS) {
    const std::string written = n.written ? n.written : "";
    char error[256] = "";
    void *self = create(m, n.written ? Description{{n.key, written}} : Description{}, error, sizeof error);
    const std::string what = std::string(n.key) + ": " + (n.written ? "'" + written + "' " : "absent ");
    const bool ok = n.why_not ? !self && error == "machine description: " + what + n.why_not
                              : self && answer(m, self, strcmp(n.key, "base") ? owned : base) == n.read;
    if (!ok) expect(false, what + (n.why_not ? n.why_not : "is read") + ", not: " + error);
    wrong += !ok;
    if (self) m->destroy(self);
  }
  expect(!wrong, "Params::uint and Params::hex read a number as written, the fallback when absent, or say why not");
  char small[16];
  memset(small, '#', sizeof small);
  void *self = create(m, {{"latency", "abc"}}, small, 8);
  expect(!self && memcmp(small, "machine\0########", sizeof small) == 0, "the reason is cut to error_size and NUL-terminated");
}

}  // namespace

int main(int argc, char **argv) {
  if (argc != 2) {
    fprintf(stderr, "usage: %s <directory of the model libraries>\n", argv[0]);
    return 2;
  }
  directory = argv[1];
  two_libraries("same_name", "hidden");
  two_libraries("same_name_default", "with the compiler's default visibility");
  instances();
  numbers();
  return failed;
}
