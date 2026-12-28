// The tpu units' counters, read through the descriptor with no simulator: cases whose counts can be worked out by hand.
// A cross-lane unit of 3 slots on 4 lanes, a special-function unit of depth 4, misc 2 wide with a scratchpad. What a
// squash leaves of the counters is pinned, for any model, by tests/contract/counters.cc. Usage: tpu_ports libtpu.so
#include <dlfcn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "coprocessor.h"

namespace {

constexpr uint32_t SFU_PUSH = 0x2E00005B, XLU_PUSH = 0x2E00305B, XLU_POP = 0x0400305B;
constexpr uint32_t MVIN = 0x0400302B, VLANE_IDX = 0x0000305B;

const cp_descriptor *m;
int failed = 0;

void check(bool ok, const std::string &what) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
  fflush(stdout);
  failed |= !ok;
}

// One instance, driven a cycle at a time, as an in-order CPU: an instruction is issued when the unit accepts it, and
// the oldest issued one commits in the cycle ready() first says so. Nothing happens at issue, so a pop may be issued
// before its rows exist and wait inside the unit.
class Run {
 public:
  Run() {
    cp_params config = {nullptr, [](void *, const char *key) -> const char * {
                            static const std::map<std::string, std::string> machine = {
                                {"vpu_num_lanes", "4"},
                                {"tpu_sfu_latency_cycles", "4"},
                                {"tpu_sfu_queue_registers", "16"},
                                {"tpu_sfu_issue_width", "1"},
                                {"tpu_misc_issue_width", "2"},
                                {"tpu_misc_latency_cycles", "1"},
                                {"tpu_xlu_fold_latency_cycles", "3"},
                                {"tpu_xlu_move_latency_cycles", "3"},
                                {"tpu_xlu_exchange_32bit_latency_cycles", "3"},
                                {"tpu_xlu_exchange_16bit_latency_cycles", "3"},
                                {"tpu_xlu_input_entries", "8"},
                                {"tpu_xlu_output_entries", "65535"},
                                {"tpu_xlu_issue_width", "1"},
                                {"tpu_xlu_bytes_per_cycle", "16"},
                                {"tpu_xlu_fold_elements_per_cycle.f32", "1"},
                                {"tpu_xlu_fold_elements_per_cycle.bf16", "2"},
                                {"vpu_spad_size_kb_per_lane", "512"}};
                            const auto found = machine.find(key);
                            return found == machine.end() ? nullptr : found->second.c_str();
                          }};
    char error[256] = "";
    self_ = m->create(&config, error, sizeof error);
    if (!self_) {
      fprintf(stderr, "create: %s\n", error);
      exit(1);
    }
  }
  ~Run() { m->destroy(self_); }

  void next() {
    now_++;
    m->tick(self_, now_);
    while (!flight_.empty() && m->ready(self_, flight_.front().id, now_)) {
      m->commit(self_, &flight_.front().insn, flight_.front().id, now_);
      flight_.erase(flight_.begin());
    }
  }
  bool issue(uint32_t bits, uint32_t vl) {
    const cp_insn insn = {bits, vl, 32, 0};
    if (!m->can_accept(self_, &insn, now_)) return false;
    m->issue(self_, &insn, ++id_, now_);
    flight_.push_back({id_, insn});
    return true;
  }
  // The value of counter `name` of component `group`, or of a commit count with group "committed".
  uint64_t stat(const char *group, const char *name) const {
    std::vector<uint64_t> values(m->num_stats(self_));
    m->read_stats(self_, values.data());
    return values[entry(group, name)];
  }
  uint64_t capacity(const char *group, const char *name) const { return m->stat(self_, entry(group, name))->capacity; }
  void *self() const { return self_; }

 private:
  size_t entry(const char *group, const char *name) const {
    for (size_t i = 0; i < m->num_stats(self_); i++) {
      const cp_stat *s = m->stat(self_, i);
      if (!strcmp(s->group, group) && !strcmp(s->name, name)) return i;
    }
    fprintf(stderr, "no statistic %s.%s\n", group, name);
    exit(1);
  }
  struct Flight {
    cp_id_t id;
    cp_insn insn;
  };
  void *self_;
  cp_cycle_t now_ = 0;
  cp_id_t id_ = 0;
  std::vector<Flight> flight_;
};

std::string n(uint64_t v) { return std::to_string(v); }

// The list: each component's counters in the order the model holds them, none of its ports, queues and pipelines;
// then the commits.
void list() {
  Run run;
  const cp_stat expected[] = {{"SFU", "instructions", 1}, {"MISC", "instructions", 2}, {"XLU", "bytes_in", 16},
                                {"XLU", "elements_in_flight", 0}};
  const size_t counters = sizeof expected / sizeof expected[0];
  const size_t stats = m->num_stats(run.self());
  std::string differs;
  if (stats != counters + m->num_encodings) differs = n(stats) + " entries, not " + n(counters + m->num_encodings);
  for (size_t i = 0; differs.empty() && i < counters; i++) {
    const cp_stat *s = m->stat(run.self(), i);
    if (strcmp(s->group, expected[i].group) || strcmp(s->name, expected[i].name) || s->capacity != expected[i].capacity)
      differs = std::string("entry ") + n(i) + " is " + s->group + "." + s->name + " capacity " + n(s->capacity);
  }
  for (size_t e = 0; differs.empty() && e < m->num_encodings; e++) {
    const cp_stat *s = m->stat(run.self(), counters + e);
    if (strcmp(s->group, "committed") || strcmp(s->name, m->encodings[e].name) || s->capacity)
      differs = std::string("commit entry ") + n(e) + " is " + s->group + "." + s->name;
  }
  check(differs.empty(), n(counters) + " counters (SFU/MISC.instructions, XLU.bytes_in with XLU.elements_in_flight), "
                         "none of the ports, queues and pipelines, then one "
                         "commit count per encoding" + (differs.empty() ? "" : "; but " + differs));
}

// A push every cycle for 16 cycles, each accepted (the EUP takes one a cycle, the queues hold them): 15 counted, the
// last issued in the last cycle; after 40 more, all 16. xlu holds each element 3 cycles.
void sfu_and_xlu() {
  Run run;
  bool all = true;
  for (int c = 1; c <= 16; c++) {
    run.next();
    all = run.issue(SFU_PUSH, 4) && all;
  }
  const uint64_t counted = run.stat("SFU", "instructions");
  for (int c = 0; c < 40; c++) run.next();
  const uint64_t later = run.stat("SFU", "instructions");
  check(all && counted == 15 && later == 16,
        "a push each of 16 cycles, all accepted: SFU.instructions " + n(counted) + ", then " + n(later) +
            " 40 cycles on; the 16th is issued in the last cycle: expected 15, then 16");

  Run xlu;
  xlu.next();
  xlu.issue(XLU_PUSH, 5);
  for (int c = 2; c <= 30; c++) xlu.next();
  const uint64_t bytes = xlu.stat("XLU", "bytes_in");
  const uint64_t held = xlu.stat("XLU", "elements_in_flight");
  check(bytes == 80 && held == 15, "a push of 5 32-bit elements on 4 lanes through 3 slots: XLU.bytes_in " + n(bytes) +
                                       " (5 x 16), elements_in_flight " + n(held) + " (5 x 3)");

}

// Ten independent misc instructions, offered until refused each cycle: two a cycle for five cycles.
void misc() {
  Run run;
  int issued = 0, cycles = 0;
  bool two_a_cycle = true;
  while (issued < 10) {
    run.next();
    cycles++;
    int now = 0;
    while (issued < 10 && run.issue(issued % 2 ? MVIN : VLANE_IDX, 4)) {
      issued++;
      now++;
    }
    two_a_cycle = two_a_cycle && now == 2;
  }
  for (int c = 0; c < 5; c++) run.next();
  const uint64_t counted = run.stat("MISC", "instructions"), capacity = run.capacity("MISC", "instructions");
  const uint64_t committed = run.stat("committed", "mvin") + run.stat("committed", "vlane_idx");
  check(two_a_cycle && cycles == 5 && counted == 10 && capacity == 2 && committed == 10,
        "10 independent misc instructions: 2 a cycle for " + n(cycles) + " cycles, MISC.instructions " + n(counted) +
            " of capacity " + n(capacity) + " (" + n(counted / capacity) + " cycles of streaming), committed " +
            n(committed) + "; expected 5, 10, 2 (5), 10");
}

// Cycles from now until the instruction is issued, 100 if it never is.
int wait_for(Run &run, uint32_t bits, uint32_t vl) {
  int waited = 0;
  do {
    run.next();
    waited++;
  } while (waited < 100 && !run.issue(bits, vl));
  return waited;
}

// What a run in a child process ended with: its exit status (-1 if it did not exit) and what it wrote to stderr.
struct Ended {
  int status;
  std::string said;
};
Ended in_child(const std::function<void()> &body) {
  int ends[2];
  fflush(stdout);
  if (pipe(ends) || fflush(stderr)) {
    perror("pipe");
    exit(1);
  }
  const pid_t child = fork();
  if (child < 0) {
    perror("fork");
    exit(1);
  }
  if (child == 0) {
    dup2(ends[1], 2);
    close(ends[0]);
    close(ends[1]);
    body();
    fflush(stderr);
    _exit(0);
  }
  close(ends[1]);
  std::string said;
  char buffer[4096];
  for (ssize_t got; (got = read(ends[0], buffer, sizeof buffer)) > 0;) said.append(buffer, static_cast<size_t>(got));
  close(ends[0]);
  int status = 0;
  waitpid(child, &status, 0);
  return {WIFEXITED(status) ? WEXITSTATUS(status) : -1, said};
}
std::string one_line(std::string text) {
  for (char &c : text)
    if (c == '\n') c = '|';
  return text;
}

// A pop of 2 after a push of 1 is accepted the cycle after, as is a second pop behind it; it waits at the head, and
// once the element is through and nothing more is on its way it faults: as it commits, the process prints why and
// exits 1.
void fewer_pushed() {
  const Ended ended = in_child([&] {
    Run run;
    run.next();
    run.issue(XLU_PUSH, 1);
    const int first = wait_for(run, XLU_POP, 2), second = wait_for(run, XLU_POP, 2);
    fprintf(stderr, "pops issued after %d and %d cycles\n", first, second);
    for (int c = 0; c < 100; c++) run.next();
    fprintf(stderr, "no pop faulted in 100 cycles\n");
  });
  const std::string expected = "pops issued after 1 and 1 cycles\ntpu: xlu pop: 2 elements asked, 1 left\n";
  check(ended.status == 1 && ended.said == expected,
        "xlu: a push of 1, then two pops of 2: exit " + n(ended.status) + ", stderr \"" + one_line(ended.said) +
            "\"; expected 1, \"" + one_line(expected) + "\"");
}

// Tiles of 4 popped by 2 twice, a tile every 13 cycles. Tile 0: its pop is issued 1 cycle after its push, the second
// pop 1 after that, the next push 11 after that. Every later tile: its first pop 2 cycles after its push, the second 1
// after it, the next push 10 after that. insns() holds 2 instructions (2 x tpu_xlu_issue_width): a push enters it when
// the tile before's first pop leaves, beside that tile's second pop, which takes its 2 slots one a cycle (16 bytes a
// cycle, an element of 4 lanes x 4 bytes, the rate shared by both pops) and leaves 2 cycles later; only then has the
// next pop room.
void xlu_shallower() {
  Run run;
  int as_first = 0, first_pop = 0, first_rest = 0, first_push = 0;
  const int first = wait_for(run, XLU_PUSH, 4);
  for (int tile = 0; tile < 100; tile++) {
    const int pop = wait_for(run, XLU_POP, 2), rest = wait_for(run, XLU_POP, 2), push = wait_for(run, XLU_PUSH, 4);
    if (tile == 0) {
      first_pop = pop, first_rest = rest, first_push = push;
    }
    as_first += tile > 0 && pop == 2 && rest == 1 && push == 10;
  }
  check(first == 1 && first_pop == 1 && first_rest == 1 && first_push == 11,
        "xlu: tile 0 pushed by 4 in cycle " + n(first) + ", its pops " + n(first_pop) + " and " + n(first_rest) +
            " cycles after, the next push " + n(first_push) + " after that; expected 1, 1 and 1, 11");
  check(as_first == 99, "xlu: 99 later tiles pushed by 4 and popped by 2 twice: " + n(as_first) +
                            " first pops issued 2 cycles after their own push, the second 1 after it and the next "
                            "push 10 after that; expected 99");
}

}  // namespace

int main(int argc, char **argv) {
  if (argc != 2) {
    fprintf(stderr, "usage: %s libtpu.so\n", argv[0]);
    return 2;
  }
  void *lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  auto entry = lib ? reinterpret_cast<const cp_descriptor *(*)()>(dlsym(lib, "cp_get_descriptor")) : nullptr;
  m = entry ? entry() : nullptr;
  if (!m || m->abi_version != CP_ABI_VERSION || !m->num_stats || !m->ready) {
    fprintf(stderr, "%s: no descriptor of ABI %u with statistics and ready\n", argv[1], CP_ABI_VERSION);
    return 1;
  }
  list();
  sfu_and_xlu();
  misc();
  fewer_pushed();
  xlu_shallower();
  return failed;
}
