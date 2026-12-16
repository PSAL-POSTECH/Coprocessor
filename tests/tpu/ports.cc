// The tpu units' counters, read through the descriptor with no simulator: cases whose counts can be worked out by hand.
// A 4 x 4 array (7 slots, queues of 8; input pushes after a weight push in cycle 0), a cross-lane unit of 3 slots, a
// special-function unit of depth 4, misc 2 wide with a scratchpad. Usage: tpu_ports libtpu.so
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

constexpr uint32_t INPUT_PUSH = 0x2200305B, WEIGHT_PUSH = 0x2600305B, POP = 0x0800305B, SFU_PUSH = 0x2E00005B, SFU_POP = 0x0C00405B;
constexpr uint32_t XLU_PUSH = 0x2E00305B, XLU_POP = 0x0400305B, MSA_PUSH = 0x2A00305B, MSA_WEIGHT = 0x2A08305B, MSA_POP = 0x0C00305B;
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
                                {"vpu_num_lanes", "4"},          {"tpu_systolic_queue_entries", "8"},
                                {"tpu_xlu_fold_latency_cycles", "3"}, {"tpu_xlu_input_entries", "8"},
                                {"tpu_sfu_latency_cycles", "4"}, {"vpu_spad_size_kb_per_lane", "512"}};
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
  void squash_last() {
    if (flight_.empty()) {
      fprintf(stderr, "nothing in flight to squash\n");
      exit(1);
    }
    m->squash(self_, flight_.back().id, now_);
    flight_.pop_back();
  }
  // The value of counter `name` of component `group`, or of a commit count with group "committed".
  uint64_t stat(const char *group, const char *name) const {
    std::vector<uint64_t> values(m->num_stats(self_));
    m->read_stats(self_, values.data());
    return values[entry(group, name)];
  }
  uint64_t capacity(const char *group, const char *name) const { return m->stat(self_, entry(group, name))->capacity; }
  std::vector<uint64_t> all() const {
    std::vector<uint64_t> values(m->num_stats(self_));
    m->read_stats(self_, values.data());
    return values;
  }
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
  const cp_stat expected[] = {{"SFU", "instructions", 1}, {"MISC", "instructions", 2},  {"SYSTOLIC", "rows", 1},
                                {"SYSTOLIC", "rows_in_flight", 0}, {"XLU", "elements", 1},  {"XLU", "elements_in_flight", 0},
                                {"MSA", "rows", 1},               {"MSA", "rows_in_flight", 0}};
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
  check(differs.empty(), n(counters) + " counters (SFU/MISC.instructions, SYSTOLIC/MSA.rows, XLU.elements, each "
                         "with its _in_flight but SFU and MISC), none of the ports, queues and pipelines, then one "
                         "commit count per encoding" + (differs.empty() ? "" : "; but " + differs));
}

// One row through a 7-slot array: it is in the input queue the tick after its push, enters the array in the tick after
// that and is held 7 cycles.
void one_row() {
  Run run;
  run.issue(WEIGHT_PUSH, 1);
  run.next();
  run.issue(INPUT_PUSH, 1);
  for (int c = 2; c <= 20; c++) run.next();
  const uint64_t rows = run.stat("SYSTOLIC", "rows"), capacity = run.capacity("SYSTOLIC", "rows");
  const uint64_t in_flight = run.stat("SYSTOLIC", "rows_in_flight");
  const uint64_t committed = run.stat("committed", "systolic input push");
  check(rows == 1 && capacity == 1 && in_flight == 7 && committed == 1,
        "one input row over 20 cycles: rows " + n(rows) + " of capacity " + n(capacity) + ", rows_in_flight " +
            n(in_flight) + " (7 slots), committed " + n(committed) + "; expected 1, 1, 7, 1");
  run.issue(POP, 1);
  for (int c = 0; c < 20; c++) run.next();
  const uint64_t popped = run.stat("committed", "systolic pop");
  const uint64_t still = run.stat("SYSTOLIC", "rows");
  const uint64_t others = run.stat("SFU", "instructions") + run.stat("XLU", "elements") + run.stat("MSA", "rows") +
                          run.stat("MISC", "instructions");
  check(popped == 1 && still == 1 && others == 0,
        "its pop commits (" + n(popped) + ") and adds no row (" + n(still) +
            "), and no other component counted anything (" + n(others) + ")");
}

// Pushes and pops of two in program order, as a compiler schedules them: six pushes run ahead (12 rows: the input
// queue of 8 fills to 7 and never refuses a push), then a pop and a push alternate, each pop 11 instructions behind
// its push: exactly when its second row, behind the 2 rows queued ahead of it, is in the output queue.
void continuous() {
  Run run;
  const int cycles = 4000, ahead = 6;
  uint64_t short_by = 0;
  bool bounded = true;
  int at = 0;
  run.issue(WEIGHT_PUSH, 1);
  for (int c = 1; c <= cycles; c++) {
    run.next();
    if (run.issue(at < ahead || (at - ahead) % 2 ? INPUT_PUSH : POP, 2)) at++;
    const uint64_t rows = run.stat("SYSTOLIC", "rows");
    bounded = bounded && rows <= uint64_t(c);
    short_by = uint64_t(c) - rows;
  }
  const uint64_t rows = run.stat("SYSTOLIC", "rows");
  const double utilization = double(rows) / double(cycles);
  check(bounded && utilization > 0.99,
        "pushes and pops of two in program order, six pushes ahead, for " + n(cycles) + " cycles: rows " +
            n(rows) + ", never above the cycles, utilization " + std::to_string(utilization) + " (" + n(short_by) +
            " rows short of capacity: the first row enters in cycle 3)");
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
  const uint64_t elements = xlu.stat("XLU", "elements");
  const uint64_t held = xlu.stat("XLU", "elements_in_flight");
  check(elements == 5 && held == 15,
        "a push of 5 through 3 slots: XLU.elements " + n(elements) + ", elements_in_flight " + n(held) + " (5 x 3)");

  Run msa;
  msa.next();
  msa.issue(MSA_WEIGHT, 4);
  msa.next();
  msa.issue(MSA_PUSH, 3);
  for (int c = 3; c <= 20; c++) msa.next();
  msa.issue(MSA_POP, 3);
  msa.next();
  for (int c = 0; c < 20; c++) msa.next();
  check(msa.stat("MSA", "rows") == 3 && msa.stat("committed", "msa push") == 2 && msa.stat("committed", "msa pop") == 1,
        "msa: a weight push enters nothing, an input push of 3 enters 3 rows, and both pushes and the pop commit");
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

// A push squashed behind a pop still in flight (waiting for its row, so not yet committed) leaves every count as a run
// that never issued it.
void squashed() {
  Run with, without;
  for (Run *run : {&with, &without}) {
    run->issue(WEIGHT_PUSH, 1);
    run->next();
    run->issue(INPUT_PUSH, 3);
    run->next();
    run->issue(SFU_PUSH, 1);
    run->next();
    run->issue(SFU_POP, 1);
  }
  with.issue(INPUT_PUSH, 4);
  for (int c = 0; c < 3; c++) {
    with.next();
    without.next();
  }
  with.squash_last();
  for (int c = 0; c < 20; c++) {
    with.next();
    without.next();
  }
  check(with.all() == without.all(), "a push squashed 3 cycles after its issue, behind a pop, leaves every statistic as if never issued");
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

// `weights`: what its pushes follow, or 0. `short_of`: how its pop's fault counts the rows it had.
struct Unit {
  const char *name;
  uint32_t push, pop, weights;
  const char *short_of;
};
const Unit SYSTOLIC = {"systolic", INPUT_PUSH, POP, WEIGHT_PUSH, "computed"},
           MSA = {"msa", MSA_PUSH, MSA_POP, 0, "computed"}, XLU = {"xlu", XLU_PUSH, XLU_POP, 0, "left"};
// A run of the unit, its weights issued in cycle 0.
void begin(Run &run, const Unit &unit) {
  if (unit.weights) run.issue(unit.weights, 1);
}

// A pop of 2 after a push of 1 is accepted the cycle after, as is a second pop behind it; it waits at the head, and
// once the row is through and nothing more is on its way it faults: as it commits, the process prints why and exits 1.
void fewer_pushed(const Unit &unit) {
  const Ended ended = in_child([&] {
    Run run;
    begin(run, unit);
    run.next();
    run.issue(unit.push, 1);
    const int first = wait_for(run, unit.pop, 2), second = wait_for(run, unit.pop, 2);
    fprintf(stderr, "pops issued after %d and %d cycles\n", first, second);
    for (int c = 0; c < 100; c++) run.next();
    fprintf(stderr, "no pop faulted in 100 cycles\n");
  });
  const std::string expected = std::string("pops issued after 1 and 1 cycles\ntpu: ") + unit.name +
                               " pop: 2 elements asked, 1 " + unit.short_of + "\n";
  check(ended.status == 1 && ended.said == expected,
        std::string(unit.name) + ": a push of 1, then two pops of 2: exit " + n(ended.status) + ", stderr \"" +
            one_line(ended.said) + "\"; expected 1, \"" + one_line(expected) + "\"");
}

// A push of 4 and a pop of 2, over and over, through queues of 8: what the pops leave stays, the output queue fills,
// the array stops and a push waits at the head for good, one more instruction behind it; nothing is accepted after.
// Nothing drops what was left: the program is the one at fault.
void more_pushed(const Unit &unit) {
  Run run;
  begin(run, unit);
  int done = 0;
  for (; done < 100; done++)
    if (wait_for(run, unit.push, 4) == 100 || wait_for(run, unit.pop, 2) == 100) break;
  int refused = 0;
  for (int c = 0; c < 1000; c++) {
    run.next();
    refused += !run.issue(unit.push, 4);
  }
  check(done < 100 && refused == 1000, std::string(unit.name) + ": a push of 4 and a pop of 2 stop after " + n(done) +
                                           " times, and a push is refused in " + n(refused) +
                                           " of the 1000 cycles after; expected fewer than 100, 1000");
}

// Tiles of 4 popped by 2 twice: each tile's pops are issued 1 and 1 cycles after its push and wait at the head; the
// fourth element enters the stages 4 cycles after the push's head and leaves 3 later, the tile is taken, lined and
// popped by both in the next three cycles, and the next push is accepted the cycle after: 10 after the second pop.
void xlu_shallower() {
  Run run;
  int as_first = 0;
  const int first = wait_for(run, XLU_PUSH, 4);
  for (int tile = 0; tile < 100; tile++) {
    const int pop = wait_for(run, XLU_POP, 2), rest = wait_for(run, XLU_POP, 2), push = wait_for(run, XLU_PUSH, 4);
    as_first += pop == 1 && rest == 1 && push == 1 + 4 + 3 + 1 + 1 + 1 - 1;
  }
  check(first == 1 && as_first == 100, "xlu: 100 tiles pushed by 4 and popped by 2 twice: " + n(as_first) +
                                           " first pops issued 1 cycle after their own push, the second 1 after it "
                                           "and the next push 10 after that; expected 100");
}

// Subtiles of 4 rows, pushed 4 ahead of their pops as 2 x queues of 8 / 4 rows allows: pushes and pops of equal size.
// The pops wait at the head of insns(), 2 deep, so each is accepted the cycle after the one two before it ends: the
// last, the 24th, at 2 + 40 rows in at one a cycle + 7 slots + 1 + 1 = 51 (it commits at 58).
void interleaved(const Unit &unit, int expected) {
  Run run;
  begin(run, unit);
  std::vector<uint32_t> program(4, unit.push);
  for (int t = 4; t < 12; t++) {
    program.push_back(unit.pop);
    program.push_back(unit.push);
  }
  program.insert(program.end(), 4, unit.pop);
  int cycles = 0;
  bool all = true;
  for (uint32_t bits : program) {
    const int waited = wait_for(run, bits, 4);
    all = all && waited < 100;
    cycles += waited;
  }
  check(all && cycles == expected, std::string(unit.name) + ": 12 subtiles of 4 rows, pushed 4 ahead of their pops: " +
                                       n(cycles) + " cycles; expected " + n(expected));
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
  one_row();
  continuous();
  sfu_and_xlu();
  misc();
  squashed();
  for (const Unit *unit : {&SYSTOLIC, &MSA, &XLU}) fewer_pushed(*unit);
  more_pushed(SYSTOLIC);
  more_pushed(MSA);
  xlu_shallower();
  interleaved(SYSTOLIC, 2 + 40 + 7 + 1 + 1);
  interleaved(MSA, 2 + 40 + 7 + 1 + 1);
  return failed;
}
