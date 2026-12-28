// The tpuv6e model's statistics, read through the descriptor with no simulator: each component's counters under the
// names the model gives them, in the order a reader that indexes the list depends on; then the commits.
// Usage: tpuv6e_ports libtpuv6e.so
#include <dlfcn.h>

#include <cstdio>
#include <cstring>
#include <map>
#include <string>

#include "coprocessor.h"

int main(int argc, char **argv) {
  if (argc != 2) {
    fprintf(stderr, "usage: %s libtpuv6e.so\n", argv[0]);
    return 2;
  }
  void *lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  auto entry = lib ? reinterpret_cast<const cp_descriptor *(*)()>(dlsym(lib, "cp_get_descriptor")) : nullptr;
  const cp_descriptor *m = entry ? entry() : nullptr;
  if (!m || m->abi_version != CP_ABI_VERSION || !m->num_stats) {
    fprintf(stderr, "%s: no descriptor of ABI %u with statistics\n", argv[1], CP_ABI_VERSION);
    return 1;
  }
  cp_params config = {nullptr, [](void *, const char *key) -> const char * {
                          static const std::map<std::string, std::string> machine = {
                              {"vpu_num_lanes", "4"},
                              {"tpu_sfu_latency_cycles", "10"},
                              {"tpu_sfu_queue_registers", "16"},
                              {"tpu_sfu_issue_width", "1"},
                              {"tpu_misc_issue_width", "2"},
                              {"tpu_misc_latency_cycles", "1"},
                              {"tpu_xlu_fold_latency_cycles", "10"},
                              {"tpu_xlu_move_latency_cycles", "10"},
                              {"tpu_xlu_exchange_32bit_latency_cycles", "10"},
                              {"tpu_xlu_exchange_16bit_latency_cycles", "10"},
                              {"tpu_xlu_input_entries", "256"},
                              {"tpu_xlu_output_entries", "65535"},
                              {"tpu_xlu_issue_width", "1"},
                              {"tpu_xlu_bytes_per_cycle", "16"},
                              {"tpu_xlu_fold_elements_per_cycle.f32", "1"},
                              {"tpu_xlu_fold_elements_per_cycle.bf16", "2"},
                              {"tpu_xlu_units", "2"},
                              {"tpu_mxu_queue_entries", "256"},
                              {"tpu_mxu_units", "1"},
                              {"tpu_mxu_registers", "2"},
                              {"tpu_mxu_issue_slots", "2"},
                              {"tpu_mxu_macs_per_pe.bf16", "1"},
                              {"tpu_mxu_macs_per_pe.int8", "2"},
                              {"tpu_mxu_macs_per_pe.fp8", "1"},
                              {"tpu_mxu_push_cycles.bf16", "0"},
                              {"tpu_mxu_push_cycles.int8", "0"},
                              {"tpu_mxu_push_cycles.fp8", "0"},
                              {"tpu_mxu_xpose_push_cycles.bf16", "0"},
                              {"tpu_mxu_xpose_push_cycles.int8", "0"},
                              {"tpu_mxu_xpose_push_cycles.fp8", "0"},
                              {"tpu_mxu_pop_cycles.f32", "0"},
                              {"tpu_mxu_pop_cycles.int32", "0"},
                              {"tpu_mxu_delay_cycles", "15"}};
                          const auto found = machine.find(key);
                          return found == machine.end() ? nullptr : found->second.c_str();
                        }};
  char error[256] = "";
  void *self = m->create(&config, error, sizeof error);
  if (!self) {
    fprintf(stderr, "create: %s\n", error);
    return 1;
  }

  // The counters in the model's order, none of a component's insns(), ports, queues and pipelines; then one commit
  // count per encoding.
  const cp_stat expected[] = {{"TPUV6E_SFU", "instructions", 1},
                                {"TPUV6E_MISC", "instructions", 2},
                                {"TPUV6E_XLU", "bytes_in", 16},
                                {"TPUV6E_XLU", "elements_in_flight", 0},
                                {"TPUV6E_XLU1", "bytes_in", 16},
                                {"TPUV6E_XLU1", "elements_in_flight", 0},
                                {"TPUV6E_MXU", "rows", 2},
                                {"TPUV6E_MXU", "rows_in_flight", 0},
                                {"TPUV6E_MXU", "active_cycles", 0}};
  const size_t counters = sizeof expected / sizeof expected[0], listed = m->num_stats(self);
  bool ok = !strcmp(m->name, "tpuv6e") && listed == counters + m->num_encodings;
  for (size_t i = 0; i < listed; i++) {
    const cp_stat *s = m->stat(self, i);
    printf("%-28s %-28s %llu\n", s->group, s->name, static_cast<unsigned long long>(s->capacity));
  }
  for (size_t i = 0; ok && i < counters; i++) {
    const cp_stat *s = m->stat(self, i);
    ok = !strcmp(s->group, expected[i].group) && !strcmp(s->name, expected[i].name) && s->capacity == expected[i].capacity;
  }
  for (size_t e = 0; ok && e < m->num_encodings; e++) {
    const cp_stat *s = m->stat(self, counters + e);
    ok = !strcmp(s->group, "committed") && !strcmp(s->name, m->encodings[e].name) && !s->capacity;
  }
  printf("%s  model tpuv6e: %zu counters (TPUV6E_SFU/MISC.instructions, TPUV6E_XLU/XLU1.bytes_in, TPUV6E_MXU.rows of capacity "
         "2, the _in_flight counts and TPUV6E_MXU.active_cycles) in the model's order; then one commit count per "
         "encoding\n",
         ok ? "PASS" : "FAIL", counters);
  m->destroy(self);
  return ok ? 0 : 1;
}
