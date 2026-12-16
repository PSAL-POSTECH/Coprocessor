// What the model cannot carry out, one per run. Usage: refused <which>
#include "common.h"

kernel k_eup_push_16, k_eup_push_64, k_cross_pop_32, k_cross_fold_sum_16, k_eup_push_9_32;
kernel_with k_cross_push_32;

// One row of four words along the split axis, a word per lane.
static struct {
  int32_t dim_size[4], dim_low[4], dim_high[4];
  uint64_t mm_stride[4], spad_stride[4];
  uint16_t element_size, vlane_stride;
  uint8_t split_axis, unused_117;
  uint16_t flags;
  uint64_t indirect_address;
  uint16_t indirect_stride, indirect_element_size;
  uint8_t indirect_dim, unused_133;
  uint16_t indirect_lanes;
  uint64_t fill, memory_base, memory_bytes;
} row = {.dim_size = {1, 1, 1, 4}, .dim_high = {1, 1, 1, 4}, .mm_stride = {4, 4, 4, 1}, .spad_stride = {4, 4, 4, 1},
         .element_size = 4, .vlane_stride = 1, .split_axis = 3};
static uint32_t memory[4];

#define DMA(funct7, a, b) __asm__ volatile(".insn r 0x2b, 3, " #funct7 ", x0, %0, %1" : : "r"(a), "r"(b) : "memory")

int main(int argc, char **argv) {
  const char *which = argc == 2 ? argv[1] : "";
  if (!strcmp(which, "halves")) {             // a push of 16-bit elements
    k_eup_push_16(spad(0, 0), 0, 1);
  } else if (!strcmp(which, "doubles")) {     // a push of 64-bit elements
    k_eup_push_64(spad(0, 0), 0, 1);
  } else if (!strcmp(which, "eup-function")) {  // a push whose field names no function
    k_eup_push_9_32(spad(0, 0), 0, 1);
  } else if (!strcmp(which, "pattern")) {     // a shuffle by a pattern that was never given
    k_cross_push_32(spad(0, 0), 0, 1, 16, 0);
    k_cross_pop_32(0, spad(0, 0), 1);
  } else if (!strcmp(which, "xlu-pop")) {     // a cross-lane pop of more than is left
    k_cross_push_32(spad(0, 0), 0, 3, 0, 0);
    k_cross_pop_32(0, spad(0, 0), 8);
  } else if (!strcmp(which, "bf16-sum")) {    // a fold the v6e has no bf16 form of: its lane sum is taken in f32
    k_cross_fold_sum_16(spad(0, 0), 0, 4);
  } else if (!strcmp(which, "overflow")) {    // a transfer to the end of a lane's scratchpad
    DMA(7, &row, &row);
    DMA(2, memory, spad(0, LANE_BYTES));
  } else {
    puts("usage: refused halves | doubles | eup-function | pattern | xlu-pop | bf16-sum | overflow");
    return 2;
  }
  puts("it ran");
  return 0;
}
