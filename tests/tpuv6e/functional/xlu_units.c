// The v6e's two cross-lane units: a sum of f32 closed at its push on xlu0 and one on xlu1 (field [3]), both pushed
// before either pop; xlu1's pop (rs2 1), taken first, has xlu1's answer, and xlu0's pop xlu0's. Each column is checked
// in every lane against the same sum done here, lane after lane. Output: "xlu_units: all pass" when it holds.
#include "common.h"

kernel k_xlu0_sum_last, k_xlu1_sum_last, k_xlu0_pop, k_xlu1_pop;

#define IN 0ul
#define OUT 8192ul

int main(void) {
  float want[16];
  for (unsigned lane = 0; lane < LANES; lane++)
    for (unsigned long k = 0; k < 16; k++) {
      const float x = (float)((int32_t)random32() % 2001) / 64.0f;
      *(float *)spad(lane, IN + 4 * k) = x;
      want[k] = lane == 0 ? x : want[k] + x;
    }
  if (k_xlu0_sum_last(spad(0, IN), 0, 8) != 8 || k_xlu1_sum_last(spad(0, IN + 32), 0, 8) != 8)
    puts("a push did not take every element");
  for (unsigned lane = 0; lane < LANES; lane++) memset(spad(lane, OUT), 0xA5, 4 * 16);
  if (k_xlu1_pop(0, spad(0, OUT + 32), 8) != 8 || k_xlu0_pop(0, spad(0, OUT), 8) != 8)
    puts("a pop did not take every element");
  int bad = 0;
  for (unsigned lane = 0; lane < LANES; lane++) bad += memcmp(spad(lane, OUT), want, 4 * 16) != 0;
  printf("%s  a sum of 8 on xlu0 and one on xlu1, each closed at its push, xlu1 popped first: %d wrong\n",
         bad ? "FAIL" : "PASS", bad);
  puts(bad ? "xlu_units: some fail" : "xlu_units: all pass");
  return bad != 0;
}
