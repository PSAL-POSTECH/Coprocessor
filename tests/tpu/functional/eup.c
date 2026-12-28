// The EUP: two groups pushed, then popped in push order; each element 2^x of what was pushed, exact for a whole x. Then a
// group of log2 and a group of 1/x pushed behind one another and popped in order, exact on powers of two. Then a group
// of bf16, each element the bf16 nearest what the same value gives as f32. Exit 0 and
// "eup ok" iff every element of every lane is. The values of every other function are special.c's.
#include <math.h>

#include "common.h"

kernel k_vlmax_32, k_eup_push_32, k_eup_pop_32, k_eup_push_7_32, k_eup_push_8_32, k_eup_push_16,
    k_eup_pop_16;

#define A 0ul
#define B 4096ul
#define OUT_A (64ul * 1024)
#define OUT_B (68ul * 1024)

int main(void) {
  const unsigned long n = k_vlmax_32(0, 0, 1u << 20);  // one group of eight registers
  for (unsigned lane = 0; lane < LANES; lane++)
    for (unsigned long i = 0; i < n; i++) {
      ((float *)spad(lane, A))[i] = (float)((long)(i + lane) % 61 - 30);
      ((float *)spad(lane, B))[i] = (float)((long)(3 * i + lane) % 41 - 20);
    }
  k_eup_push_32(spad(0, A), 0, n);
  k_eup_push_32(spad(0, B), 0, n);
  k_eup_pop_32(0, spad(0, OUT_A), n);
  k_eup_pop_32(0, spad(0, OUT_B), n);
  unsigned long wrong = 0;
  for (unsigned lane = 0; lane < LANES; lane++)
    for (unsigned long i = 0; i < n; i++) {
      wrong += ((float *)spad(lane, OUT_A))[i] != ldexpf(1.0f, (int)((float *)spad(lane, A))[i]);
      wrong += ((float *)spad(lane, OUT_B))[i] != ldexpf(1.0f, (int)((float *)spad(lane, B))[i]);
    }
  if (wrong) {
    printf("eup: %lu of %lu elements wrong\n", wrong, 2 * n * LANES);
    return 1;
  }
  for (unsigned lane = 0; lane < LANES; lane++)
    for (unsigned long i = 0; i < n; i++) {
      ((float *)spad(lane, A))[i] = ldexpf(1.0f, (int)((i + lane) % 41) - 20);
      ((float *)spad(lane, B))[i] = ldexpf(1.0f, (int)((3 * i + lane) % 61) - 30);
    }
  k_eup_push_7_32(spad(0, A), 0, n);
  k_eup_push_8_32(spad(0, B), 0, n);
  k_eup_pop_32(0, spad(0, OUT_A), n);
  k_eup_pop_32(0, spad(0, OUT_B), n);
  for (unsigned lane = 0; lane < LANES; lane++)
    for (unsigned long i = 0; i < n; i++) {
      wrong += ((float *)spad(lane, OUT_A))[i] != (float)((int)((i + lane) % 41) - 20);
      wrong += ((float *)spad(lane, OUT_B))[i] != ldexpf(1.0f, 30 - (int)((3 * i + lane) % 61));
    }
  if (wrong) {
    printf("eup: log2 and 1/x: %lu of %lu elements wrong\n", wrong, 2 * n * LANES);
    return 1;
  }
  for (unsigned lane = 0; lane < LANES; lane++)
    for (unsigned long i = 0; i < n; i++) {
      const float x = (float)((int)((5 * i + lane) % 257) - 128) / 16.0f;
      uint32_t bits;
      memcpy(&bits, &x, 4);
      ((uint16_t *)spad(lane, A))[i] = (uint16_t)(bits >> 16);
    }
  for (unsigned lane = 0; lane < LANES; lane++)
    for (unsigned long i = 0; i < n; i++) {
      const uint32_t bits = (uint32_t)((uint16_t *)spad(lane, A))[i] << 16;
      memcpy((float *)spad(lane, B) + i, &bits, 4);
    }
  if (k_eup_push_16(spad(0, A), 0, n) != n || k_eup_pop_16(0, spad(0, OUT_A), n) != n) puts("a bf16 group was cut");
  k_eup_push_32(spad(0, B), 0, n);
  k_eup_pop_32(0, spad(0, OUT_B), n);
  for (unsigned lane = 0; lane < LANES; lane++)
    for (unsigned long i = 0; i < n; i++) {
      uint32_t bits;
      memcpy(&bits, (float *)spad(lane, OUT_B) + i, 4);
      wrong += ((uint16_t *)spad(lane, OUT_A))[i] != (uint16_t)((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16);
    }
  if (wrong) {
    printf("eup: bf16: %lu of %lu elements wrong\n", wrong, n * LANES);
    return 1;
  }
  printf("eup ok: %lu elements a group, %u lanes, 2^x, log2 and 1/x, and 2^x of bf16\n", n, LANES);
  return 0;
}
