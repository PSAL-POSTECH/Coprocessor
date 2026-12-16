// The E4M3B11 unpack on every lane: 4096 bytes a lane (the 256 codes, rotated by the lane, then any bits), each group
// of vl bytes widened to vl singles by unpack_b11 (loaded at 8 bits under a 32-bit vtype, LMUL 4). Checked against the
// format built from its fields: bias 11, no infinity, 0x80 the only NaN. Output: the count of singles and of wrong
// ones; exit 1 on any wrong one.
#include "common.h"

kernel k_unpack_b11;

#define IN 0ul
#define OUT (128ul * 1024)
#define BYTES 4096ul

// The single a code stands for, its bits put together from the code's fields; 0x80 is a NaN, returned as 0x7FC00000.
static uint32_t want(uint8_t b) {
  if (b == 0x80) return 0x7FC00000u;
  const uint32_t sign = (uint32_t)(b >> 7) << 31, e = (b >> 3) & 0xF, m = b & 0x7;
  if (e) return sign | ((e - 11 + 127) << 23) | (m << 20);
  if (!m) return sign;
  // A subnormal code is m x 2^-13: the leading 1 of m becomes the hidden bit.
  uint32_t shift = 0;
  while (!((m << shift) & 0x4)) shift++;
  return sign | ((127 - 13 + 2 - shift) << 23) | (((m << shift) & 0x3) << 21);
}

int main(void) {
  for (unsigned lane = 0; lane < LANES; lane++)
    for (unsigned long i = 0; i < BYTES; i++)
      *(uint8_t *)spad(lane, IN + i) = i < 256 ? (uint8_t)(i + 37 * lane) : (uint8_t)random32();
  for (unsigned lane = 0; lane < LANES; lane++) memset(spad(lane, OUT), 0xA5, BYTES * 4);

  unsigned long done = 0;
  while (done < BYTES) {
    const unsigned long vl = k_unpack_b11(spad(0, IN + done), spad(0, OUT + 4 * done), BYTES - done);
    unsigned long wrong = 0;
    for (unsigned lane = 0; lane < LANES; lane++)
      for (unsigned long e = 0; e < vl; e++) {
        const uint32_t got = *(uint32_t *)spad(lane, OUT + 4 * (done + e));
        const uint32_t w = want(*(uint8_t *)spad(lane, IN + done + e));
        const int got_nan = (got & 0x7F800000u) == 0x7F800000u && (got & 0x007FFFFFu);
        if (w == 0x7FC00000u ? !got_nan : got != w) wrong++;
      }
    if (wrong) { printf("unpack_b11: %lu wrong of %lu singles at byte %lu\n", wrong, vl * LANES, done); return 1; }
    done += vl;
  }
  printf("unpack_b11: %lu singles a lane, 0 wrong\n", done);
  return 0;
}
