// The EUP's functions on every lane, each a push and its pop: 4096 singles per lane. Output: per function, each lane's
// results (erf, tanh, sin, cos, log, atan, 2^x, log2, 1/x, 1/sqrt(x)), then each lane's inputs.
#include "common.h"

kernel k_eup_run_0_32, k_eup_run_1_32, k_eup_run_2_32, k_eup_run_3_32, k_eup_run_4_32, k_eup_run_5_32, k_eup_run_6_32,
    k_eup_run_7_32, k_eup_run_8_32, k_eup_run_9_32;

#define IN 0ul
#define OUT (128ul * 1024)

static void run(kernel *function, unsigned element_bytes, unsigned long count) {
  for (unsigned lane = 0; lane < LANES; lane++) memset(spad(lane, OUT), 0xA5, count * element_bytes);
  for (unsigned long done = 0; done < count;)
    done += function(spad(0, IN + done * element_bytes), spad(0, OUT + done * element_bytes), count - done);
  emit_lanes(OUT, count * element_bytes);
}

// Zeros, ones, the ends of the range, infinities, quiet and signalling NaNs of both signs.
static const uint32_t SINGLES[] = {
    0x00000000, 0x80000000, 0x3f800000, 0xbf800000, 0x3f000000, 0x40000000, 0x40490fdb, 0xc0490fdb,
    0x3fc90fdb, 0x00000001, 0x80000001, 0x007fffff, 0x00800000, 0x7f7fffff, 0xff7fffff, 0x7f800000,
    0xff800000, 0x7fc00000, 0xffc00000, 0x7fa00000, 0xffa00000, 0x7fc12345, 0x42b17218, 0x42b17217,
    0xc2cff1b5, 0xc2cff1b4, 0x41200000, 0xc1200000, 0x3a83126f, 0x447a0000, 0x4b800000, 0xcb800000,
};

int main(void) {
  const unsigned long singles = 4096;

  // A lane starts with the listed values, rotated by its number; then any bits, and values near zero.
  const unsigned listed = sizeof SINGLES / sizeof SINGLES[0];
  for (unsigned lane = 0; lane < LANES; lane++)
    for (unsigned long i = 0; i < singles; i++) {
      uint32_t bits;
      if (i < listed) {
        bits = SINGLES[(i + lane) % listed];
      } else if (i % 2) {
        bits = random32();
      } else {
        const float value = ((int32_t)random_below(400001) - 200000) / 4096.0f;
        memcpy(&bits, &value, sizeof bits);
      }
      *(uint32_t *)spad(lane, IN + 4 * i) = bits;
    }
  kernel *const on_singles[] = {k_eup_run_1_32, k_eup_run_2_32, k_eup_run_3_32, k_eup_run_4_32, k_eup_run_5_32,
                                k_eup_run_6_32, k_eup_run_0_32, k_eup_run_7_32, k_eup_run_8_32, k_eup_run_9_32};
  for (unsigned f = 0; f < 10; f++) run(on_singles[f], 4, singles);
  emit_lanes(IN, singles * 4);

  return 0;
}
