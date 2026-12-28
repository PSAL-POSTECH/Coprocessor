// The product of two bf16 added to an f32 sum (vfwmaccbf16, of RISC-V's Zvfbfwma) on every lane, one factor a register
// or a scalar: 4096 sums a lane, listed values (zeros, subnormals, ties, the ends of the range, infinities, NaNs)
// against each other, then any bits. Checked against the scalar fmadd.s of the factors widened, which the
// specification says it equals. Output: the count of sums and of wrong ones; exit 1 on any wrong one.
#include "common.h"

// Each kernel's factors, the sums it adds to in place, and how many: it returns the vl it took.
unsigned long k_bf16_macc(void *vs1, void *vs2, void *sums, unsigned long elements);
unsigned long k_bf16_macc_scalar(unsigned long factor, void *vs2, void *sums, unsigned long elements);

#define VS1 0ul
#define VS2 (16ul * 1024)
#define SUMS (32ul * 1024)
#define BEFORE (64ul * 1024)
#define ELEMENTS 4096ul

static const uint16_t FACTORS[] = {0x0000, 0x8000, 0x0001, 0x807f, 0x0080, 0x3f80, 0xbf80, 0x3f81,
                                   0x3fff, 0x4049, 0x7f7f, 0xff7f, 0x7f80, 0xff80, 0x7fc0, 0x7f81};
static const uint32_t ADDENDS[] = {0x00000000, 0x80000000, 0x00000001, 0x00800000, 0x3f800000, 0xbf800000,
                                   0x3f800001, 0x4b800000, 0x7f7fffff, 0x7f800000, 0xff800000, 0x7f800001};
#define COUNT(a) (sizeof(a) / sizeof((a)[0]))

static uint32_t want(uint16_t a, uint16_t b, uint32_t before) {
  const uint32_t bits[] = {(uint32_t)a << 16, (uint32_t)b << 16, before};
  float f[3];
  memcpy(f, bits, sizeof f);
  f[0] = __builtin_fmaf(f[0], f[1], f[2]);
  uint32_t sum;
  memcpy(&sum, f, sizeof sum);
  return sum;
}

static int check(const char *what, int scalar) {
  for (unsigned lane = 0; lane < LANES; lane++) memcpy(spad(lane, SUMS), spad(lane, BEFORE), 4 * ELEMENTS);
  unsigned long done = 0;
  while (done < ELEMENTS) {
    const uint16_t factor = *(uint16_t *)spad(0, VS1 + 2 * done);
    void *vs2 = spad(0, VS2 + 2 * done), *sums = spad(0, SUMS + 4 * done);
    const unsigned long left = ELEMENTS - done;
    const unsigned long vl =
        scalar ? k_bf16_macc_scalar(factor, vs2, sums, left) : k_bf16_macc(spad(0, VS1 + 2 * done), vs2, sums, left);
    unsigned long wrong = 0;
    for (unsigned lane = 0; lane < LANES; lane++)
      for (unsigned long i = done; i < done + vl; i++) {
        const uint16_t a = scalar ? factor : *(uint16_t *)spad(lane, VS1 + 2 * i);
        const uint16_t b = *(uint16_t *)spad(lane, VS2 + 2 * i);
        if (*(uint32_t *)spad(lane, SUMS + 4 * i) != want(a, b, *(uint32_t *)spad(lane, BEFORE + 4 * i))) wrong++;
      }
    if (wrong) { printf("%s: %lu wrong of %lu sums at sum %lu\n", what, wrong, vl * LANES, done); return 1; }
    done += vl;
  }
  printf("%s: %lu sums a lane, 0 wrong\n", what, done);
  return 0;
}

int main(void) {
  const unsigned listed = COUNT(FACTORS) * COUNT(FACTORS) * COUNT(ADDENDS);
  for (unsigned lane = 0; lane < LANES; lane++)
    for (unsigned long i = 0; i < ELEMENTS; i++) {
      const unsigned long factors = i / COUNT(ADDENDS);
      *(uint16_t *)spad(lane, VS1 + 2 * i) = i < listed ? FACTORS[(factors + lane) % COUNT(FACTORS)] : random32();
      *(uint16_t *)spad(lane, VS2 + 2 * i) = i < listed ? FACTORS[factors / COUNT(FACTORS)] : random32();
      *(uint32_t *)spad(lane, BEFORE + 4 * i) = i < listed ? ADDENDS[i % COUNT(ADDENDS)] : random32();
    }
  return check("bf16_macc .vv", 0) || check("bf16_macc .vf", 1);
}
