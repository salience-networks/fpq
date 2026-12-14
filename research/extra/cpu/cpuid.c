#include <stdio.h>
#include <cpuid.h>
static void q(unsigned leaf, unsigned sub, unsigned r[4]) { __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]); }
int main(void) {
  unsigned r[4];
  q(1, 0, r);
  unsigned c1 = r[2];
  q(7, 0, r);
  unsigned b7 = r[1], c7 = r[2], d7 = r[3], maxsub = r[0];
  unsigned a71 = 0, d71 = 0;
  if (maxsub >= 1) {
    q(7, 1, r);
    a71 = r[0];
    d71 = r[3];
  }
#define P(name, cond) printf("%-28s %s\n", name, (cond) ? "YES" : "no")
  P("FMA", c1 & (1u << 12));
  P("F16C", c1 & (1u << 29));
  P("AVX2", b7 & (1u << 5));
  P("BMI2", b7 & (1u << 8));
  P("AVX512F", b7 & (1u << 16));
  P("AVX512_VNNI", c7 & (1u << 11));
  P("GFNI", c7 & (1u << 8));
  P("VPCLMULQDQ", c7 & (1u << 10));
  P("AMX-INT8", d7 & (1u << 25));
  P("AVX-VNNI (7.1 eax4)", a71 & (1u << 4));
  P("AVX512_BF16 (7.1 eax5)", a71 & (1u << 5));
  P("AVX-IFMA (7.1 eax23)", a71 & (1u << 23));
  P("AVX-VNNI-INT8 (7.1 edx4)", d71 & (1u << 4));
  P("AVX-NE-CONVERT (7.1 edx5)", d71 & (1u << 5));
  P("AVX-VNNI-INT16 (7.1 edx10)", d71 & (1u << 10));
  P("AVX10 (7.1 edx19)", d71 & (1u << 19));
  P("POPCNT", c1 & (1u << 23));
  return 0;
}
