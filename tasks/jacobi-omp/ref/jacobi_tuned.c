/* Hand-tuned reference for the check (never shown to the agent): OpenMP over rows,
 * first-touch initialisation by the same threads and schedule as the sweep, restrict
 * pointers, SIMD inner loop. Rows of n=6000 doubles keep three rows in L2 (layer
 * condition), so no blocking is needed: 24 B per lattice update with write-allocate. */
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
  int n = argc > 1 ? atoi(argv[1]) : 4000;
  int iters = argc > 2 ? atoi(argv[2]) : 100;
  long m = (long)n + 2;
  double *restrict a = malloc(m * m * sizeof(double));
  double *restrict b = malloc(m * m * sizeof(double));
  if (!a || !b) { fprintf(stderr, "out of memory\n"); return 1; }

#pragma omp parallel for schedule(static)
  for (long i = 0; i < m; i++)
    for (long j = 0; j < m; j++)
      a[i * m + j] = b[i * m + j] = (i == 0) ? 1.0 : 0.0;

  for (int it = 0; it < iters; it++) {
#pragma omp parallel for schedule(static)
    for (long i = 1; i <= n; i++) {
      const double *restrict up = a + (i - 1) * m, *restrict mid = a + i * m, *restrict dn = a + (i + 1) * m;
      double *restrict out = b + i * m;
#pragma omp simd
      for (long j = 1; j <= n; j++)
        out[j] = 0.25 * (up[j] + dn[j] + mid[j - 1] + mid[j + 1]);
    }
    double *t = a; a = b; b = t;
  }

  double sum = 0.0;
#pragma omp parallel for reduction(+ : sum) schedule(static)
  for (long i = 1; i <= n; i++)
    for (long j = 1; j <= n; j++)
      sum += a[i * m + j];
  printf("checksum %.12e\n", sum);
  free(a); free(b);
  return 0;
}
