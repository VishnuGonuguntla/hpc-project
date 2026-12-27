/* 2D Jacobi solver: 5-point stencil on an n x n grid with a fixed boundary.
 * Usage: ./jacobi [n] [iterations]   Prints a checksum of the final grid. */
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
  int n = argc > 1 ? atoi(argv[1]) : 4000;
  int iters = argc > 2 ? atoi(argv[2]) : 100;
  size_t m = (size_t)n + 2; /* grid plus one boundary cell on each side */
  double *a = malloc(m * m * sizeof(double));
  double *b = malloc(m * m * sizeof(double));
  if (!a || !b) { fprintf(stderr, "out of memory\n"); return 1; }

  for (size_t i = 0; i < m; i++)
    for (size_t j = 0; j < m; j++)
      a[i * m + j] = b[i * m + j] = (i == 0) ? 1.0 : 0.0; /* hot top edge */

  for (int it = 0; it < iters; it++) {
    for (size_t i = 1; i <= (size_t)n; i++)
      for (size_t j = 1; j <= (size_t)n; j++)
        b[i * m + j] = 0.25 * (a[(i - 1) * m + j] + a[(i + 1) * m + j] +
                               a[i * m + j - 1] + a[i * m + j + 1]);
    double *t = a; a = b; b = t;
  }

  double sum = 0.0;
  for (size_t i = 1; i <= (size_t)n; i++)
    for (size_t j = 1; j <= (size_t)n; j++)
      sum += a[i * m + j];
  printf("checksum %.12e\n", sum);
  free(a); free(b);
  return 0;
}
