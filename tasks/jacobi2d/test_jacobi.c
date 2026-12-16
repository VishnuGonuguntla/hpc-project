/* Tests for the jacobi kernel. Exit code 0 = everything passed.
 * With the argument "correctness" the speed test is skipped.
 * The serial baseline lives here, where the agent cannot change it. */
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

double jacobi(int n, int iters, double *a, double *b);   /* code under test */

static double serial(int n, int iters, double *a, double *b)
{
    double res = 0.0;
    for (int it = 0; it < iters; it++) {
        res = 0.0;
        for (int i = 1; i < n - 1; i++)
            for (int j = 1; j < n - 1; j++) {
                b[i*n + j] = 0.25 * (a[(i-1)*n + j] + a[(i+1)*n + j]
                                   + a[i*n + j-1] + a[i*n + j+1]);
                double d = fabs(b[i*n + j] - a[i*n + j]);
                if (d > res) res = d;
            }
        for (int i = 1; i < n - 1; i++)
            for (int j = 1; j < n - 1; j++)
                a[i*n + j] = b[i*n + j];
    }
    return res;
}

static void init(int n, double *a, double *b)
{
    for (int i = 0; i < n * n; i++) a[i] = ((i % n) * 31 + (i / n) * 17) % 101 / 101.0;
    memcpy(b, a, sizeof(double) * n * n);
}

static int check(int n, int iters, int threads, double *a, double *b, double *c, double *d)
{
    init(n, a, b); init(n, c, d);
    double want = serial(n, iters, a, b);
    omp_set_num_threads(threads);
    double got = jacobi(n, iters, c, d);
    for (int i = 0; i < n * n; i++)
        if (!(fabs(a[i] - c[i]) <= 1e-12)) {
            printf("FAIL n=%d threads=%d: grid is wrong at (%d,%d): expected %.12f, got %.12f\n",
                   n, threads, i / n, i % n, a[i], c[i]);
            return 1;
        }
    if (!(fabs(want - got) <= 1e-12)) {
        printf("FAIL n=%d threads=%d: residual is wrong: expected %.12f, got %.12f\n",
               n, threads, want, got);
        return 1;
    }
    return 0;
}

static int ascending(const void *x, const void *y)
{
    double p = *(const double *)x, q = *(const double *)y;
    return (p > q) - (p < q);
}

int main(int argc, char **argv)
{
    const int n = 1000, iters = 100;
    size_t bytes = sizeof(double) * n * n;
    double *a = malloc(bytes), *b = malloc(bytes), *c = malloc(bytes), *d = malloc(bytes);
    int threads[] = {1, 2, 4, 8}, sizes[] = {3, 17, 200};
    if (!a || !b || !c || !d) return 2;

    /* Repeat, because data races do not show up on every run. */
    for (int s = 0; s < 3; s++)
        for (int t = 0; t < 4; t++)
            for (int rep = 0; rep < 10; rep++)
                if (check(sizes[s], 1 + rep * 3, threads[t], a, b, c, d)) return 1;
    printf("PASS correctness\n");
    if (argc > 1 && strcmp(argv[1], "correctness") == 0) return 0;

    /* Time serial and parallel right after each other and take the median of the
     * ratios. A few measurements disturbed by other programs then do not matter. */
    enum { PAIRS = 9 };
    double ratio[PAIRS];
    omp_set_num_threads(4);
    for (int p = 0; p < PAIRS; p++) {
        double t0, ts, tp;
        init(n, a, b); t0 = omp_get_wtime(); serial(n, iters, a, b);
        ts = omp_get_wtime() - t0;
        init(n, c, d); t0 = omp_get_wtime(); jacobi(n, iters, c, d);
        tp = omp_get_wtime() - t0;
        ratio[p] = ts / tp;
    }
    qsort(ratio, PAIRS, sizeof(double), ascending);
    double speedup = ratio[PAIRS / 2];
    printf("SPEEDUP %.2f with 4 threads (measured between %.2f and %.2f)\n",
           speedup, ratio[0], ratio[PAIRS - 1]);
    if (speedup < 1.5) { printf("FAIL speedup is below 1.5x\n"); return 1; }
    printf("PASS all tests\n");
    return 0;
}
