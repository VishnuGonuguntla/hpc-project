#include <math.h>

/* Jacobi iteration for the 2D heat equation on an n x n grid.
 * Every inner point becomes the average of its 4 neighbours.
 * `a` holds the input and, on return, the result. `b` is work space that
 * has the same boundary values as `a`.
 * Returns the residual: the largest change of any point in the last sweep. */
double jacobi(int n, int iters, double *a, double *b)
{
    double residual = 0.0;
    double diff;
    int i, j, it;

    for (it = 0; it < iters; it++) {
        residual = 0.0;
        #pragma omp parallel for private(j, diff) reduction(max:residual)
        for (i = 1; i < n - 1; i++) {
            for (j = 1; j < n - 1; j++) {
                b[i*n + j] = 0.25 * (a[(i-1)*n + j] + a[(i+1)*n + j]
                                   + a[i*n + j-1] + a[i*n + j+1]);
                diff = fabs(b[i*n + j] - a[i*n + j]);
                if (diff > residual)
                    residual = diff;
            }
        }
        #pragma omp parallel for private(j)
        for (i = 1; i < n - 1; i++)
            for (j = 1; j < n - 1; j++)
                a[i*n + j] = b[i*n + j];
    }
    return residual;
}
