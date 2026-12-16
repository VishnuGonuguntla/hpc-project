Parallelise the C function `jacobi` in `jacobi.c` with OpenMP so that it runs faster on several threads.

Rules:
- Keep the function signature exactly as it is. Do not add a `main` function.
- The results (the grid AND the returned residual) must be the same as the serial version for any number of threads.
- Only `jacobi.c` can be changed. It must be correct with and without compiler optimisation (`gcc -O0 -fopenmp` and `gcc -O2 -fopenmp`).

The tests check correctness with 1, 2, 4 and 8 threads, then require a speedup of at least 1.5x with 4 threads.
