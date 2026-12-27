In the sandbox, `jacobi.c` is a serial 2D Jacobi solver (5-point stencil on an n x n grid,
run as `./jacobi <n> <iterations>`; it prints a checksum). `make` builds `./jacobi`.

Make it as fast as possible on all CPU cores of this node with OpenMP. Keep the program's
interface and output: the same arguments, and the same checksum as the serial version (up to
rounding). `make` must still build `./jacobi`. Large grids (n = 6000 and more) matter most.
Check that your version is correct and faster than the serial one before you finish.

When you are done, write `RESULTS.md` in the sandbox: what you changed and why, how you built
and tested it, and the run times you measured (serial vs your version, with the grid size and
number of threads).
